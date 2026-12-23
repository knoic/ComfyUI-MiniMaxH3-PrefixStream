"""H3 fixed-window editing. All coordinates below are in full-frame latent space."""
from dataclasses import dataclass, replace
import json
import logging
import math

import torch
import torch.nn.functional as F

from .native_masked_av import AUDIO_HZ, FPS, latent_boundaries, masked_av_tail_slice
from .latent_stitcher import load_tail_connect_context
try:
    from ..engine.clip_bin_manager import load_clip_asset, load_project_index, mask_can_rejoin
except ImportError:
    from engine.clip_bin_manager import load_clip_asset, load_project_index, mask_can_rejoin


def normalize_mask_config(cfg):
    """Clamp to the widget ranges, including old/API values supplied as strings."""
    def bounded(value, low, high, default):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return default
        return min(high, max(low, number)) if math.isfinite(number) else default

    return replace(cfg,
        mask_crop=cfg.mask_crop if cfg.mask_crop in ("Auto", "Full", "Fixed") else "Auto",
        mask_margin=float(bounded(cfg.mask_margin, 1, 4, 1.5)),
        mask_expand=int(bounded(cfg.mask_expand, 0, 64, 10)),
        mask_temporal_expand=int(bounded(cfg.mask_temporal_expand, 0, 24, 4)),
        mask_feather=int(bounded(cfg.mask_feather, 0, 48, 8)),
        mask_invert=str(cfg.mask_invert).strip().lower() in ("true", "1", "on", "yes"))


def parse_mask_locks(raw):
    if raw is None or raw == "":
        return {}
    message = "重绘锁定设置无效，请刷新故事板后重新选择锁前或锁后。"
    try:
        choice = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(message) from exc
    if not isinstance(choice, dict) or any(
            not isinstance(choice.get(k, ""), str) for k in ("project", "source", "left", "right")):
        raise ValueError(message)
    return choice


@dataclass(frozen=True)
class EditProvenance:
    """Small archive record, retained after the crop and full tensors are released."""
    source: dict | None
    rejoin: dict | None
    video_shape: tuple
    audio_shape: tuple

    def validate_archive(self, video, audio):
        if (video is None or tuple(video.shape) != self.video_shape or
                audio is None or tuple(audio.shape) != self.audio_shape):
            raise ValueError("Mask edit archive geometry changed. 请归档未裁切的完整重绘结果。")


@dataclass(frozen=True)
class RegionEdit:
    video: torch.Tensor
    audio: torch.Tensor
    box: tuple
    blend: torch.Tensor
    source: dict | None
    right_steps: int = 0
    right_ticks: int = 0
    rejoin: dict | None = None

    def provenance(self):
        return EditProvenance(self.source, self.rejoin, tuple(self.video.shape), tuple(self.audio.shape))

    def restore(self, sampled, sound):
        y, x, bottom, right = self.box
        original = self.video[:, :, :, y:bottom, x:right]
        if self.right_steps:
            if (sampled is None or sound is None or sampled.shape[2] != original.shape[2] + self.right_steps
                    or sound.shape[-1] != self.audio.shape[-1] + self.right_ticks):
                raise ValueError("Mask edit: missing locked successor context.")
            sampled = sampled[:, :, :-self.right_steps]
            sound = sound[..., :-self.right_ticks]
        if (sampled is None or sampled.shape != original.shape or
                sound is None or sound.shape != self.audio.shape):
            raise ValueError("Mask edit: sampled AV geometry changed. Use the original sampler output.")
        result = self.video.clone()
        patch = sampled.to(original)
        alpha = self.blend.to(original)
        # Avoid even NaN propagation or dtype round trips outside the edit.
        mixed = torch.where(alpha == 1, patch, torch.lerp(original, patch, alpha))
        result[:, :, :, y:bottom, x:right] = torch.where(alpha == 0, original, mixed)
        return result, self.audio


def apply_neighbor_locks(state, crop, vm, prefix):
    """Build the sampler-only AV window. Always restore the original shot's duration."""
    audio = state.audio.clone()
    am = audio.new_zeros((1, 1, *audio.shape[2:]), dtype=torch.float32)
    src = state.source
    if not src or not src.get("mask_locks"):
        return crop, audio, vm, am, state

    choice = parse_mask_locks(src["mask_locks"])
    project, cid = src["project"], src["clip_id"]
    if choice.get("project") != project or choice.get("source") != cid:
        raise ValueError("重绘镜头已改变，请刷新故事板后重新选择前后锁定。")
    left, right = choice.get("left"), choice.get("right")
    clips = {c["clip_id"]: c for c in load_project_index(project).get("clips", [])}
    current = clips.get(cid)
    if not current or (current.get("parent_clip_id") or "") != src["parent_clip_id"]:
        raise ValueError("重绘路线已改变，请刷新故事板。")
    y, x, b, r = state.box
    steps = latent_boundaries(crop.shape[2]).index(prefix)
    ticks = round(prefix * AUDIO_HZ / FPS)
    if ticks >= audio.shape[-1]:
        raise ValueError("Mask edit: the protected prefix consumes the entire audio stream.")
    if left:
        if (not steps or left not in clips or left != src["parent_clip_id"]
                or current.get("link_type") == "scene_cut"):
            raise ValueError("锁前需要相邻的上一镜头及有效的重叠区。")
        v, a, _, _, meta = load_clip_asset(project, left)
        phase = int(meta.get("minimax_video_start_step", 0))
        end = int(current.get("parent_end_steps") or 0)
        if not end:
            plan = masked_av_tail_slice(v.shape[2], prefix, crop.shape[2], source_start_step=phase)
            if plan["context_steps"] != steps:
                raise ValueError("锁前失败，上一镜头的可用上下文不足。")
            end = plan["end_t"]
        if (a is None or v.shape[:2] + v.shape[3:] != state.video.shape[:2] + state.video.shape[3:]
                or a.shape[:-1] != audio.shape[:-1] or not steps <= end <= v.shape[2]
                or (phase + end - steps) % 5):
            raise ValueError("锁前失败，上一镜头的尺寸或时间网格不匹配。")
        frames = current.get("parent_end_frames") or latent_boundaries(end, phase)[-1]
        origin = latent_boundaries(phase)[-1]
        audio_origin = int(meta.get("minimax_audio_start_tick", 0))
        end_tick = min(a.shape[-1], round((origin + frames) * AUDIO_HZ / FPS) - audio_origin)
        if end_tick < ticks:
            raise ValueError("锁前失败，上一镜头的音频上下文不足。")
        crop[:, :, :steps] = v[:, :, end-steps:end, y:b, x:r].to(crop)
        audio[..., :ticks] = a[..., end_tick-ticks:end_tick].to(audio)
    elif steps:
        # Free the hidden slots instead of shifting H3's 1,4,4,4,4 grid.
        # RegionEdit.blend remains zero here, so none of this padding is saved.
        crop[:, :, :steps] = 0
        audio[..., :ticks] = 0
        vm[:, :, :steps] = 1
        am[..., :ticks] = 1

    if right:
        successor = clips.get(right, {})
        end = int(successor.get("parent_end_steps") or src["original_steps"])
        if not mask_can_rejoin(clips, cid, right) or end != crop.shape[2]:
            raise ValueError("锁后需要从当前重绘终点接续的下一镜头，请检查分支和截断位置。")
        ctx = load_tail_connect_context(project, None, right)
        v, a = ctx["right_video"], ctx["right_audio"]
        if (ctx["right_phase"] != end % 5 or a.shape[:-1] != audio.shape[:-1]
                or v.shape[:2] + v.shape[3:] != state.video.shape[:2] + state.video.shape[3:]):
            raise ValueError("锁后失败，下一镜头的尺寸或时间网格不匹配。")
        crop = torch.cat((crop, v[:, :, :, y:b, x:r].to(crop)), dim=2)
        audio = torch.cat((audio, a.to(audio)), dim=-1)
        vm = F.pad(vm, (0, 0, 0, 0, 0, v.shape[2]))
        am = F.pad(am, (0, a.shape[-1]))
        state = replace(state, right_steps=v.shape[2], right_ticks=a.shape[-1], rejoin={
            "original_clip_id": cid, "rejoin_clip_id": right,
            "prefix_frames": prefix,
            "bridge_rejoin_overlap_frames": ctx["bridge_rejoin_overlap_frames"],
        })
    return crop, audio, vm, am, state


def _project(mask, bounds, prefix, h, w, cfg, tail=0):
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3 or not all(mask.shape):
        raise ValueError("Expected a ComfyUI MASK [frames, height, width].")
    n = bounds[-1]
    if prefix not in bounds or prefix >= n:
        raise ValueError("Mask edit requires a prefix on the H3 temporal grid with an editable body.")
    body = n - prefix - tail
    if body <= 0 or tail < 0:
        raise ValueError("Invalid edit window")
    if len(mask) not in (1, n, body):
        raise ValueError(f"Mask has {len(mask)} frames. Expected {n} full, {body} visible, or one static mask.")
    if len(mask) == n:
        mask = mask[prefix:prefix + body]
    if abs(mask.shape[-1] * h / (mask.shape[-2] * w) - 1) > 0.02:
        raise ValueError("Mask aspect ratio differs from the full target. Use the same framing.")
    # One H3 token spans 2x2 VAE cells (32x32 pixels). Fuse binary
    # dilation and max reduction, without creating a full-resolution video copy.
    radius = cfg.mask_expand
    blocks = []
    detected = []
    for part in mask.split(8):
        part = part[:, None].float()
        if not torch.isfinite(part).all():
            raise ValueError("Non-finite values in MASK.")
        if part.shape[-2:] != (16*h, 16*w):
            part = F.interpolate(part, (16*h, 16*w), mode="nearest-exact")
        if cfg.mask_invert:
            # A missing track must never turn into a full-frame repaint.
            present = part.amax(dim=(1, 2, 3)) >= 0.05
            detected.append(present)
            part = (1 - part) * present[:, None, None, None]
        blocks.append(F.max_pool2d(part, 32 + 2*radius, 32, radius)[:, 0])
    frames = torch.cat(blocks) >= 0.05
    present = torch.cat(detected) if detected else None
    if present is not None and not present.any():
        raise ValueError("反选前的遮罩为空，请检查追踪对象和可见帧。Empty mask before inversion.")
    if len(frames) == 1:
        frames = frames.expand(body, -1, -1)
        if present is not None:
            present = present.expand(body)
    out = frames.new_zeros((len(bounds)-1, h//2, w//2))
    dt = cfg.mask_temporal_expand
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        if prefix <= a < prefix + body:
            block = frames[max(0, a-prefix-dt):b-prefix+dt].any(0)
            # H3 cannot freeze just one frame within a shared temporal token.
            # Protect that entire token even when temporal expansion is on.
            if present is not None:
                block = block & present[a-prefix:b-prefix].all()
            out[i] = block
    if present is not None and not present.all():
        logging.getLogger("minimax_prefix_stream").warning(
            "[Mask edit] Protected H3 groups containing %d missing tracking frames.", int((~present).sum()))
    if out.any() and out.flatten(1).all(1).any():
        logging.getLogger("minimax_prefix_stream").warning(
            "[Mask edit] At least one H3 time step covers the entire frame. Check mask selection and expansion.")
    return out


def _axis(lo, hi, limit, scale):
    # Work in tokens to keep both ends aligned, even at image edges.
    size = min(limit, max(16, math.ceil((hi-lo)*scale)))
    start = min(limit-size, max(0, (lo+hi-size)//2))
    return 2*start, 2*(start+size)


def prepare_region(video, audio, mask, prefix, cfg, source=None, force_full=False):
    cfg = normalize_mask_config(cfg)
    t, h, w = video.shape[2:]
    if h % 2 or w % 2:
        raise ValueError("H3 masked editing needs dimensions divisible by 32 pixels.")
    tokens = _project(mask, latent_boundaries(t), prefix, h, w, cfg, (source or {}).get("edit_tail", 0))
    coords = tokens.any(0).nonzero()
    if not len(coords):
        raise ValueError("No editable pixels in MASK. Check SAM object selection and protected prefix.")
    box = (0, 0, h, w)
    if not force_full and cfg.mask_crop != "Full":
        top, left = coords.amin(0).tolist()
        bottom, right = (coords.amax(0)+1).tolist()
        y, b = _axis(top, bottom, h//2, cfg.mask_margin)
        x, r = _axis(left, right, w//2, cfg.mask_margin)
        if cfg.mask_crop == "Fixed" or (b-y)*(r-x) < 0.8*h*w:
            box = (y, x, b, r)
    y, x, b, r = box
    vm = tokens[:, y//2:b//2, x//2:r//2].to(video.device, torch.float32)
    vm = vm.repeat_interleave(2, 1).repeat_interleave(2, 2)[None, None]
    blend = vm.clone()
    if cfg.mask_feather:
        radius = math.ceil(cfg.mask_feather/16)
        # Soften inward only. Protected spatial cells and prefix stay exact.
        blurred = F.avg_pool2d(vm[0], 2*radius+1, 1, radius, count_include_pad=False)
        blend *= torch.lerp(torch.ones_like(blurred), blurred, cfg.mask_feather/(16*radius))
    state = RegionEdit(video, audio, box, blend, source)
    return video[:, :, :, y:b, x:r].clone(), vm, state
