"""Scene-root Ref2V-Latent helper (tail append into minimax_refs).

Appends a short phase-0 aligned scene-root video latent block to the tail of
``conditioning[*][1]["minimax_refs"]`` after text encoding so DiT can read
non-timeline appearance context without prompt edits or VAE round-trips.
Skipped automatically when the user supplies an external ref_video or uses Off.
"""
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .long_video_director import _pad_keyframe_spatial
except (ImportError, ValueError):
    from pipeline.long_video_director import _pad_keyframe_spatial

log = logging.getLogger("minimax_prefix_stream")

ROOT_REF2V_TAG = "_minimax_root_ref2v"


def is_root_ref2v_enabled(anchor_sink_mode: Any) -> bool:
    """Return True for all active anti-degradation modes, False for Off/disabled."""
    text = str(anchor_sink_mode or "").strip().lower()
    if not text or text.startswith("off") or text in ("none", "0", "disabled"):
        return False
    return True


def has_external_video_reference(conditioning: Any) -> bool:
    """Return True iff conditioning carries a user-supplied video reference."""
    for item in conditioning or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], dict):
            continue
        for ref in item[1].get("minimax_refs") or []:
            if (
                isinstance(ref, dict)
                and not ref.get(ROOT_REF2V_TAG)
                and ref.get("kind") in ("video", "video_audio")
            ):
                return True
    return False


def _extract_video_tensor(obj: Any) -> Optional[torch.Tensor]:
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, dict) and "samples" in obj:
        samples = obj["samples"]
        if isinstance(samples, torch.Tensor) and not getattr(samples, "is_nested", False):
            return samples
        if hasattr(samples, "unbind"):
            return samples.unbind()[0]
    return None


def _window_sharpness_score(chunk_5d: torch.Tensor) -> float:
    # Score MID+HF spatial sharpness on structural channels 0..13.
    ch = chunk_5d[0, :14].float().transpose(0, 1)  # [T, 14, H, W]
    s7 = F.avg_pool2d(F.pad(ch, (3, 3, 3, 3), mode="replicate"), 7, 1)
    return float((ch - s7).square().mean().sqrt().item())


def select_root_ref_window(
    root_t: int,
    target_t: int,
    root_video: Optional[torch.Tensor] = None,
) -> Optional[Tuple[int, int]]:
    """Select a phase-0 aligned (start_step, ref_steps) window inside the VRAM-safe budget.

    Targets <= 42 latent steps (124f / 141f) receive 12 clean root steps (total <= 54);
    longer windows (> 42 steps, e.g. 158f / 175f) receive 7 clean root steps so total
    sequence length stays within the verified 54-step single-GPU budget. When ``root_video``
    is supplied, scores phase-0 interior candidates by ch 0..13 spatial MID+HF sharpness.
    """
    rt = int(root_t)
    tt = int(target_t)
    if rt < 7:
        return None
    ref_steps = 12 if (tt <= 42 and rt >= 12) else 7
    max_start = max(0, ((rt - ref_steps - 5) // 5) * 5)
    if max_start + ref_steps > rt:
        max_start = max(0, ((rt - ref_steps) // 5) * 5)
    if max_start + ref_steps > rt:
        return None

    r = _extract_video_tensor(root_video) if root_video is not None else None
    if r is not None and r.ndim == 5 and int(r.shape[1]) >= 14 and int(r.shape[2]) >= rt:
        first_cand = 5 if max_start >= 5 else 0
        cands = [s0 for s0 in range(first_cand, max_start + 1, 5) if s0 + ref_steps <= int(r.shape[2])]
        if len(cands) > 1:
            best_s0 = None
            best_score = -1.0
            for s0 in cands:
                chunk = r[:, :, s0 : s0 + ref_steps]
                if not bool(torch.isfinite(chunk).all()):
                    continue
                score = _window_sharpness_score(chunk)
                if score > best_score:
                    best_score = score
                    best_s0 = s0
            if best_s0 is not None:
                return best_s0, ref_steps
    return max_start, ref_steps


def append_root_video_ref(
    conditioning: List[Any],
    root_video: Any,
    target_video: Optional[torch.Tensor] = None,
    start_step: Optional[int] = None,
    ref_steps: Optional[int] = None,
) -> Tuple[List[Any], Optional[Dict[str, int]]]:
    """Append a tagged clean root video latent block to the tail of minimax_refs.

    Returns ``(conditioning_out, info_dict)``; on skip/incompatibility returns
    ``(conditioning, None)`` without mutating the caller's list or dicts.
    """
    if not conditioning or has_external_video_reference(conditioning):
        return conditioning, None

    r = _extract_video_tensor(root_video)
    if r is None or r.ndim != 5 or tuple(r.shape[:2]) != (1, 24) or int(r.shape[2]) < 7:
        return conditioning, None
    if not bool(torch.isfinite(r).all()):
        return conditioning, None

    if target_video is not None:
        tv = _extract_video_tensor(target_video)
        if tv is None or tv.ndim != 5 or tuple(r.shape[3:]) != tuple(tv.shape[3:]):
            return conditioning, None
        target_t = int(tv.shape[2])
    else:
        target_t = 47

    if start_step is None or ref_steps is None:
        window = select_root_ref_window(int(r.shape[2]), target_t, root_video=r)
        if window is None:
            return conditioning, None
        s0, count = window
    else:
        s0, count = int(start_step), int(ref_steps)
        if s0 < 0 or s0 % 5 != 0 or count < 5 or s0 + count > int(r.shape[2]):
            return conditioning, None

    z = _pad_keyframe_spatial(r[:, :, s0 : s0 + count].detach().float().cpu()).contiguous().clone()
    if not bool(torch.isfinite(z).all()):
        return conditioning, None

    ref_block = {
        "kind": "video",
        "latent_t": int(z.shape[2]),
        "latent_h": int(z.shape[3]),
        "latent_w": int(z.shape[4]),
        "ref_audio_t": 0,
        "latent": z,
        "audio_latent": None,
        ROOT_REF2V_TAG: True,
    }

    out: List[Any] = []
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], dict):
            out.append(item)
            continue
        embedding, extra = item
        updated = dict(extra)
        prior_refs = [
            dict(rb)
            for rb in (updated.get("minimax_refs") or ())
            if not (isinstance(rb, dict) and rb.get(ROOT_REF2V_TAG))
        ]
        prior_refs.append(dict(ref_block))
        updated["minimax_refs"] = prior_refs
        out.append([embedding, updated])

    info = {"start_step": s0, "end_step": s0 + count, "ref_steps": count}
    return out, info


def append_root_multikey_ref(
    conditioning: List[Any],
    root_video: Any,
    target_video: Optional[torch.Tensor] = None,
) -> Tuple[List[Any], Optional[Dict[str, Any]]]:
    """Append one sharp 5-step video cycle plus up to 3 interior p0 I-frames to minimax_refs.

    Falls back to ``append_root_video_ref`` when ``7 <= root_t < 10``. Never mutates caller dicts.
    """
    if not conditioning or has_external_video_reference(conditioning):
        return conditioning, None

    r = _extract_video_tensor(root_video)
    if r is None or r.ndim != 5 or tuple(r.shape[:2]) != (1, 24) or int(r.shape[2]) < 7:
        return conditioning, None
    if not bool(torch.isfinite(r).all()):
        return conditioning, None
    if target_video is not None:
        tv = _extract_video_tensor(target_video)
        if tv is None or tv.ndim != 5 or tuple(r.shape[3:]) != tuple(tv.shape[3:]):
            return conditioning, None

    rt = int(r.shape[2])
    if rt < 10:
        return append_root_video_ref(conditioning, root_video, target_video=target_video)

    max_c0 = max(0, ((rt - 10) // 5) * 5)
    first_c0 = 5 if max_c0 >= 5 else 0
    cands = [s0 for s0 in range(first_c0, max_c0 + 1, 5) if s0 + 5 <= rt]
    c0 = None
    best_score = -1.0
    for s0 in cands:
        chunk = r[:, :, s0 : s0 + 5]
        if not bool(torch.isfinite(chunk).all()):
            continue
        score = _window_sharpness_score(chunk)
        if score > best_score:
            best_score = score
            c0 = s0
    if c0 is None:
        return conditioning, None

    pool = [t for t in range(5, rt - 5, 5) if (t < c0 or t >= c0 + 10) and bool(torch.isfinite(r[:, :, t : t + 1]).all())]
    if len(pool) < 3:
        pool = [t for t in range(0, rt - 5, 5) if (t < c0 or t >= c0 + 5) and bool(torch.isfinite(r[:, :, t : t + 1]).all())]
    if len(pool) <= 3:
        keys = pool
    else:
        step = len(pool) / 3.0
        keys = [pool[int(round(i * step))] for i in range(3)]

    z5 = _pad_keyframe_spatial(r[:, :, c0 : c0 + 5].detach().float().cpu()).contiguous().clone()
    h_dim, w_dim = int(z5.shape[3]), int(z5.shape[4])
    blocks: List[Dict[str, Any]] = [
        {
            "kind": "video",
            "latent_t": 5,
            "latent_h": h_dim,
            "latent_w": w_dim,
            "ref_audio_t": 0,
            "latent": z5,
            "audio_latent": None,
            ROOT_REF2V_TAG: True,
        }
    ]
    for tk in keys:
        z1 = _pad_keyframe_spatial(r[:, :, tk : tk + 1].detach().float().cpu()).contiguous().clone()
        blocks.append(
            {
                "kind": "image",
                "latent_t": 1,
                "latent_h": h_dim,
                "latent_w": w_dim,
                "ref_audio_t": 0,
                "latent": z1,
                "audio_latent": None,
                ROOT_REF2V_TAG: True,
            }
        )

    out: List[Any] = []
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], dict):
            out.append(item)
            continue
        embedding, extra = item
        updated = dict(extra)
        prior_refs = [
            dict(rb)
            for rb in (updated.get("minimax_refs") or ())
            if not (isinstance(rb, dict) and rb.get(ROOT_REF2V_TAG))
        ]
        prior_refs.extend(dict(b) for b in blocks)
        updated["minimax_refs"] = prior_refs
        out.append([embedding, updated])

    info = {
        "video_start": c0,
        "video_steps": 5,
        "p0_keys": keys,
        "total_ref_steps": 5 + len(keys),
    }
    return out, info


class MiniMaxRef2VLatentInject:
    """Standalone helper node wrapping append_root_video_ref for manual debugging."""

    CATEGORY = "MiniMaxH3/Experimental"
    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "inject"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "scene_root": ("LATENT",),
                "start_step": ("INT", {"default": 30, "min": 0, "max": 10000, "step": 5}),
                "ref_steps": ("INT", {"default": 12, "min": 5, "max": 100}),
            }
        }

    def inject(self, conditioning, scene_root, start_step=30, ref_steps=12):
        out_cond, info = append_root_video_ref(
            conditioning,
            scene_root,
            start_step=start_step,
            ref_steps=ref_steps,
        )
        if info is None:
            raise ValueError(
                f"Incompatible scene_root or external video reference for [{start_step}:{start_step + ref_steps}]"
            )
        log.info(
            "[Ref2V-Latent] Appended tail video ref [%d:%d] (%d steps)",
            info["start_step"],
            info["end_step"],
            info["ref_steps"],
        )
        return (out_cond,)
