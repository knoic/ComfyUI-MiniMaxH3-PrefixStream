"""Adaptive H3 continuation, with a separate legacy seven-step reference."""
import copy
import logging
import torch
import torch.nn.functional as F

log = logging.getLogger("minimax_prefix_stream")


def select_quiet_window(
    root_video,
    root_audio,
    span=10,
    energy_ratio_threshold=1.35,
    min_delta=0.02,
):
    """Return the quietest phase-0 aligned root window start if default tail is notably louder."""
    if not torch.is_tensor(root_video) or not torch.is_tensor(root_audio):
        return None
    if root_video.ndim != 5 or tuple(root_video.shape[:2]) != (1, 24):
        return None
    if root_audio.ndim != 4 or tuple(root_audio.shape[:3]) != (1, 32, 2):
        return None
    rt = int(root_video.shape[2])
    ta = int(root_audio.shape[3])
    sp = int(span)
    if sp <= 0 or rt < sp + 2 or ta <= 0:
        return None

    last = rt - sp - 2
    if last < 0 or last % 5 != 0:
        return None

    frame_per_token = (1, 4, 4, 4, 4)
    bounds = [0]
    for k in range(rt):
        bounds.append(bounds[-1] + frame_per_token[k % 5])

    def _window_rms(s0):
        f0 = bounds[s0]
        f1 = bounds[s0 + sp]
        a0 = max(0, min(ta - 1, round(f0 * 40 / 24)))
        a1 = max(a0 + 1, min(ta, round(f1 * 40 / 24)))
        seg = root_audio[..., a0:a1].float()
        if not bool(torch.isfinite(seg).all()):
            return float("inf")
        return float(seg.square().mean().sqrt().item())

    interior_max = rt - sp - 5
    if rt >= sp + 7 and interior_max >= 0:
        cands = list(range(0, interior_max + 1, 5))
    else:
        cands = list(range(0, last + 1, 5))
    if last not in cands:
        cands.append(last)

    rms_map = {s0: _window_rms(s0) for s0 in cands}
    last_rms = rms_map[last]
    if not torch.isfinite(torch.tensor(last_rms)):
        return None
    best_s0 = min(cands, key=lambda s0: (rms_map[s0], -s0))
    best_rms = rms_map[best_s0]
    if best_s0 == last or not torch.isfinite(torch.tensor(best_rms)):
        return None
    if last_rms > float(energy_ratio_threshold) * best_rms and (last_rms - best_rms) >= float(min_delta):
        return int(best_s0)
    return None


def select_window(root, seam, match, span=10):
    # Score contiguous two-cycle windows by their actual next two phases.
    last = root.shape[2] - span - 2
    if not match:
        return last, None
    from .anchor_sink import _H3_LATENT_RGB_FACTORS
    def features(x):
        rgb = torch.einsum("cthw,cd->tdhw", x[0].float().cpu(), _H3_LATENT_RGB_FACTORS)
        h, w = rgb.shape[-2:]
        def pool(y, n):
            return F.adaptive_avg_pool2d(y, (n, n)).flatten(1)
        return pool(rgb, 8), pool(rgb[:, :, h//8:h//2, w//4:3*w//4], 12)
    a, b = features(root)
    c, d = features(seam)
    def similarity(x, y):
        return F.cosine_similarity(x, y).mean()
    scores = []
    for i in range(span, last+span+1, 5):
        local = b[i:i+2]
        score = (.25*similarity(a[i:i+2], c) + .6*similarity(local, d)
                 + .15*similarity(local.diff(dim=0), d.diff(dim=0)))
        scores.append((float(score), i-span))
    score, start = max(scores)
    return start, score


def gap_layout(layout, gap, span=10):
    # Keep the original text and image references; shift all target audio and
    # only video rows after the first ten steps. Each frame spans 5/3 ticks.
    shifted = copy.copy(layout)
    pos = layout.position_ids.clone()
    steps = layout.signature[1]
    for a, b, kind in layout.segments:
        if kind == "video":
            if (b-a) % steps:
                raise ValueError("Unexpected H3 video grid")
            a += span*((b-a)//steps)
        elif kind != "audio":
            continue
        pos[a:b, 0] += gap*5/3
    shifted.position_ids = pos
    return shifted


def make_wrappers(window, first, last, gap, full_middle=False, drift=None):
    def diffusion(executor, x, timestep, context, transformer_options, minimax_payload=None,
                  denoise_mask=None, **kw):
        sigmas = transformer_options["sample_sigmas"][:-1]
        if full_middle and len(sigmas)!=7:
            raise ValueError("12-step middle refresh requires exactly seven sampling steps")
        sigma = float(timestep.flatten()[0])/1000
        step = int((sigmas-sigma).abs().argmin())+1
        active = first <= step <= (last or len(sigmas))
        if drift is not None:
            if len(sigmas)!=7 or x[0].shape[2]!=47 or denoise_mask is None or not bool(
                    (denoise_mask[:,:,:12]==0).all() & (denoise_mask[:,:,12:]==1).all()):
                raise ValueError("Phase drift requires seven Euler steps and a 12+35 frozen-prefix video mask")
            active = active and drift.mode=="C"
            if drift.mode=="A":
                x = [drift.history(x[0]), *x[1:]]
        log.info("[RefreshV2] step=%d sigma=%.5f refresh=%s gap=%d", step, sigma, active, gap if active else 0)
        if active:
            v = x[0].clone()
            if denoise_mask is None or not bool((denoise_mask[:, :, :12] == 0).all()):
                raise ValueError("Refresh V2 requires a frozen 12-step prefix")
            count = 12 if full_middle and step in (5,6) else 10
            log.info("[RefreshV2] root steps=%d", count)
            v[:, :, :count] = window[:, :, :count].to(v)
            x = [v, *x[1:]]
            if gap:
                payload = dict(minimax_payload or {})
                layout = payload.get("layout")
                if layout is None:
                    from comfy.ldm.minimax.model import PackedLayout
                    layout = PackedLayout(context.shape[1], *v.shape[2:], x[1].shape[-1],
                                          keyframes=payload.get("keyframes"), refs=payload.get("refs"))
                payload["layout"] = gap_layout(layout, gap)
                minimax_payload = payload
        out = executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload,
                       denoise_mask=denoise_mask, **kw)
        if drift is not None and drift.mode in ("B","C"):
            out = [drift.velocity(step,x[0],out[0],sigma),*out[1:]]
        return out

    def restore(executor, noise, latent_image, *args, **kwargs):
        import comfy.utils
        shapes = kwargs["latent_shapes"]
        prefix = comfy.utils.unpack_latents(latent_image, shapes)[0][:, :, :12].clone()
        result = executor(noise, latent_image, *args, **kwargs)
        parts = list(comfy.utils.unpack_latents(result, shapes))
        parts[0] = parts[0].clone()
        parts[0][:, :, :12] = prefix.to(parts[0])
        return comfy.utils.pack_latents(parts)[0]
    return diffusion, restore


def legacy_guard(wrappers):
    """Keep legacy runs exact; bypass an incompatible sampler before its first call."""
    from contextvars import ContextVar
    enabled = ContextVar("h3_legacy_seven", default=False)
    diffusion, restore = wrappers

    def inner(executor, *args, **kwargs):
        if enabled.get():
            return diffusion(executor, *args, **kwargs)
        return executor(*args, **kwargs)

    def outer(executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
        solver = getattr(getattr(sampler, "sampler_function", None), "__name__", "")
        if len(sigmas) != 8 or solver != "sample_euler":
            log.warning("[Refresh] Legacy 7 requires seven Euler intervals, keeping native history")
            return executor(noise, latent_image, sampler, sigmas, *args, **kwargs)
        token = enabled.set(True)
        try:
            return restore(executor, noise, latent_image, sampler, sigmas, *args, **kwargs)
        finally:
            enabled.reset(token)
    return inner, outer


class RefreshV2:
    CATEGORY = "MiniMaxH3/Experimental"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "target": ("LATENT",), "scene_root": ("LATENT",),
            "first_step": ("INT", {"default": 2, "min": 1, "max": 1000}),
            "last_step": ("INT", {"default": 0, "min": 0, "max": 1000, "tooltip": "0 = through final step"}),
            "match_window": ("BOOLEAN", {"default": False}),
            "gap_frames": (["0", "17", "51"],),
        }, "optional": {
            "full_middle": ("BOOLEAN", {"default": False, "tooltip": "Replace the full prefix during eligible middle updates (legacy: steps 5 and 6)."}),
            "root_start": ("INT", {"default": -1, "min": -1, "max": 10000,
                                  "tooltip": "-1 = automatic. Otherwise use a multiple of 5 from a preselected root window."}),
            "phase_drift": (["Off", "A", "B", "C"], {"default":"C", "tooltip": "Off: refresh only. A: history drift only. B: prediction only. C: refresh and adaptive prediction."}),
            "schedule": (["Auto","Legacy 7"], {"tooltip":"Auto follows the sampler sigma grid. Legacy 7 replays the 158/39 Euler experiment."}),
        }}

    def patch(self, model, target, scene_root, first_step, last_step, match_window, gap_frames,
              full_middle=False, root_start=-1, phase_drift="Off", schedule="Auto"):
        from .refresh_auto import make_auto
        if not target.get("minimax_prefix_frames"):
            return (model,)
        if last_step and last_step < first_step:
            raise ValueError("Last step must follow first step")
        if "." in __package__:
            from ..engine.h3_grid import steps_for_frames
        else:
            from engine.h3_grid import steps_for_frames
        prefix = steps_for_frames(int(target["minimax_prefix_frames"]))
        if not prefix or prefix%5!=2 or prefix<7:
            log.warning("[Refresh Auto] No full cycle before seam, keeping native history")
            return (model,)
        def video(latent):
            x = latent["samples"]
            return x if isinstance(x, torch.Tensor) and not x.is_nested else x.unbind()[0]
        v, r = video(target), video(scene_root)
        if (r.ndim != 5 or v.ndim != 5 or r.shape[:2] != (1,24) or v.shape[:2] != (1,24)
                or r.shape[3:] != v.shape[3:] or r.shape[2]<7 or r.shape[2]%5 != 2
                or v.shape[2]<prefix+5 or v.shape[2]%5!=2 or scene_root.get("minimax_prefix_frames")
                or scene_root.get("minimax_video_start_step",0)):
            log.warning("[Refresh Auto] Incompatible scene root or target; keeping native history")
            return (model,)
        span = min(prefix,r.shape[2])-2
        if full_middle and (int(gap_frames) or span!=prefix-2):
            log.warning("[Refresh Auto] Disabling full_middle for gap or short root")
            full_middle=False
        if root_start != -1 and (match_window or root_start<0 or root_start%5 or root_start+span+2>r.shape[2]):
            raise ValueError("Select a phase-aligned root window with match_window off")
        # A short root limits the replacement span, not the position of the seam.
        seam = v[:, :, prefix-2:prefix]
        start, score = select_window(r, seam, match_window,span) if root_start == -1 else (root_start,None)
        log.info("[Refresh] prefix=%d root=%d:%d score=%s mode=%s",prefix,start,start+span,score,phase_drift)
        window=r[:,:,start:start+span+2].detach().cpu().clone()
        if schedule=="Legacy 7":
            if prefix!=12 or v.shape[2]!=47 or r.shape[2]!=47:
                log.warning("[Refresh] Legacy 7 requires 158/39; keeping native history")
                return (model,)
            from .refresh_drift import PhaseDrift
            drift=PhaseDrift(r,phase_drift) if phase_drift!="Off" else None
            wrappers=legacy_guard(make_wrappers(window,first_step,last_step,int(gap_frames),full_middle,drift))
        else:
            wrappers=make_auto(r,window,prefix,v.shape[2],phase_drift,first_step,last_step,int(gap_frames),full_middle)
        from comfy.patcher_extension import WrappersMP
        result = model.clone()
        for kind, wrapper in zip((WrappersMP.DIFFUSION_MODEL, WrappersMP.OUTER_SAMPLE), wrappers):
            result.remove_wrappers_with_key(kind, "h3_refresh_v2")
            result.add_wrapper_with_key(kind, "h3_refresh_v2", wrapper)
        return (result,)
