"""Two-pass sampling helpers for MiniMax H3 PrefixStream.

Provides pure, unit-testable primitives shared by MiniMaxPrefixCacheApplier,
MiniMaxSecondPassPrepare, and the OUTER_SAMPLE / DIFFUSION_MODEL wrappers:
- Sigma grid stage detection (intermediate SplitSigmas vs final clean pass).
- Lightweight runtime sigma tracker attached around Pass 1 sampling.
- Anti-aliased spatial latent resize and optional latent upscale model wrapper.
- Conditioning spatial alignment (preserving external refs while refreshing
  internal root Ref2V / sink anchor tags for High-Res Pass 2).
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .ref2v_latent_inject import ROOT_REF2V_TAG
except (ImportError, ValueError):
    ROOT_REF2V_TAG = "_minimax_root_ref2v"

logger = logging.getLogger("minimax_prefix_stream")

TWO_PASS_CTX_KEY = "minimax_two_pass_ctx"
PASS1_VIDEO_KEY = "minimax_pass1_video"
PASS_TRACKER_WRAPPER_KEY = "minimax_h3_pass_tracker"
SINK_ANCHOR_TAG = "_minimax_sink_anchor"

PASS2_AUDIO_MODES = (
    "Auto (Recommended)",
    "Lock Pass 1 Audio (Video Refine Only)",
    "Continue Audio Denoise (Split / Joint Refine)",
)


def _sigmas_to_list(sigmas: Any) -> Optional[List[float]]:
    if sigmas is None:
        return None
    if torch.is_tensor(sigmas):
        if sigmas.ndim == 0:
            vals = [float(sigmas.item())]
        elif sigmas.ndim == 1:
            vals = [float(v) for v in sigmas.detach().double().cpu().tolist()]
        else:
            vals = [float(v) for v in sigmas.detach().double().cpu().flatten().tolist()]
    elif isinstance(sigmas, (list, tuple)):
        try:
            vals = [float(v) for v in sigmas]
        except (TypeError, ValueError):
            return None
    else:
        return None
    if not vals or not all(math.isfinite(v) for v in vals):
        return None
    return vals


def extract_sigmas_from_outer_args(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
    """Extract `sigmas` from ComfyUI OUTER_SAMPLE wrapper arguments.

    ComfyUI calls OUTER_SAMPLE wrappers with:
    ``(executor, noise, latent_image, sampler, sigmas, *extra, **kwargs)``.
    """
    if isinstance(kwargs, dict) and "sigmas" in kwargs and kwargs["sigmas"] is not None:
        return kwargs["sigmas"]
    if args is not None and len(args) >= 4:
        return args[3]
    return None


def is_final_sigma_grid(sigmas: Any, tol: float = 1e-4) -> bool:
    """Return True when sigmas ends at ~0 (final clean pass) or is absent (legacy mocks)."""
    vals = _sigmas_to_list(sigmas)
    if vals is None:
        return True
    return vals[-1] <= float(tol)


def is_partial_refine_grid(sigmas: Any, threshold: float = 0.985) -> bool:
    """Return True when sigmas starts below full noise (partial denoise refine / SplitSigmas pass 2)."""
    vals = _sigmas_to_list(sigmas)
    if vals is None or len(vals) < 2:
        return False
    return vals[0] < float(threshold)


def set_model_two_pass_ctx(model_patcher: Any, ctx: Dict[str, Any]) -> Any:
    """Attach ``ctx`` to a cloned ModelPatcher's ``model_options`` without polluting LATENT."""
    if model_patcher is None or not isinstance(ctx, dict):
        return model_patcher
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    opts = getattr(cloned, "model_options", None)
    if not isinstance(opts, dict):
        return cloned
    new_opts = dict(opts)
    new_opts[TWO_PASS_CTX_KEY] = ctx
    try:
        cloned.model_options = new_opts
    except AttributeError:
        opts[TWO_PASS_CTX_KEY] = ctx
    return cloned


def get_model_two_pass_ctx(model_patcher: Any) -> Optional[Dict[str, Any]]:
    """Return the Two-Pass context dict stored on ``model_patcher.model_options``, if any."""
    if model_patcher is None:
        return None
    opts = getattr(model_patcher, "model_options", None)
    if not isinstance(opts, dict):
        return None
    ctx = opts.get(TWO_PASS_CTX_KEY)
    return ctx if isinstance(ctx, dict) else None


def clear_model_two_pass_ctx(model_patcher: Any) -> Any:
    """Return a cloned ModelPatcher with ``TWO_PASS_CTX_KEY`` removed from ``model_options``."""
    if model_patcher is None:
        return model_patcher
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    opts = getattr(cloned, "model_options", None)
    if not isinstance(opts, dict) or TWO_PASS_CTX_KEY not in opts:
        return cloned
    new_opts = dict(opts)
    new_opts.pop(TWO_PASS_CTX_KEY, None)
    try:
        cloned.model_options = new_opts
    except AttributeError:
        opts.pop(TWO_PASS_CTX_KEY, None)
    return cloned


def clear_pass_tracker_wrapper(model_patcher: Any) -> Any:
    """Return a clone with the Pass 1 sigma tracker wrapper removed."""
    if model_patcher is None:
        return model_patcher
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP

        outer_key = WrappersMP.OUTER_SAMPLE
    except Exception:
        outer_key = "outer_sample"
    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(outer_key, PASS_TRACKER_WRAPPER_KEY)
    return cloned


def attach_pass_tracker_wrapper(model_patcher: Any, runtime_dict: Dict[str, Any]) -> Any:
    """Attach (replacing any prior tracker) an OUTER_SAMPLE wrapper recording Pass 1 sigma bounds."""
    if model_patcher is None or not isinstance(runtime_dict, dict):
        return model_patcher
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP

        outer_key = WrappersMP.OUTER_SAMPLE
    except Exception:
        outer_key = "outer_sample"
    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(outer_key, PASS_TRACKER_WRAPPER_KEY)

    def _tracker(executor, *args, **kwargs):
        sigmas = extract_sigmas_from_outer_args(args, kwargs)
        vals = _sigmas_to_list(sigmas)
        if vals is not None:
            runtime_dict["sigma_start"] = vals[0]
            runtime_dict["sigma_end"] = vals[-1]
            runtime_dict["steps"] = max(0, len(vals) - 1)
            runtime_dict["ended_clean"] = vals[-1] <= 1e-4

        latent_image = args[1] if len(args) >= 2 else kwargs.get("latent_image")
        denoise_mask = args[4] if len(args) >= 5 else kwargs.get("denoise_mask")
        is_intermediate = bool(vals is not None and vals[-1] > 1e-4)
        saved_latent = None
        if is_intermediate and torch.is_tensor(latent_image) and torch.is_tensor(denoise_mask):
            saved_latent = latent_image.detach().clone()

        out = executor(*args, **kwargs)
        if (
            saved_latent is not None
            and torch.is_tensor(out)
            and torch.is_tensor(denoise_mask)
        ):
            try:
                frozen = denoise_mask.to(device=out.device) <= 1e-6
                if frozen.shape == out.shape or (
                    frozen.ndim == out.ndim
                    and all(fs == os or fs == 1 for fs, os in zip(frozen.shape, out.shape))
                ):
                    if bool(frozen.any()):
                        out = torch.where(
                            frozen.expand_as(out),
                            saved_latent.to(device=out.device, dtype=out.dtype),
                            out,
                        )
                else:
                    shapes = kwargs.get("latent_shapes")
                    if shapes is not None and len(shapes) > 1:
                        import comfy.utils

                        out_parts = list(comfy.utils.unpack_latents(out, shapes))
                        lat_parts = list(comfy.utils.unpack_latents(saved_latent, shapes))
                        mask_parts = list(comfy.utils.unpack_latents(denoise_mask, shapes))
                        changed = False
                        for idx in range(min(len(out_parts), len(lat_parts), len(mask_parts))):
                            fp = mask_parts[idx].to(device=out_parts[idx].device) <= 1e-6
                            if bool(fp.any()):
                                out_parts[idx] = torch.where(
                                    fp.expand_as(out_parts[idx]),
                                    lat_parts[idx].to(device=out_parts[idx].device, dtype=out_parts[idx].dtype),
                                    out_parts[idx],
                                )
                                changed = True
                        if changed:
                            out = comfy.utils.pack_latents(out_parts)[0]
            except (RuntimeError, ValueError, TypeError) as exc:
                logger.warning("[Pass Tracker] Intermediate prefix restore skipped: %s", exc)
        return out

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(outer_key, PASS_TRACKER_WRAPPER_KEY, _tracker)
    return cloned


def resize_video_latent(video_5d: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Spatially resize a 5D H3 video latent ``[B, C, T, H, W]`` with antialias on downscale."""
    if video_5d is None or not torch.is_tensor(video_5d) or video_5d.ndim != 5:
        raise ValueError("resize_video_latent expects a 5D tensor [B, C, T, H, W]")
    th, tw = int(target_h), int(target_w)
    if th <= 0 or tw <= 0:
        raise ValueError(f"Invalid target latent size: ({th}, {tw})")
    b, c, t, h, w = video_5d.shape
    if (h, w) == (th, tw):
        return video_5d
    orig_dtype = video_5d.dtype
    flat = video_5d.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
    resized = F.interpolate(
        flat,
        size=(th, tw),
        mode="bilinear",
        align_corners=False,
        antialias=(th < h or tw < w),
    )
    out = resized.reshape(b, t, c, th, tw).permute(0, 2, 1, 3, 4).contiguous()
    if out.dtype != orig_dtype:
        out = out.to(dtype=orig_dtype)
    return out


def upscale_video_latent(
    video_5d: torch.Tensor,
    target_h: int,
    target_w: int,
    upscale_model: Any = None,
) -> torch.Tensor:
    """Upscale (or resize) a 5D H3 video latent to ``(target_h, target_w)``.

    Uses a loaded MiniMax H3 ``LATENT_UPSCALE_MODEL`` (either our unified 2D/3D
    ``H3LatentUpscalerHandle`` or ComfyUI's built-in 3D ``CoreModelPatcher``)
    when supplied and upscaling; otherwise falls back cleanly to bilinear
    spatial interpolation.
    """
    if video_5d is None or not torch.is_tensor(video_5d) or video_5d.ndim != 5:
        raise ValueError("upscale_video_latent expects a 5D tensor [B, C, T, H, W]")
    th, tw = int(target_h), int(target_w)
    t, h, w = int(video_5d.shape[2]), int(video_5d.shape[3]), int(video_5d.shape[4])
    if (h, w) == (th, tw):
        return video_5d

    if upscale_model is not None and th >= h and tw >= w:
        size = (t, th, tw)
        if getattr(upscale_model, "is_h3_latent_upscaler_handle", False) and callable(
            getattr(upscale_model, "upscale", None)
        ):
            return upscale_model.upscale(video_5d, size)

        model_obj = getattr(upscale_model, "model", None)
        if callable(model_obj):
            try:
                import comfy.model_management as mm

                mem_req = model_obj.memory_required(video_5d.shape, size) if hasattr(model_obj, "memory_required") else 0
                if hasattr(upscale_model, "model_patches_models"):
                    mm.load_models_gpu([upscale_model], memory_required=mem_req)
                load_dev = getattr(upscale_model, "load_device", video_5d.device)
                model_dtype = upscale_model.model_dtype() if hasattr(upscale_model, "model_dtype") else video_5d.dtype
                inter_dev = mm.intermediate_device()
            except ImportError:
                load_dev = getattr(upscale_model, "load_device", video_5d.device)
                model_dtype = upscale_model.model_dtype() if hasattr(upscale_model, "model_dtype") else video_5d.dtype
                inter_dev = video_5d.device
            with torch.no_grad():
                up = model_obj(video_5d.to(device=load_dev, dtype=model_dtype), size)
            return up.to(device=inter_dev, dtype=video_5d.dtype).contiguous()
        if callable(upscale_model):
            with torch.no_grad():
                up = upscale_model(video_5d, size)
            return up.to(device=video_5d.device, dtype=video_5d.dtype).contiguous()

    if th > h or tw > w:
        logger.info(
            "[Second Pass] No upscale_model connected; using bilinear latent upscale (%dx%d -> %dx%d).",
            w * 16, h * 16, tw * 16, th * 16,
        )
    return resize_video_latent(video_5d, th, tw)


def resolve_pass2_latent_hw(
    src_h: int,
    src_w: int,
    width: int = 0,
    height: int = 0,
    upscale_factor: float = 1.5,
    parent_hw: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int]:
    """Resolve target Pass 2 latent ``(H, W)`` aligned to H3's 32px pixel (2 latent) grid."""
    sh, sw = int(src_h), int(src_w)
    w_req = int(width or 0)
    h_req = int(height or 0)
    if w_req > 0 and h_req > 0:
        w_px = max(32, round(w_req / 32.0) * 32)
        h_px = max(32, round(h_req / 32.0) * 32)
        return h_px // 16, w_px // 16
    if w_req > 0:
        w_px = max(32, round(w_req / 32.0) * 32)
        h_px = max(32, round((w_px * (sh / float(max(1, sw)))) / 32.0) * 32)
        return h_px // 16, w_px // 16
    if h_req > 0:
        h_px = max(32, round(h_req / 32.0) * 32)
        w_px = max(32, round((h_px * (sw / float(max(1, sh)))) / 32.0) * 32)
        return h_px // 16, w_px // 16

    factor = float(upscale_factor if upscale_factor is not None else 1.5)
    if factor <= 1.0 + 1e-4:
        return sh, sw

    if (
        parent_hw is not None
        and len(parent_hw) == 2
        and int(parent_hw[0]) >= sh
        and int(parent_hw[1]) >= sw
        and (int(parent_hw[0]), int(parent_hw[1])) != (sh, sw)
    ):
        return int(parent_hw[0]), int(parent_hw[1])

    w_px = max(32, round((sw * 16 * factor) / 32.0) * 32)
    h_px = max(32, round((sh * 16 * factor) / 32.0) * 32)
    return h_px // 16, w_px // 16


def adapt_conditioning_for_pass2(
    conditioning: Any,
    target_h: int,
    target_w: int,
    upscale_model: Any = None,
    strip_root_ref2v: bool = True,
    strip_sink_anchors: bool = True,
) -> Any:
    """Return a non-mutating copy of conditioning aligned to Pass 2 latent resolution.

    - Strips internal Pass 1 ``ROOT_REF2V_TAG`` refs and ``SINK_ANCHOR_TAG`` keyframes
      when requested so Pass 2 can re-attach fresh High-Res anchors.
    - Resizes remaining user ``minimax_keyframes`` latents to ``(target_h, target_w)``.
    - Leaves external ``minimax_refs`` untouched (PackedLayout supports independent sizes).
    """
    if not conditioning:
        return conditioning
    th, tw = int(target_h), int(target_w)
    out: List[Any] = []
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], dict):
            out.append(item)
            continue
        embedding, extra = item
        updated = dict(extra)

        if strip_root_ref2v and updated.get("minimax_refs") is not None:
            updated["minimax_refs"] = [
                dict(rb)
                for rb in (updated.get("minimax_refs") or ())
                if not (isinstance(rb, dict) and rb.get(ROOT_REF2V_TAG))
            ]

        if updated.get("minimax_keyframes") is not None:
            new_kfs: List[Dict[str, Any]] = []
            for kf in (updated.get("minimax_keyframes") or ()):
                if not isinstance(kf, dict):
                    continue
                if strip_sink_anchors and kf.get(SINK_ANCHOR_TAG):
                    continue
                kf_copy = dict(kf)
                kf_lat = kf_copy.get("latent")
                if (
                    kf_lat is not None
                    and torch.is_tensor(kf_lat)
                    and kf_lat.ndim == 5
                    and tuple(kf_lat.shape[-2:]) != (th, tw)
                ):
                    try:
                        kf_copy["latent"] = upscale_video_latent(kf_lat, th, tw, upscale_model=upscale_model)
                    except Exception as exc:
                        logger.debug("[Second Pass] Keyframe upscale model fallback to bilinear (%s)", exc)
                        kf_copy["latent"] = resize_video_latent(kf_lat, th, tw)
                new_kfs.append(kf_copy)
            updated["minimax_keyframes"] = new_kfs

        out.append([embedding, updated])
    return out
