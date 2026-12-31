"""Zero-NFE Parent-Tail x0 Overshoot Recorder & Copy-Only Prefix Filter.

Strictly causal (A completes before B starts, zero future frames, zero extra NFE,
never mutates parent files or seam-adjacent ``keep_recent`` steps):

1. During the parent's Euler solve, ``attach_tail_forecast_recorder_wrapper``
   passively records the last two pre-final ``x0_hat = x_sigma - sigma * v_sigma``
   tail slices inside ``TailForecastBuffer`` (FP32 CPU, ~6.75 MiB for 768x1024x12).
2. When building the child's continuation prefix copy, ``filter_prefix_tail_overshoot``
   compares the 3x3 high-frequency residuals ``h0, h1`` (pre-final) and ``h2`` (final)
   at identical spatial/phase positions and attenuates *only* unexpected late-step
   growth aligned with ``h1`` on flat regions, gated by cosine confidence and RMS
   threshold. The last ``keep_recent`` steps (default 2) remain bit-exact.
"""
from __future__ import annotations

import contextvars
import logging
import threading
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from ..engine.continuation_state import TAIL_OVERSHOOT_KEY
    from .anchor_sink import _split_latent_smooth_fine, _split_smooth_fine_and_flat_mask
    from .subspace_ops import apply_outer_sample_stream, extract_video_tensor
except (ImportError, ValueError):
    from engine.continuation_state import TAIL_OVERSHOOT_KEY
    from pipeline.anchor_sink import _split_latent_smooth_fine, _split_smooth_fine_and_flat_mask
    from pipeline.subspace_ops import apply_outer_sample_stream, extract_video_tensor

logger = logging.getLogger("minimax_prefix_stream")

TAIL_OVERSHOOT_WRAPPER_KEY = "minimax_h3_tail_overshoot_recorder"
TAIL_OVERSHOOT_RESTORE_KEY = "minimax_h3_tail_overshoot_restore"
DEFAULT_OVERSHOOT_TAIL_STEPS = 12
DEFAULT_OVERSHOOT_KEEP_RECENT = 2
DEFAULT_OVERSHOOT_THRESHOLD = 0.003
DEFAULT_OVERSHOOT_MARGIN = 0.035
DEFAULT_OVERSHOOT_MAX_EXCESS = 0.30
DEFAULT_OVERSHOOT_CONF_LO = 0.75
DEFAULT_OVERSHOOT_CONF_HI = 0.95
DEFAULT_OVERSHOOT_FLAT_LO = 0.35
DEFAULT_OVERSHOOT_FLAT_HI = 0.70

_REGISTRY_LOCK = threading.Lock()
_MAX_REGISTRY_ENTRIES = 8
_RECENT_TAIL_FORECASTS: "deque[Tuple[Dict[str, Any], Dict[str, Any]]]" = deque(maxlen=_MAX_REGISTRY_ENTRIES)


def _video_signature(video: torch.Tensor, tail_steps: int) -> Optional[Dict[str, Any]]:
    """Dtype-robust full-video signature across all temporal steps 0..T-1 and strided probes."""
    if not torch.is_tensor(video) or video.ndim != 5 or int(video.shape[2]) < int(tail_steps):
        return None
    vf = video.detach().float()
    if not bool(torch.isfinite(vf).all()):
        return None
    _, c, t, h, w = vf.shape

    def _ramp(n: int, shape: Tuple[int, ...]) -> torch.Tensor:
        if n < 2:
            return torch.zeros(shape, device=vf.device, dtype=torch.float32)
        return torch.linspace(-1.0, 1.0, n, device=vf.device, dtype=torch.float32).view(shape)

    w_c = _ramp(c, (1, c, 1, 1, 1))
    w_t = _ramp(t, (1, 1, t, 1, 1))
    w_h = _ramp(h, (1, 1, 1, h, 1))
    w_w = _ramp(w, (1, 1, 1, 1, w))
    dims = (0, 1, 3, 4)
    step_stats = torch.stack(
        [
            vf.mean(dim=dims),
            vf.square().mean(dim=dims).sqrt(),
            vf.abs().mean(dim=dims),
            (vf * w_w).mean(dim=dims),
            (vf * w_h).mean(dim=dims),
            (vf * w_c).mean(dim=dims),
            (vf * w_h * w_w).mean(dim=dims),
            (vf * w_t).mean(dim=dims),
        ],
        dim=1,
    ).cpu().contiguous()

    flat = vf.reshape(-1)
    k = min(1024, int(flat.numel()))
    idx = torch.linspace(0, int(flat.numel()) - 1, k, device=vf.device).long()
    probes = flat.index_select(0, idx).cpu().contiguous()
    return {
        "shape": tuple(int(d) for d in video.shape),
        "tail_steps": int(tail_steps),
        "step_stats": step_stats,
        "probes": probes,
    }


def _signatures_match(sig_a: Dict[str, Any], sig_b: Dict[str, Any]) -> bool:
    return (
        sig_a["shape"] == sig_b["shape"]
        and sig_a["tail_steps"] == sig_b["tail_steps"]
        and bool(torch.allclose(sig_a["step_stats"], sig_b["step_stats"], rtol=2e-2, atol=5e-3))
        and bool(torch.allclose(sig_a["probes"], sig_b["probes"], rtol=2e-2, atol=5e-3))
    )


def register_tail_forecast(final_video: torch.Tensor, payload: Dict[str, Any]) -> bool:
    """Register a completed Euler solve's tail payload keyed by its full-video signature."""
    if not isinstance(payload, dict) or not torch.is_tensor(final_video):
        return False
    ts = int(payload.get("tail_steps") or 0)
    if ts <= 0:
        return False
    sig = _video_signature(final_video, ts)
    if sig is None:
        return False
    payload_copy = dict(payload)
    if payload_copy.get("source_total_steps") is None:
        payload_copy["source_total_steps"] = int(final_video.shape[2])
    with _REGISTRY_LOCK:
        _RECENT_TAIL_FORECASTS.append((sig, payload_copy))
    return True


def attach_latest_tail_overshoot_if_matching(
    state_dict: Optional[Dict[str, Any]],
    video_tensor: Optional[torch.Tensor],
    key: str = "minimax_tail_overshoot",
) -> Dict[str, Any]:
    """Return a copy of ``state_dict`` with matching recorded tail ``x0_hat`` payload attached."""
    out = dict(state_dict) if isinstance(state_dict, dict) else {}
    if key in out and isinstance(out[key], dict):
        return out
    if not torch.is_tensor(video_tensor) or video_tensor.ndim != 5:
        return out
    v_shape = tuple(int(d) for d in video_tensor.shape)
    matched_idx = None
    matched_payload = None
    cand_cache: Dict[int, Optional[Dict[str, Any]]] = {}
    with _REGISTRY_LOCK:
        for idx in range(len(_RECENT_TAIL_FORECASTS) - 1, -1, -1):
            reg_sig, payload = _RECENT_TAIL_FORECASTS[idx]
            ts = int(payload.get("tail_steps") or 0)
            if ts <= 0 or v_shape != reg_sig["shape"]:
                continue
            if ts not in cand_cache:
                cand_cache[ts] = _video_signature(video_tensor, ts)
            cand_sig = cand_cache[ts]
            if cand_sig is not None and _signatures_match(cand_sig, reg_sig):
                matched_idx = idx
                matched_payload = payload
                break
        if matched_idx is not None:
            del _RECENT_TAIL_FORECASTS[matched_idx]
    if matched_payload is not None:
        out[key] = matched_payload
        logger.info(
            "[TailOvershoot] Matched recorded forecasts (tail_steps=%d source_total_steps=%s sigma0=%.3f sigma1=%.3f)",
            int(matched_payload.get("tail_steps", 0)),
            matched_payload.get("source_total_steps"),
            float(matched_payload.get("sigma0", 0.0)),
            float(matched_payload.get("sigma1", 0.0)),
        )
    return out


def clear_tail_forecast_registry() -> None:
    """Clear cached in-memory tail forecasts (useful for tests and reset)."""
    with _REGISTRY_LOCK:
        _RECENT_TAIL_FORECASTS.clear()


def resolve_child_tail_overshoot_payload(
    payload: Any,
    prefix_steps: int,
    target_hw: Optional[Tuple[int, int]] = None,
    source_total_steps: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Slice a parent's stored tail ``x0_hat`` payload to match a child's ``prefix_steps``."""
    if not isinstance(payload, dict):
        return None
    x0_prev = payload.get("x0_prev")
    x0_last = payload.get("x0_last")
    if not (torch.is_tensor(x0_prev) and torch.is_tensor(x0_last)):
        return None
    if x0_prev.ndim != 5 or x0_prev.shape != x0_last.shape:
        return None
    p_steps = int(prefix_steps or 0)
    if p_steps <= 0 or int(x0_prev.shape[2]) < p_steps:
        return None
    if target_hw is not None and tuple(x0_prev.shape[3:]) != (int(target_hw[0]), int(target_hw[1])):
        return None
    rec_total = payload.get("source_total_steps")
    if source_total_steps is not None and rec_total is not None and int(rec_total) != int(source_total_steps):
        return None
    return {
        "sigma0": float(payload.get("sigma0", 0.0)),
        "sigma1": float(payload.get("sigma1", 0.0)),
        "tail_steps": p_steps,
        "source_total_steps": int(rec_total) if rec_total is not None else None,
        "x0_prev": x0_prev[:, :, -p_steps:],
        "x0_last": x0_last[:, :, -p_steps:],
        "parent_clip_id": payload.get("parent_clip_id"),
    }


class TailForecastBuffer:
    """Stores the last two strictly decreasing Euler tail ``x0_hat`` slices on CPU FP32."""

    def __init__(self, tail_steps: int = 12, parent_clip_id: Optional[str] = None) -> None:
        self.tail_steps = max(1, int(tail_steps))
        self.parent_clip_id = parent_clip_id
        self.source_total_steps: Optional[int] = None
        self.frames: List[Tuple[float, torch.Tensor]] = []
        self.valid: bool = True

    def reset(self, parent_clip_id: Optional[str] = None) -> None:
        self.frames = []
        self.source_total_steps = None
        self.valid = True
        if parent_clip_id is not None:
            self.parent_clip_id = parent_clip_id

    def record(self, x_video: torch.Tensor, velocity: torch.Tensor, sigma: float) -> bool:
        """Record one Euler pre-final tail estimate ``x0_hat = x - sigma * v``."""
        if not self.valid:
            return False
        s = float(sigma)
        if not (0.0 < s <= 1.0):
            return False
        if (
            not torch.is_tensor(x_video)
            or not torch.is_tensor(velocity)
            or x_video.ndim != 5
            or x_video.shape != velocity.shape
            or int(x_video.shape[2]) < self.tail_steps
        ):
            self.valid = False
            self.frames = []
            self.source_total_steps = None
            return False
        if self.frames and s >= self.frames[-1][0]:
            # Non-monotonic sigma (multi-stage solver or restart) -> invalidate safely
            self.valid = False
            self.frames = []
            self.source_total_steps = None
            return False
        tail = (
            x_video[:, :, -self.tail_steps :].detach().float()
            - s * velocity[:, :, -self.tail_steps :].detach().float()
        )
        if not bool(torch.isfinite(tail).all()):
            self.valid = False
            self.frames = []
            self.source_total_steps = None
            return False
        self.source_total_steps = int(x_video.shape[2])
        self.frames = (self.frames + [(s, tail.cpu().contiguous())])[-2:]
        return True

    def is_ready(self) -> bool:
        return self.valid and len(self.frames) == 2

    def to_payload(self) -> Optional[Dict[str, Any]]:
        if not self.is_ready():
            return None
        return {
            "parent_clip_id": self.parent_clip_id,
            "tail_steps": self.tail_steps,
            "source_total_steps": self.source_total_steps,
            "sigma0": float(self.frames[0][0]),
            "sigma1": float(self.frames[1][0]),
            "x0_prev": self.frames[0][1],
            "x0_last": self.frames[1][1],
        }


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x.float().square().mean().sqrt()


def filter_prefix_tail_overshoot(
    prefix_video: torch.Tensor,
    x0_prev: torch.Tensor,
    x0_last: torch.Tensor,
    strength: float = 1.0,
    keep_recent: int = DEFAULT_OVERSHOOT_KEEP_RECENT,
    threshold: float = DEFAULT_OVERSHOOT_THRESHOLD,
    margin: float = DEFAULT_OVERSHOOT_MARGIN,
    max_excess: float = DEFAULT_OVERSHOOT_MAX_EXCESS,
    conf_lo: float = DEFAULT_OVERSHOOT_CONF_LO,
    conf_hi: float = DEFAULT_OVERSHOOT_CONF_HI,
    flat_lo: float = DEFAULT_OVERSHOOT_FLAT_LO,
    flat_hi: float = DEFAULT_OVERSHOOT_FLAT_HI,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Copy-only filter suppressing late-step HF overshoot on inherited prefix steps.

    Returns ``(filtered_prefix, stats)`` without mutating ``prefix_video``.
    The final ``keep_recent`` steps remain bit-exact.
    """
    skip: Dict[str, Any] = {"overshoot_applied": False, "rel_delta": 0.0, "max_delta": 0.0}
    if not (torch.is_tensor(prefix_video) and torch.is_tensor(x0_prev) and torch.is_tensor(x0_last)):
        return prefix_video, {**skip, "reason": "invalid_tensor"}
    eff_s = float(strength)
    if eff_s <= 0.0:
        return prefix_video, {**skip, "reason": "disabled"}
    eff_s = min(1.0, eff_s)
    if prefix_video.ndim != 5 or x0_prev.shape != x0_last.shape:
        return prefix_video, {**skip, "reason": "shape_mismatch"}
    tail_steps = int(x0_prev.shape[2])
    if int(prefix_video.shape[2]) < tail_steps or tuple(prefix_video.shape[:2]) != tuple(x0_prev.shape[:2]) or tuple(prefix_video.shape[3:]) != tuple(x0_prev.shape[3:]):
        return prefix_video, {**skip, "reason": "geometry_mismatch"}
    k_keep = max(0, int(keep_recent))
    active_n = tail_steps - k_keep
    if active_n <= 0:
        return prefix_video, {**skip, "reason": "all_protected"}

    dev = prefix_video.device
    orig_dtype = prefix_video.dtype
    tail_final = prefix_video[:, :, -tail_steps:].to(dtype=torch.float32)
    z0 = x0_prev.to(device=dev, dtype=torch.float32)
    z1 = x0_last.to(device=dev, dtype=torch.float32)
    if not (bool(torch.isfinite(tail_final).all()) and bool(torch.isfinite(z0).all()) and bool(torch.isfinite(z1).all())):
        return prefix_video, {**skip, "reason": "nonfinite"}

    h0 = _split_latent_smooth_fine(z0)[1]
    h1 = _split_latent_smooth_fine(z1)[1]
    _, h2, flat = _split_smooth_fine_and_flat_mask(tail_final)

    def _local_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return F.avg_pool3d(
            (a * b).mean(dim=1, keepdim=True),
            kernel_size=(1, 3, 3),
            stride=1,
            padding=(0, 1, 1),
            count_include_pad=False,
        )

    power = _local_dot(h1, h1).clamp_min(1e-6)
    prev_step = _local_dot(h1 - h0, h1).abs() / power
    growth = _local_dot(h2 - h1, h1) / power
    excess = (growth - prev_step - float(margin)).clamp(0.0, float(max_excess))
    conf_den = (power * _local_dot(h2, h2)).clamp_min(1e-12).sqrt()
    confidence = _local_dot(h1, h2) / conf_den
    conf_span = max(1e-6, float(conf_hi) - float(conf_lo))
    flat_span = max(1e-6, float(flat_hi) - float(flat_lo))
    gain = (
        excess
        * ((confidence - float(conf_lo)) / conf_span).clamp(0.0, 1.0)
        * ((flat - float(flat_lo)) / flat_span).clamp(0.0, 1.0)
    )
    delta = (gain * h1)[:, :, :active_n]
    ref_rms = float(_rms(tail_final[:, :, :active_n]).item())
    d_rms = float(_rms(delta).item())
    rel_d = d_rms / max(ref_rms, 1e-12)
    max_d = float((eff_s * delta).abs().max().item())

    if float(threshold) > 0.0 and rel_d < float(threshold):
        return prefix_video, {
            "overshoot_applied": False,
            "reason": "below_threshold",
            "rel_delta": round(rel_d, 6),
            "max_delta": round(max_d, 6),
        }

    out = prefix_video.clone()
    start_idx = int(prefix_video.shape[2]) - tail_steps
    out[:, :, start_idx : start_idx + active_n] = (tail_final[:, :, :active_n] - eff_s * delta).to(dtype=orig_dtype)
    return out, {
        "overshoot_applied": True,
        "rel_delta": round(rel_d, 6),
        "max_delta": round(max_d, 6),
        "active_steps": active_n,
        "keep_recent": k_keep,
    }


def _move_wrapper_key_outermost(model_patcher: Any, outer_key: Any, key: str, after_key: Optional[str] = None) -> None:
    """Place ``key`` at the outermost position (index 0, or right after ``after_key``) of ``outer_key``."""
    wrappers = getattr(model_patcher, "wrappers", None)
    if not isinstance(wrappers, dict):
        return
    bucket = wrappers.get(outer_key)
    if not isinstance(bucket, dict) or key not in bucket:
        return
    reordered: Dict[str, Any] = {}
    if after_key and after_key in bucket and after_key != key:
        reordered[after_key] = bucket[after_key]
    reordered[key] = bucket[key]
    for k, v in bucket.items():
        if k not in reordered:
            reordered[k] = v
    wrappers[outer_key] = reordered


def attach_tail_forecast_recorder_wrapper(
    model_patcher: Any,
    buffer: TailForecastBuffer,
    enabled: bool = True,
) -> Any:
    """Passively record pre-final Euler tail ``x0_hat`` estimates with zero extra NFE."""
    if model_patcher is None or not hasattr(model_patcher, "clone"):
        return model_patcher
    cloned = model_patcher.clone()
    try:
        from comfy.patcher_extension import WrappersMP
        diff_key = WrappersMP.DIFFUSION_MODEL
        outer_key = WrappersMP.OUTER_SAMPLE
    except Exception:
        diff_key = "diffusion_model"
        outer_key = "outer_sample"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(diff_key, TAIL_OVERSHOOT_WRAPPER_KEY)
        cloned.remove_wrappers_with_key(outer_key, TAIL_OVERSHOOT_WRAPPER_KEY)
    if not enabled or buffer is None:
        return cloned

    run_state: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
        "tail_overshoot_run_state", default=None
    )

    def _diffusion(executor, x, timestep, context=None, *args, **kwargs):
        out = executor(x, timestep, context, *args, **kwargs)
        st = run_state.get()
        if st is None or not st.get("active"):
            return out
        try:
            if not (isinstance(x, (list, tuple)) and isinstance(out, (list, tuple)) and len(x) >= 1 and len(out) >= 1):
                return out
            sig_t = float(timestep.flatten()[0].item()) / 1000.0 if torch.is_tensor(timestep) else float(timestep) / 1000.0
            grid = st["grid"]
            idx = min(range(len(grid) - 1), key=lambda k: abs(grid[k] - sig_t))
            # Skip final step (its output IS the saved latent); record only pre-final steps
            if idx < len(grid) - 2 and abs(grid[idx] - sig_t) <= 1e-2:
                buffer.record(x[0], out[0], sig_t)
        except Exception as exc:
            logger.debug("[TailOvershoot] record skipped: %s", exc)
        return out

    def _outer(executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
        buffer.reset()
        solver = getattr(getattr(sampler, "sampler_function", None), "__name__", "unknown")
        grid = sigmas.detach().double().cpu().tolist() if (torch.is_tensor(sigmas) and sigmas.ndim == 1) else []
        state = {"grid": grid, "active": (solver == "sample_euler" and len(grid) >= 4)}
        tok = run_state.set(state)
        try:
            result = executor(noise, latent_image, sampler, sigmas, *args, **kwargs)
            if state["active"] and buffer.is_ready():
                payload = buffer.to_payload()
                final_v = extract_video_tensor(result)
                # ComfyUI OUTER_SAMPLE returns a flat packed tensor accompanied by kwargs["latent_shapes"]
                if (final_v is None or final_v.ndim != 5) and kwargs.get("latent_shapes"):
                    captured: Dict[str, Any] = {}

                    def _capture(vid: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
                        captured["v"] = vid.detach()
                        return vid, {"captured": True}

                    try:
                        apply_outer_sample_stream(result, kwargs, stream_idx=0, fn=_capture)
                        final_v = captured.get("v")
                    except Exception as exc:
                        logger.debug("[TailOvershoot] packed unpack skipped: %s", exc)
                if final_v is not None and payload is not None:
                    ok = register_tail_forecast(final_v, payload)
                    logger.info(
                        "[TailOvershoot] Recorded forecasts registered=%s (tail_steps=%d sigma0=%.3f sigma1=%.3f shape=%s)",
                        ok,
                        int(payload.get("tail_steps", 0)),
                        float(payload.get("sigma0", 0.0)),
                        float(payload.get("sigma1", 0.0)),
                        tuple(final_v.shape),
                    )
                    if isinstance(result, dict):
                        out_dict = dict(result)
                        payload_out = dict(payload)
                        if payload_out.get("source_total_steps") is None:
                            payload_out["source_total_steps"] = int(final_v.shape[2])
                        out_dict[TAIL_OVERSHOOT_KEY] = payload_out
                        return out_dict
            return result
        finally:
            run_state.reset(tok)

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(diff_key, TAIL_OVERSHOOT_WRAPPER_KEY, _diffusion)
        cloned.add_wrapper_with_key(outer_key, TAIL_OVERSHOOT_WRAPPER_KEY, _outer)
        # Ensure _outer exits LAST (sees post-ClosedLoop21D / post-OneTake / post-restore final video)
        _move_wrapper_key_outermost(cloned, outer_key, TAIL_OVERSHOOT_WRAPPER_KEY)
    return cloned


def attach_prefix_restore_outer_wrapper(
    model_patcher: Any,
    clean_prefix: Optional[torch.Tensor],
    prefix_steps: int,
    enabled: bool = True,
    clean_audio_prefix: Optional[torch.Tensor] = None,
    prefix_audio_ticks: int = 0,
) -> Any:
    """Restore the unedited parent video (and optional locked audio) prefix after sampling."""
    if model_patcher is None or not hasattr(model_patcher, "clone"):
        return model_patcher
    cloned = model_patcher.clone()
    try:
        from comfy.patcher_extension import WrappersMP
        outer_key = WrappersMP.OUTER_SAMPLE
    except Exception:
        outer_key = "outer_sample"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(outer_key, TAIL_OVERSHOOT_RESTORE_KEY)
    p_steps = max(0, int(prefix_steps or 0))
    p_aud = max(0, int(prefix_audio_ticks or 0))
    has_v = torch.is_tensor(clean_prefix) and p_steps > 0 and clean_prefix.ndim == 5 and int(clean_prefix.shape[2]) >= p_steps
    has_a = (
        torch.is_tensor(clean_audio_prefix)
        and p_aud > 0
        and clean_audio_prefix.ndim == 4
        and int(clean_audio_prefix.shape[-1]) >= p_aud
    )
    if not enabled or (not has_v and not has_a):
        return cloned

    saved_prefix = clean_prefix[:, :, :p_steps].detach().cpu().contiguous().clone() if has_v else None
    saved_audio_prefix = clean_audio_prefix[..., :p_aud].detach().cpu().contiguous().clone() if has_a else None

    def _restore(executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
        result = executor(noise, latent_image, sampler, sigmas, *args, **kwargs)
        try:
            def _do_restore_v(final_v: torch.Tensor) -> Tuple[torch.Tensor, bool]:
                if (
                    saved_prefix is not None
                    and final_v is not None
                    and final_v.ndim == 5
                    and int(final_v.shape[2]) >= p_steps
                    and tuple(final_v.shape[:2]) == tuple(saved_prefix.shape[:2])
                    and tuple(final_v.shape[3:]) == tuple(saved_prefix.shape[3:])
                ):
                    restored = final_v.clone()
                    restored[:, :, :p_steps] = saved_prefix.to(device=final_v.device, dtype=final_v.dtype)
                    return restored, True
                return final_v, False

            def _do_restore_a(final_a: torch.Tensor) -> Tuple[torch.Tensor, bool]:
                if (
                    saved_audio_prefix is not None
                    and final_a is not None
                    and final_a.ndim == 4
                    and int(final_a.shape[-1]) >= p_aud
                    and tuple(final_a.shape[:-1]) == tuple(saved_audio_prefix.shape[:-1])
                ):
                    restored = final_a.clone()
                    restored[..., :p_aud] = saved_audio_prefix.to(device=final_a.device, dtype=final_a.dtype)
                    return restored, True
                return final_a, False

            # Handle ComfyUI OUTER_SAMPLE flat packed tensors via latent_shapes
            shapes = kwargs.get("latent_shapes")
            if shapes and torch.is_tensor(result) and result.ndim != 5:
                result_out = result
                did_v = False
                did_a = False
                if saved_prefix is not None:
                    result_out, did_v = apply_outer_sample_stream(result_out, kwargs, stream_idx=0, fn=_do_restore_v)
                if saved_audio_prefix is not None and len(shapes) > 1:
                    result_out, did_a = apply_outer_sample_stream(result_out, kwargs, stream_idx=1, fn=_do_restore_a)
                if did_v or did_a:
                    logger.info(
                        "[PrefixRestore] Restored exact unedited parent prefix (v_steps=%d a_ticks=%d, packed stream)",
                        p_steps if did_v else 0,
                        p_aud if did_a else 0,
                    )
                    return result_out
                return result

            def _restore_streams(streams_in: List[Any]) -> Tuple[List[Any], bool]:
                parts = list(streams_in)
                did_any = False
                if saved_prefix is not None and len(parts) >= 1 and torch.is_tensor(parts[0]):
                    parts[0], ok_v = _do_restore_v(parts[0])
                    did_any = did_any or ok_v
                if saved_audio_prefix is not None and len(parts) >= 2 and torch.is_tensor(parts[1]):
                    parts[1], ok_a = _do_restore_a(parts[1])
                    did_any = did_any or ok_a
                return parts, did_any

            if isinstance(result, dict):
                s_obj = result.get("samples")
                if getattr(s_obj, "is_nested", False) and hasattr(s_obj, "unbind"):
                    parts, did_any = _restore_streams(list(s_obj.unbind()))
                    if did_any:
                        import comfy.nested_tensor
                        out_dict = dict(result)
                        out_dict["samples"] = comfy.nested_tensor.NestedTensor(parts)
                        return out_dict
                elif isinstance(s_obj, (list, tuple)):
                    parts, did_any = _restore_streams(list(s_obj))
                    if did_any:
                        out_dict = dict(result)
                        out_dict["samples"] = tuple(parts) if isinstance(s_obj, tuple) else parts
                        return out_dict
                elif torch.is_tensor(s_obj) and saved_prefix is not None:
                    restored, did_v = _do_restore_v(s_obj)
                    if did_v:
                        out_dict = dict(result)
                        out_dict["samples"] = restored
                        return out_dict
            elif getattr(result, "is_nested", False) and hasattr(result, "unbind"):
                parts, did_any = _restore_streams(list(result.unbind()))
                if did_any:
                    import comfy.nested_tensor
                    return comfy.nested_tensor.NestedTensor(parts)
            elif isinstance(result, (list, tuple)):
                parts, did_any = _restore_streams(list(result))
                if did_any:
                    return tuple(parts) if isinstance(result, tuple) else parts
            elif torch.is_tensor(result) and saved_prefix is not None:
                restored, did_v = _do_restore_v(result)
                if did_v:
                    return restored
        except Exception as exc:
            logger.warning("[TailOvershoot] prefix restore fallback: %s", exc)
        return result

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(outer_key, TAIL_OVERSHOOT_RESTORE_KEY, _restore)
        # Restore bit-exact prefix after post-sample wrappers, but inside the forecast recorder
        _move_wrapper_key_outermost(cloned, outer_key, TAIL_OVERSHOOT_RESTORE_KEY, after_key=TAIL_OVERSHOOT_WRAPPER_KEY)
    return cloned
