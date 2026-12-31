"""Generation-time bidirectional loop convergence guidance for MiniMax H3.

Addresses the root cause of H3 seamless-loop discontinuities:
- Structural/motion blocks (default 8..30) are dominated by left-to-right causal
  inertia at high noise (sigma > 0.25), ignoring the distant frozen right-side head
  context until the final few frames.
- This module attaches:
  1. A lightweight DIFFUSION_MODEL wrapper recording the current `sigma_v`.
  2. A backend-agnostic single-pass K-steering `optimized_attention_override` on
     `blocks[lo..hi]` plus the 13 lighting blocks (`LIGHTING_BLOCK_INDICES`) that
     scales contiguous right/left anchor slices of K before delegating straight to
     ComfyUI's native attention backend (Comfy Kitchen including `.container_function`,
     SageAttention / SageAttention3, Sol-Attn, H3-FastStream, FlashAttention, xFormers,
     or PyTorch SDPA).
  3. Cosine sigma decay so high/mid noise steers global pose & trajectory cleanly,
     while low noise (sigma <= sigma_lo) passes through unmodified to preserve sharp detail.
"""
from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import torch

try:
    from .anchor_sink import LIGHTING_BLOCK_INDICES
    from .attn_compat import (
        apply_span_gains,
        extract_block_preferred_attentions,
        make_kv_steering_override,
        resolve_block_index_and_check_seq,
    )
except (ImportError, ValueError):
    from pipeline.anchor_sink import LIGHTING_BLOCK_INDICES
    from pipeline.attn_compat import (
        apply_span_gains,
        extract_block_preferred_attentions,
        make_kv_steering_override,
        resolve_block_index_and_check_seq,
    )

_LIGHTING_BLOCK_SET = frozenset(LIGHTING_BLOCK_INDICES)

logger = logging.getLogger("prefixstream.loop_guidance")

LOOP_SIGMA_WRAPPER_KEY = "minimax_h3_loop_sigma"
LOOP_CONVERGENCE_ACTIVE_KEY = "minimax_h3_loop_convergence_active"
LOOP_SIGMA_VALUE_KEY = "minimax_h3_loop_sigma_v"
LOOP_ATTN_ATTR = "_minimax_h3_loop_attn"
LOOP_PREV_ATTR = "_minimax_prev_loop_forward"
LOOP_OVERRIDE_ATTR = "_minimax_h3_loop_override"
LOOP_PREV_OVERRIDE_ATTR = "_minimax_prev_loop_override"
DEFAULT_LOOP_BLOCK_RANGE: Tuple[int, int] = (8, 30)
DEFAULT_LOOP_STRENGTH: float = 1.50
DEFAULT_LOOP_SIGMA_LO: float = 0.25
DEFAULT_LOOP_SIGMA_HI: float = 0.95
DEFAULT_LOOP_PHOTO_RAMP_STRENGTH: float = 0.35
DEFAULT_LOOP_GUIDE_STEPS: int = 7
DEFAULT_LOOP_AUDIO_GUIDE: bool = True
DEFAULT_LOOP_LEFT_ANCHOR: bool = True


def resolve_seamless_loop_params() -> Dict[str, Any]:
    """Single source of truth for Seamless Loop settings, with optional env-var sweep overrides."""
    def _env_int(name: str, default: int, lo: int, hi: int) -> int:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            return max(lo, min(hi, int(raw)))
        except ValueError:
            return default

    def _env_float(name: str, default: float, lo: float, hi: float) -> float:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            return max(lo, min(hi, float(raw)))
        except ValueError:
            return default

    def _env_bool(name: str, default: bool) -> bool:
        raw = os.environ.get(name, "").strip().lower()
        if not raw:
            return default
        if raw in ("1", "true", "yes", "on"):
            return True
        if raw in ("0", "false", "no", "off"):
            return False
        return default

    return {
        "guide_steps": _env_int("MINIMAX_LOOP_GUIDE_STEPS", DEFAULT_LOOP_GUIDE_STEPS, 1, 12),
        "audio_guide": _env_bool("MINIMAX_LOOP_AUDIO_GUIDE", DEFAULT_LOOP_AUDIO_GUIDE),
        "left_anchor": _env_bool("MINIMAX_LOOP_LEFT_ANCHOR", DEFAULT_LOOP_LEFT_ANCHOR),
        "convergence_strength": _env_float("MINIMAX_LOOP_CONVERGENCE_STRENGTH", DEFAULT_LOOP_STRENGTH, 1.0, 3.0),
        "photo_strength": _env_float("MINIMAX_LOOP_PHOTO_STRENGTH", DEFAULT_LOOP_PHOTO_RAMP_STRENGTH, 0.0, 1.0),
    }


def loop_sigma_weight(
    sigma_v: float,
    sigma_lo: float = DEFAULT_LOOP_SIGMA_LO,
    sigma_hi: float = DEFAULT_LOOP_SIGMA_HI,
) -> float:
    """Cosine ramp: 0.0 at sigma <= sigma_lo, 1.0 at sigma >= sigma_hi."""
    lo = float(sigma_lo)
    hi = max(lo + 1e-4, float(sigma_hi))
    s = float(sigma_v)
    if s <= lo:
        return 0.0
    if s >= hi:
        return 1.0
    u = (s - lo) / (hi - lo)
    return 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, u))))


def _make_loop_sigma_tracker_wrapper(
    call_state: Optional[Dict[str, Any]] = None,
    *,
    active_blocks: Optional[set] = None,
    struct_blocks: Optional[set] = None,
    light_blocks: Optional[set] = None,
    sigma_lo: float = DEFAULT_LOOP_SIGMA_LO,
    sigma_hi: float = DEFAULT_LOOP_SIGMA_HI,
):
    def _wrapper(executor, x, timestep, context, transformer_options=None, **kwargs):
        if call_state is not None:
            call_state["block_idx"] = 0
        topts = transformer_options if isinstance(transformer_options, dict) else {}
        try:
            sigma_v = float(timestep.flatten()[0].item()) / 1000.0
        except Exception:
            sigma_v = 0.0
        if active_blocks is not None:
            sig_w = loop_sigma_weight(sigma_v, sigma_lo=sigma_lo, sigma_hi=sigma_hi)
            active_blocks.clear()
            if sig_w > 1e-4 and struct_blocks:
                active_blocks.update(struct_blocks)
            if light_blocks:
                active_blocks.update(light_blocks)
        new_topts = dict(topts)
        new_topts[LOOP_SIGMA_VALUE_KEY] = sigma_v
        return executor(x, timestep, context, new_topts, **kwargs)

    return _wrapper


def _compute_loop_ranges(layout: Any, lead_steps: int, keep_steps: int):
    """Return contiguous token slice ranges `(frame_tokens, q_start, q_end, ki_ranges, ci_ranges)`."""
    latent_t = int(layout.signature[1])
    if lead_steps < 1 or keep_steps <= lead_steps or keep_steps >= latent_t:
        return None
    video_seg = next((s for s in layout.segments if s[2] == "video"), None)
    if video_seg is None:
        return None
    va, vb, _ = video_seg
    frame_tokens = (vb - va) // latent_t
    if frame_tokens <= 0 or va + latent_t * frame_tokens > vb:
        return None
    body_steps = keep_steps - lead_steps
    seam_guard = min(2, max(1, body_steps // 6)) if body_steps > 2 else 0
    q_start = va + (lead_steps + seam_guard) * frame_tokens
    q_end = va + keep_steps * frame_tokens
    if q_end <= q_start:
        return None
    ki_ranges = [(va + keep_steps * frame_tokens, va + latent_t * frame_tokens)]
    ci_ranges = [(va, va + lead_steps * frame_tokens)]
    pos_ids = getattr(layout, "position_ids", None)
    has_pos = pos_ids is not None and torch.is_tensor(pos_ids) and int(pos_ids.shape[0]) >= vb
    t_mid = None
    if has_pos:
        t_lead = float(pos_ids[va + lead_steps * frame_tokens, 0].item())
        t_keep = float(pos_ids[va + keep_steps * frame_tokens, 0].item())
        t_mid = 0.5 * (t_lead + t_keep)
    for a, b, kind in getattr(layout, "segments", None) or ():
        if kind == "cond" and int(b) > int(a):
            rng = (int(a), int(b))
            if t_mid is not None and int(a) < int(pos_ids.shape[0]) and float(pos_ids[int(a), 0].item()) < t_mid:
                ci_ranges.append(rng)
            else:
                ki_ranges.append(rng)
    return frame_tokens, q_start, q_end, ki_ranges, ci_ranges


def _compute_loop_spans(layout: Any, lead_steps: int, keep_steps: int, device: torch.device):
    ranges = _compute_loop_ranges(layout, lead_steps, keep_steps)
    if ranges is None:
        return None
    frame_tokens, q_start, q_end, ki_ranges, ci_ranges = ranges
    ki_parts = [torch.arange(a, b, device=device, dtype=torch.long) for a, b in ki_ranges]
    ci_parts = [torch.arange(a, b, device=device, dtype=torch.long) for a, b in ci_ranges]
    ki = ki_parts[0] if len(ki_parts) == 1 else torch.cat(ki_parts, dim=0)
    ci = ci_parts[0] if len(ci_parts) == 1 else torch.cat(ci_parts, dim=0)
    return frame_tokens, q_start, q_end, ki, ci


def _compute_loop_contiguous_spans(
    layout: Any,
    lead_steps: int,
    keep_steps: int,
) -> Optional[Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]]:
    """Return zero-allocation contiguous `(right_spans, left_spans)` ranges for native K-steering."""
    latent_t = int(layout.signature[1])
    if lead_steps < 1 or keep_steps <= lead_steps or keep_steps >= latent_t:
        return None
    video_seg = next((s for s in layout.segments if s[2] == "video"), None)
    if video_seg is None:
        return None
    va, vb, _ = video_seg
    frame_tokens = (vb - va) // latent_t
    if frame_tokens <= 0 or va + latent_t * frame_tokens > vb:
        return None
    right_spans: List[Tuple[int, int]] = [(va + keep_steps * frame_tokens, va + latent_t * frame_tokens)]
    left_spans: List[Tuple[int, int]] = [(va, va + lead_steps * frame_tokens)]
    pos_ids = getattr(layout, "position_ids", None)
    has_pos = pos_ids is not None and torch.is_tensor(pos_ids) and int(pos_ids.shape[0]) >= vb
    t_mid = None
    if has_pos:
        t_lead = float(pos_ids[va + lead_steps * frame_tokens, 0].item())
        t_keep = float(pos_ids[va + keep_steps * frame_tokens, 0].item())
        t_mid = 0.5 * (t_lead + t_keep)
    for a, b, kind in getattr(layout, "segments", None) or ():
        if kind == "cond" and int(b) > int(a):
            if t_mid is not None and int(a) < int(pos_ids.shape[0]) and float(pos_ids[int(a), 0].item()) < t_mid:
                left_spans.append((int(a), int(b)))
            else:
                right_spans.append((int(a), int(b)))
    return right_spans, left_spans


def _make_loop_k_steering_override(
    prev_override: Any,
    lead_steps: int,
    keep_steps: int,
    strength: float,
    lighting_balance: float,
    block_lo: int,
    block_hi: int,
    sigma_lo: float,
    sigma_hi: float,
    call_state: Dict[str, Any],
    block_prefs: Optional[Dict[int, Any]] = None,
    active_blocks: Optional[set] = None,
    lse_disabled: Optional[Dict[str, Any]] = None,
):
    """Zero-overhead backend-agnostic key-norm steering override.

    Scales only contiguous right/left anchor slices of K before delegating straight
    to ComfyUI's native attention backend (SageAttention, Comfy Kitchen
    `comfy_kitchen_int8` including `container_function`, `comfy_kitchen_sol`/`spark`
    via `preferred_attention`, Sol-Attn, FastStream, FlashAttn, or PyTorch SDPA)
    in 1 pass with zero copies on CUDA and zero graph breaks.
    """

    def _steer_kv(q, k, v, heads, kwargs):
        topts = kwargs.get("transformer_options")
        explicit_b = (
            int(topts["block_index"])
            if (isinstance(topts, dict) and topts.get("block_index") is not None)
            else None
        )
        if not isinstance(topts, dict) or not topts.get(LOOP_CONVERGENCE_ACTIVE_KEY, False):
            return None, None, explicit_b

        seq_dim = 2 if kwargs.get("skip_reshape", False) else 1
        s_len = int(k.shape[seq_dim])
        layout = topts.get("minimax_h3_layout")
        b_idx, seq_ok = resolve_block_index_and_check_seq(topts, call_state, layout, s_len)
        if not seq_ok or b_idx is None:
            return None, None, b_idx

        win = topts.get("context_window", None)
        if win is not None and getattr(win, "index_list", None) and int(win.index_list[0]) > 0:
            return None, None, b_idx

        sigma_v = float(topts.get(LOOP_SIGMA_VALUE_KEY, 1.0))
        sig_w = loop_sigma_weight(sigma_v, sigma_lo=sigma_lo, sigma_hi=sigma_hi)

        g_k = 1.0
        g_c = 1.0
        if block_lo <= b_idx < block_hi and float(strength) > 1.0 + 1e-4 and sig_w > 1e-4:
            delta = (float(strength) - 1.0) * sig_w
            g_k = 1.0 + 0.16 * delta
            g_c = 1.0 / (1.0 + 0.10 * delta)
        elif float(lighting_balance) > 1.0 + 1e-4 and b_idx in _LIGHTING_BLOCK_SET:
            l_delta = (float(lighting_balance) - 1.0) * (0.5 + 0.5 * sig_w)
            g_k = 1.0 + 0.12 * l_delta
            g_c = 1.0 / (1.0 + 0.08 * l_delta)
        else:
            return None, None, b_idx

        spans = _compute_loop_contiguous_spans(layout, lead_steps, keep_steps)
        if spans is None:
            return None, None, b_idx
        right_spans, left_spans = spans
        span_gains = [(a, b, g_k) for a, b in right_spans] + [(a, b, g_c) for a, b in left_spans]
        return apply_span_gains(k, span_gains, seq_dim), None, b_idx

    _override = make_kv_steering_override(
        prev_override,
        block_prefs,
        _steer_kv,
        faststream_active_blocks=active_blocks,
        faststream_active_key=LOOP_CONVERGENCE_ACTIVE_KEY,
        faststream_block_cache=None,
        faststream_lse_disabled=lse_disabled,
    )
    setattr(_override, LOOP_OVERRIDE_ATTR, True)
    setattr(_override, LOOP_PREV_OVERRIDE_ATTR, prev_override)
    return _override


def _resolve_diffusion_model(model_patcher: Any) -> Optional[Any]:
    if hasattr(model_patcher, "get_model_object"):
        try:
            dm = model_patcher.get_model_object("diffusion_model")
            if dm is not None and hasattr(dm, "blocks"):
                return dm
        except Exception:
            pass
    inner = getattr(model_patcher, "model", None)
    if inner is not None:
        dm = getattr(inner, "diffusion_model", None)
        if dm is not None and hasattr(dm, "blocks"):
            return dm
    if hasattr(model_patcher, "blocks"):
        return model_patcher
    return None


def clear_loop_convergence_patches(model_patcher: Any) -> Any:
    """Remove loop convergence sigma wrapper, attention override, and block patches."""
    if model_patcher is None:
        return model_patcher
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP

        dm_key = WrappersMP.DIFFUSION_MODEL
    except ImportError:
        dm_key = "diffusion_model"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(dm_key, LOOP_SIGMA_WRAPPER_KEY)

    if hasattr(cloned, "model_options") and isinstance(cloned.model_options, dict):
        try:
            cloned.model_options = dict(cloned.model_options)
        except AttributeError:
            pass
        topts = dict(cloned.model_options.get("transformer_options") or {})
        prev_ov = topts.get("optimized_attention_override")
        # Unwrap loop override even if another override sits outside it? Clean outer loop layers.
        changed_ov = False
        while prev_ov is not None and getattr(prev_ov, LOOP_OVERRIDE_ATTR, False):
            prev_ov = getattr(prev_ov, LOOP_PREV_OVERRIDE_ATTR, None)
            changed_ov = True
        if changed_ov:
            if prev_ov is None:
                topts.pop("optimized_attention_override", None)
            else:
                topts["optimized_attention_override"] = prev_ov
        topts[LOOP_CONVERGENCE_ACTIVE_KEY] = False
        topts.pop(LOOP_SIGMA_VALUE_KEY, None)
        cloned.model_options["transformer_options"] = topts

    obj_patches = getattr(cloned, "object_patches", None)
    if isinstance(obj_patches, dict):
        for key_name in list(obj_patches.keys()):
            if not (isinstance(key_name, str) and key_name.endswith(".attn.forward")):
                continue
            prev = obj_patches.get(key_name)
            changed = False
            while prev is not None and getattr(getattr(prev, "__func__", prev), LOOP_ATTN_ATTR, False):
                prev = getattr(getattr(prev, "__func__", prev), LOOP_PREV_ATTR, None)
                changed = True
            if changed:
                if prev is None:
                    obj_patches.pop(key_name, None)
                else:
                    obj_patches[key_name] = prev
    return cloned


def attach_loop_convergence_wrapper(
    model_patcher: Any,
    lead_steps: int,
    keep_steps: int,
    strength: float = DEFAULT_LOOP_STRENGTH,
    block_range: Tuple[int, int] = DEFAULT_LOOP_BLOCK_RANGE,
    sigma_lo: float = DEFAULT_LOOP_SIGMA_LO,
    sigma_hi: float = DEFAULT_LOOP_SIGMA_HI,
    lighting_balance: float = 1.0,
) -> Any:
    """Attach zero-overhead native K-steering on structural + lighting H3 blocks.

    Compatible with SageAttention, Comfy Kitchen (`comfy_kitchen_int8`, including
    `container_function` prequantization), Sol-Attn, FlashAttn, and PyTorch SDPA.
    """
    l_steps = max(0, int(lead_steps))
    k_steps = max(l_steps, int(keep_steps))
    bal = max(1.0, min(3.0, float(strength or 1.0)))
    l_bal = max(1.0, min(2.5, float(lighting_balance or 1.0)))
    if model_patcher is None or l_steps < 1 or k_steps <= l_steps or (bal <= 1.0 + 1e-4 and l_bal <= 1.0 + 1e-4):
        return model_patcher

    cloned = clear_loop_convergence_patches(model_patcher)
    dm = _resolve_diffusion_model(cloned)
    n_blocks = len(dm.blocks) if (dm is not None and hasattr(dm, "blocks")) else 50

    try:
        from comfy.patcher_extension import WrappersMP

        dm_key = WrappersMP.DIFFUSION_MODEL
    except ImportError:
        dm_key = "diffusion_model"

    lo = max(0, min(n_blocks, int(block_range[0])))
    hi = max(lo, min(n_blocks, int(block_range[1])))
    if hi <= lo and l_bal <= 1.0 + 1e-4:
        return cloned

    struct_blocks = set(range(lo, hi)) if bal > 1.0 + 1e-4 else set()
    light_blocks = {b for b in _LIGHTING_BLOCK_SET if b < n_blocks} if l_bal > 1.0 + 1e-4 else set()
    active_blocks = set(struct_blocks | light_blocks)
    lse_disabled: Dict[str, Any] = {"flag": False}

    call_state: Dict[str, Any] = {"block_idx": 0}
    sigma_wrapper = _make_loop_sigma_tracker_wrapper(
        call_state,
        active_blocks=active_blocks,
        struct_blocks=struct_blocks,
        light_blocks=light_blocks,
        sigma_lo=sigma_lo,
        sigma_hi=sigma_hi,
    )
    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(dm_key, LOOP_SIGMA_WRAPPER_KEY, sigma_wrapper)
    elif hasattr(cloned, "add_wrapper"):
        cloned.add_wrapper(dm_key, sigma_wrapper)

    if hasattr(cloned, "model_options") and isinstance(cloned.model_options, dict):
        try:
            cloned.model_options = dict(cloned.model_options)
        except AttributeError:
            pass
        topts = dict(cloned.model_options.get("transformer_options") or {})
        prev_ov = topts.get("optimized_attention_override")
        while prev_ov is not None and getattr(prev_ov, LOOP_OVERRIDE_ATTR, False):
            prev_ov = getattr(prev_ov, LOOP_PREV_OVERRIDE_ATTR, None)
        block_prefs = extract_block_preferred_attentions(cloned)
        topts["optimized_attention_override"] = _make_loop_k_steering_override(
            prev_ov,
            lead_steps=l_steps,
            keep_steps=k_steps,
            strength=bal,
            lighting_balance=l_bal,
            block_lo=lo,
            block_hi=hi,
            sigma_lo=sigma_lo,
            sigma_hi=sigma_hi,
            call_state=call_state,
            block_prefs=block_prefs,
            active_blocks=active_blocks,
            lse_disabled=lse_disabled,
        )
        topts[LOOP_CONVERGENCE_ACTIVE_KEY] = True
        cloned.model_options["transformer_options"] = topts

    n_light = len(light_blocks)
    logger.info(
        "[Loop Convergence] Native K-steering on blocks [%d:%d] + %d lighting blocks | "
        "lead=%d keep=%d bal=%.2f light=%.2f sigma=[%.2f, %.2f]",
        lo, hi, n_light, l_steps, k_steps, bal, l_bal, sigma_lo, sigma_hi,
    )
    return cloned
