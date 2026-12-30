"""Generation-time bidirectional loop convergence guidance for MiniMax H3.

Addresses the root cause of H3 seamless-loop discontinuities:
- Structural/motion blocks (default 8..30) are dominated by left-to-right causal
  inertia at high noise (sigma > 0.20), ignoring the distant frozen right-side head
  context until the final few frames.
- This module attaches:
  1. A lightweight DIFFUSION_MODEL wrapper recording the current `sigma_v`.
  2. LSE-preserving attention rebalancing on `blocks[lo..hi]` that smoothly ramps
     body queries `[lead + seam_guard : keep]` toward the frozen right-side context
     `[keep : latent_t]` relative to the frozen left-side prefix `[0 : lead]`.
  3. Cosine sigma decay so high/mid noise steers global pose & trajectory cleanly,
     while low noise (sigma <= sigma_lo) passes through unmodified to preserve sharp detail.
- Supports both standard `object_patches` (`attn.forward` via `types.MethodType`) and
  H3-FastStream block patches (via chained `optimized_attention_override`).
"""
from __future__ import annotations

import logging
import math
import os
import types
from typing import Any, Dict, List, Optional, Tuple

import torch

try:
    from .anchor_sink import (
        LIGHTING_BLOCK_INDICES,
        _KEYSTONE_BLEND_SLICE,
        _balanced_attention_group,
        _has_faststream_block_patches,
    )
    from .attn_compat import (
        attach_override_compat_attrs,
        call_attention_fallback,
        extract_block_preferred_attentions,
        resolve_container_dispatch,
    )
except (ImportError, ValueError):
    from pipeline.anchor_sink import (
        LIGHTING_BLOCK_INDICES,
        _KEYSTONE_BLEND_SLICE,
        _balanced_attention_group,
        _has_faststream_block_patches,
    )
    from pipeline.attn_compat import (
        attach_override_compat_attrs,
        call_attention_fallback,
        extract_block_preferred_attentions,
        resolve_container_dispatch,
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


def _make_loop_sigma_tracker_wrapper(call_state: Optional[Dict[str, Any]] = None):
    def _wrapper(executor, x, timestep, context, transformer_options=None, **kwargs):
        if call_state is not None:
            call_state["block_idx"] = 0
        topts = transformer_options if isinstance(transformer_options, dict) else {}
        try:
            sigma_v = float(timestep.flatten()[0].item()) / 1000.0
        except Exception:
            sigma_v = 0.0
        new_topts = dict(topts)
        new_topts[LOOP_SIGMA_VALUE_KEY] = sigma_v
        return executor(x, timestep, context, new_topts, **kwargs)

    return _wrapper


def _loop_k_gains(eff_balance: float) -> Tuple[float, float]:
    """Map balance strength (>= 1.0) to single-pass native key gains (g_right, g_left)."""
    delta = max(0.0, float(eff_balance) - 1.0)
    g_k = min(1.35, 1.0 + 0.28 * delta)
    g_c = max(0.85, 1.0 - 0.10 * delta)
    return g_k, g_c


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
            if t_mid is not None and float(pos_ids[int(a), 0].item()) < t_mid:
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
            if t_mid is not None and float(pos_ids[int(a), 0].item()) < t_mid:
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
):
    """Zero-overhead backend-agnostic key-norm steering override.

    Scales only contiguous right/left anchor slices of K before delegating straight
    to ComfyUI's native attention backend (SageAttention, Comfy Kitchen
    `comfy_kitchen_int8` including `container_function`, `comfy_kitchen_sol`/`spark`
    via `preferred_attention`, Sol-Attn, FastStream, FlashAttn, or PyTorch SDPA)
    in 1 pass with zero copies on CUDA and zero graph breaks.
    """

    def _fallback(func, q, k, v, heads, *args, b_idx: Optional[int] = None, **kwargs):
        return call_attention_fallback(
            func,
            q,
            k,
            v,
            heads,
            *args,
            prev_override=prev_override,
            block_prefs=block_prefs,
            b_idx=b_idx,
            **kwargs,
        )

    def _steer_k(k: torch.Tensor, kwargs: Dict[str, Any]) -> Tuple[torch.Tensor, Optional[int]]:
        topts = kwargs.get("transformer_options")
        explicit_b = int(topts["block_index"]) if isinstance(topts, dict) and "block_index" in topts else None
        if not isinstance(topts, dict) or not topts.get(LOOP_CONVERGENCE_ACTIVE_KEY, False):
            return k, explicit_b

        layout = topts.get("minimax_h3_layout")
        if layout is None or not hasattr(layout, "segments") or not hasattr(layout, "signature"):
            return k, explicit_b

        seq_dim = 2 if kwargs.get("skip_reshape", False) else 1
        s_len = int(k.shape[seq_dim])
        layout_len = getattr(layout, "seq_len", None)
        if layout_len is not None and s_len != int(layout_len):
            return k, explicit_b

        if explicit_b is not None:
            b_idx = explicit_b
        else:
            b_idx = int(call_state.get("block_idx", 0))
            call_state["block_idx"] = b_idx + 1

        win = topts.get("context_window", None)
        if win is not None and getattr(win, "index_list", None) and int(win.index_list[0]) > 0:
            return k, b_idx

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
            return k, b_idx

        spans = _compute_loop_contiguous_spans(layout, lead_steps, keep_steps)
        if spans is None:
            return k, b_idx
        right_spans, left_spans = spans

        if k.is_cuda and not k.requires_grad:
            if seq_dim == 2:
                for a, b in right_spans:
                    k[:, :, a:b].mul_(g_k)
                for a, b in left_spans:
                    k[:, :, a:b].mul_(g_c)
            else:
                for a, b in right_spans:
                    k[:, a:b].mul_(g_k)
                for a, b in left_spans:
                    k[:, a:b].mul_(g_c)
            return k, b_idx

        k_mod = k.clone()
        if seq_dim == 2:
            for a, b in right_spans:
                k_mod[:, :, a:b].mul_(g_k)
            for a, b in left_spans:
                k_mod[:, :, a:b].mul_(g_c)
        else:
            for a, b in right_spans:
                k_mod[:, a:b].mul_(g_k)
            for a, b in left_spans:
                k_mod[:, a:b].mul_(g_c)
        return k_mod, b_idx

    def _override(func, q, k, v, heads, *args, **kwargs):
        k_steered, b_idx = _steer_k(k, kwargs)
        return _fallback(func, q, k_steered, v, heads, *args, b_idx=b_idx, **kwargs)

    dispatch = resolve_container_dispatch(prev_override, block_prefs)
    container_override = None
    if dispatch is not None:
        def _container_override(q_c, k_c, v_c, heads, *args, **kwargs):
            if hasattr(k_c, "peek"):
                k_raw = k_c.peek()
                k_steered, b_idx = _steer_k(k_raw, kwargs)
                k_arg = k_c if (k_steered is k_raw) else type(k_c)(k_steered)
            else:
                k_steered, b_idx = _steer_k(k_c, kwargs)
                k_arg = k_steered
            return dispatch(q_c, k_arg, v_c, heads, *args, b_idx=b_idx, **kwargs)

        container_override = _container_override

    attach_override_compat_attrs(
        _override,
        prev_override,
        block_prefs=block_prefs,
        container_override=container_override,
    )
    setattr(_override, LOOP_OVERRIDE_ATTR, True)
    setattr(_override, LOOP_PREV_OVERRIDE_ATTR, prev_override)
    return _override


def _make_loop_convergence_attn_forward(
    prev_fn: Any,
    lead_steps: int,
    keep_steps: int,
    strength: float,
    sigma_lo: float,
    sigma_hi: float,
):
    """Single-pass native Sage/FlashAttention forward with zero-copy slice K-gain."""
    def forward(self_attn, x, rope_freqs=None, transformer_options={}):
        topts = transformer_options if isinstance(transformer_options, dict) else {}
        if not topts.get(LOOP_CONVERGENCE_ACTIVE_KEY, False):
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        sigma_v = float(topts.get(LOOP_SIGMA_VALUE_KEY, 1.0))
        sig_w = loop_sigma_weight(sigma_v, sigma_lo=sigma_lo, sigma_hi=sigma_hi)
        eff_balance = 1.0 + (float(strength) - 1.0) * sig_w
        if eff_balance <= 1.0 + 1e-4:
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        layout = topts.get("minimax_h3_layout")
        if layout is None or not hasattr(layout, "segments") or not hasattr(layout, "signature"):
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        win = topts.get("context_window", None)
        if win is not None and getattr(win, "index_list", None) and int(win.index_list[0]) > 0:
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        ranges = _compute_loop_ranges(layout, lead_steps, keep_steps)
        if ranges is None:
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
        _, _, _, ki_ranges, ci_ranges = ranges
        g_k, g_c = _loop_k_gains(eff_balance)

        if isinstance(x, list):
            x = x.pop()
        device = x.device
        s_len = int(x.shape[0])

        qkv = self_attn.qkv_proj(x)
        del x
        q, k, v = qkv.split(self_attn.heads * self_attn.head_dim, dim=-1)
        v = v.view(s_len, self_attn.heads, self_attn.head_dim)
        if rope_freqs is not None:
            import comfy.model_management as mm
            import comfy.quant_ops

            q = q.view(1, s_len, self_attn.heads, self_attn.head_dim)
            k = k.view(1, s_len, self_attn.heads, self_attn.head_dim)
            rot = rope_freqs.shape[-3] * 2
            if mm.in_training:
                with self_attn.q_norm.cast_weight(q) as (qw, _), self_attn.k_norm.cast_weight(k) as (kw, _):
                    from comfy_kitchen.backends import eager

                    q, k = eager.rms_rope_split_half(q, k, rope_freqs, qw, kw, epsilon=self_attn.q_norm.eps, rot_dim=rot)
            else:
                qw = mm.cast_to(self_attn.q_norm.weight, device=device)
                kw = mm.cast_to(self_attn.k_norm.weight, device=device)
                comfy.quant_ops.ck.rms_rope_split_half_(
                    q, k, rope_freqs, qw, kw, epsilon=self_attn.q_norm.eps, rot_dim=rot
                )
            q = q[0]
            k = k[0]
        else:
            q = self_attn.q_norm(q.view(s_len, self_attn.heads, self_attn.head_dim))
            k = self_attn.k_norm(k.view(s_len, self_attn.heads, self_attn.head_dim))

        # Zero-copy in-place contiguous-slice key scaling on fresh qkv buffer.
        if g_k != 1.0:
            for a, b in ki_ranges:
                k[a:b].mul_(g_k)
        if g_c != 1.0:
            for a, b in ci_ranges:
                k[a:b].mul_(g_c)

        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        if hasattr(self_attn, "comfy_attention"):
            from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

            out = optimized_attention(
                AttentionTensorContainer(q),
                AttentionTensorContainer(k),
                AttentionTensorContainer(v),
                self_attn.heads,
                preferred_attention=self_attn.comfy_attention,
                mask=None,
                skip_reshape=True,
                transformer_options=transformer_options,
            )
            return self_attn.out_proj(out.squeeze(0))
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return self_attn.out_proj(out.squeeze(0).transpose(0, 1).reshape(s_len, self_attn.heads * self_attn.head_dim))

    setattr(forward, LOOP_ATTN_ATTR, True)
    setattr(forward, LOOP_PREV_ATTR, prev_fn)
    return forward


def _make_loop_attn_override(
    prev_override: Any,
    lead_steps: int,
    keep_steps: int,
    strength: float,
    block_lo: int,
    block_hi: int,
    sigma_lo: float,
    sigma_hi: float,
    call_state: Dict[str, Any],
):
    """FastStream/SLA-compatible single-pass optimized_attention_override using K-gain."""
    def _fallback(func, q, k, v, heads, *args, **kwargs):
        if prev_override is not None:
            return prev_override(func, q, k, v, heads, *args, **kwargs)
        return func(q, k, v, heads, *args, **kwargs)

    def _override(
        func,
        q,
        k,
        v,
        heads,
        mask=None,
        attn_precision=None,
        skip_reshape=False,
        skip_output_reshape=False,
        transformer_options=None,
        **kw,
    ):
        topts = transformer_options if isinstance(transformer_options, dict) else {}
        explicit_b = topts.get("block_index", None)
        if explicit_b is not None:
            b_idx = int(explicit_b)
        else:
            b_idx = int(call_state.get("block_idx", 0))
            call_state["block_idx"] = b_idx + 1
        if (
            b_idx < block_lo
            or b_idx >= block_hi
            or not skip_reshape
            or mask is not None
            or q.ndim != 4
            or int(q.shape[0]) != 1
            or not topts.get(LOOP_CONVERGENCE_ACTIVE_KEY, False)
        ):
            return _fallback(
                func, q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        sigma_v = float(topts.get(LOOP_SIGMA_VALUE_KEY, 1.0))
        eff_balance = 1.0 + (float(strength) - 1.0) * loop_sigma_weight(sigma_v, sigma_lo=sigma_lo, sigma_hi=sigma_hi)
        if eff_balance <= 1.0 + 1e-4:
            return _fallback(
                func, q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        layout = topts.get("minimax_h3_layout")
        if layout is None or not hasattr(layout, "segments") or not hasattr(layout, "signature"):
            return _fallback(
                func, q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        ranges = _compute_loop_ranges(layout, lead_steps, keep_steps)
        if ranges is None:
            return _fallback(
                func, q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )
        _, _, _, ki_ranges, ci_ranges = ranges
        g_k, g_c = _loop_k_gains(eff_balance)
        k_mod = k.clone()
        if g_k != 1.0:
            for a, b in ki_ranges:
                k_mod[:, :, a:b].mul_(g_k)
        if g_c != 1.0:
            for a, b in ci_ranges:
                k_mod[:, :, a:b].mul_(g_c)
        return _fallback(
            func, q, k_mod, v, heads,
            mask=mask, attn_precision=attn_precision,
            skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
            transformer_options=transformer_options, **kw,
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
        cloned.model_options = dict(cloned.model_options)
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

    call_state: Dict[str, Any] = {"block_idx": 0}
    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(dm_key, LOOP_SIGMA_WRAPPER_KEY, _make_loop_sigma_tracker_wrapper(call_state))
    elif hasattr(cloned, "add_wrapper"):
        cloned.add_wrapper(dm_key, _make_loop_sigma_tracker_wrapper(call_state))

    if hasattr(cloned, "model_options") and isinstance(cloned.model_options, dict):
        cloned.model_options = dict(cloned.model_options)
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
        )
        topts[LOOP_CONVERGENCE_ACTIVE_KEY] = True
        cloned.model_options["transformer_options"] = topts

    n_light = sum(1 for b in _LIGHTING_BLOCK_SET if b < n_blocks) if l_bal > 1.0 + 1e-4 else 0
    logger.info(
        "[Loop Convergence] Native K-steering on blocks [%d:%d] + %d lighting blocks | "
        "lead=%d keep=%d bal=%.2f light=%.2f sigma=[%.2f, %.2f]",
        lo, hi, n_light, l_steps, k_steps, bal, l_bal, sigma_lo, sigma_hi,
    )
    return cloned
