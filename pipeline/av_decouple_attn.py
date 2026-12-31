"""Exact, zero-mask-matrix Video->Audio Cross-Modal Attention Decoupler (single-pass).

Keeps the audio stream (q_a -> k_a, v_a and q_a -> k_v, v_v) and video prefix
(q_v_prefix -> *) 100% untouched reading the TRUE parent tail audio on every step,
while attenuating q_v_new -> k_a_target by factor ``alpha in [0, 1]`` ONLY during
early composition steps (``sigma > min_sigma``).

Uses closed-form LSE subtraction (exact equivalent of adding ``log(alpha)`` to the
``(q_v_new, k_a_target)`` attention logits, zero 26k x 26k dense mask matrix):

    p_A   = exp(lse_A - lse_full)
    delta = (o_base - (1 - alpha) * p_A * o_A) / max(1 - (1 - alpha) * p_A, eps) - o_base
    o_new = o_prev + delta
"""
from __future__ import annotations

import contextvars
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    from .attn_compat import (
        attach_override_compat_attrs,
        call_attention_fallback,
        extract_block_preferred_attentions,
        resolve_block_index_and_check_seq,
    )
    from .midblock_attn_sink import _sdpa_with_lse
except (ImportError, ValueError):
    from pipeline.attn_compat import (
        attach_override_compat_attrs,
        call_attention_fallback,
        extract_block_preferred_attentions,
        resolve_block_index_and_check_seq,
    )
    from pipeline.midblock_attn_sink import _sdpa_with_lse

logger = logging.getLogger("minimax_prefix_stream")

AV_DECOUPLE_WRAPPER_KEY = "minimax_h3_v2a_decouple"


def _collect_audio_key_indices(
    layout: Any,
    latent_t: int,
    prefix_steps: int,
    prefix_audio_ticks: Optional[int],
    target: str,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Return 1D long tensor of audio key token indices targeted for v->a attenuation."""
    parts: List[torch.Tensor] = []
    segs = getattr(layout, "segments", None) or ()
    for seg in segs:
        if len(seg) < 3:
            continue
        sa, sb, kind = int(seg[0]), int(seg[1]), seg[2]
        if sb <= sa:
            continue
        if kind == "audio":
            a_len = sb - sa
            if target == "all":
                parts.append(torch.arange(sa, sb, device=device, dtype=torch.long))
            elif target == "tail":
                if prefix_audio_ticks is not None and prefix_audio_ticks > 0:
                    a_pref = min(a_len, int(prefix_audio_ticks))
                else:
                    a_pref = min(a_len, max(1, int(round(a_len * (float(prefix_steps) / max(1, int(latent_t)))))))
                if a_pref > 0:
                    parts.append(torch.arange(sa, sa + a_pref, device=device, dtype=torch.long))
            elif target == "tail_last20":
                a_pref = min(a_len, int(prefix_audio_ticks or round(a_len * (float(prefix_steps) / max(1, int(latent_t))))))
                n_tail = min(a_pref, 20)
                if n_tail > 0:
                    parts.append(torch.arange(sa + a_pref - n_tail, sa + a_pref, device=device, dtype=torch.long))
        elif target == "all" and kind in ("ref_audio", "cond_audio"):
            parts.append(torch.arange(sa, sb, device=device, dtype=torch.long))
    if not parts:
        return None
    return torch.cat(parts, dim=0)


def compute_v2a_attenuation_delta(
    q_sub: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a_idx: torch.Tensor,
    alpha: float = 0.0,
    scale: Optional[float] = None,
    eps: float = 1e-4,
) -> Optional[Tuple[torch.Tensor, float]]:
    """Compute exact LSE-based additive correction for ``q_sub -> a_idx`` scaled by ``alpha``."""
    b, h, q_len, hd = q_sub.shape
    if q_len <= 0 or a_idx.numel() == 0:
        return None
    a_val = max(0.0, min(1.0, float(alpha)))
    if a_val >= 1.0 - 1e-6:
        return None
    s = (1.0 / math.sqrt(float(hd))) if scale is None else float(scale)

    r_full = _sdpa_with_lse(q_sub, k, v, s)
    if r_full is None:
        return None
    o_full, lse_full = r_full
    r_a = _sdpa_with_lse(q_sub, k.index_select(2, a_idx), v.index_select(2, a_idx), s)
    if r_a is None:
        return None
    o_a, lse_a = r_a

    p_a = torch.exp((lse_a - lse_full).clamp(max=0.0)).unsqueeze(-1)
    w = 1.0 - a_val
    num = o_full.float() - w * p_a * o_a.float()
    den = (1.0 - w * p_a).clamp_min(float(eps))
    delta = (num / den) - o_full.float()
    return delta, float(p_a.mean().item())


def _collect_query_ranges(
    layout: Any,
    latent_t: int,
    prefix_steps: int,
    guard_steps: int,
    capstone: bool,
    q_scope: str,
    s_len: int,
) -> List[Tuple[int, int]]:
    """Return sorted disjoint query index ranges ``[(q0, q1), ...]`` to decouple from audio."""
    segs = getattr(layout, "segments", None) or ()
    video_seg = next((s for s in segs if len(s) >= 3 and s[2] == "video"), None)
    if video_seg is None:
        return []
    va, vb = int(video_seg[0]), int(video_seg[1])
    if vb > s_len or vb <= va:
        return []
    if q_scope == "v_new":
        frame_tokens = (vb - va) // max(1, latent_t)
        if frame_tokens <= 0:
            return []
        gen_end = latent_t - 1 if (capstone and latent_t > prefix_steps + guard_steps + 1) else latent_t
        q0 = va + (prefix_steps + guard_steps) * frame_tokens
        q1 = va + gen_end * frame_tokens
        return [(q0, q1)] if q1 > q0 else []
    if q_scope == "v_all":
        return [(va, vb)]
    if q_scope == "non_audio":
        ranges: List[Tuple[int, int]] = []
        for seg in segs:
            if len(seg) < 3:
                continue
            sa, sb, kind = int(seg[0]), int(seg[1]), seg[2]
            sa, sb = max(0, sa), min(s_len, sb)
            if sb <= sa or kind in ("audio", "ref_audio", "cond_audio"):
                continue
            if ranges and sa <= ranges[-1][1]:
                ranges[-1] = (ranges[-1][0], max(ranges[-1][1], sb))
            else:
                ranges.append((sa, sb))
        return ranges
    return []


def attach_v2a_decouple_wrapper(
    model_patcher: Any,
    prefix_steps: int,
    alpha: float = 0.0,
    target: str = "tail",
    q_scope: str = "v_new",
    min_sigma: float = 0.72,
    guard_steps: int = 0,
    prefix_audio_ticks: Optional[int] = None,
    block_indices: Optional[Sequence[int]] = None,
    enabled: bool = True,
) -> Any:
    """Attach (or clear) early-step Video->Audio cross-modal attention decoupler."""
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    if not hasattr(cloned, "model_options") or not isinstance(cloned.model_options, dict):
        return cloned
    try:
        cloned.model_options = dict(cloned.model_options)
    except AttributeError:
        pass
    topts = dict(cloned.model_options.get("transformer_options") or {})
    prev_ov = topts.get("optimized_attention_override")
    had_prev = bool(prev_ov is not None and getattr(prev_ov, "_minimax_h3_v2a_decouple", False))
    while prev_ov is not None and getattr(prev_ov, "_minimax_h3_v2a_decouple", False):
        prev_ov = getattr(prev_ov, "_minimax_prev_override", None)

    try:
        from comfy.patcher_extension import WrappersMP
        dm_key = WrappersMP.DIFFUSION_MODEL
    except ImportError:
        dm_key = "diffusion_model"
    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(dm_key, AV_DECOUPLE_WRAPPER_KEY)

    if not enabled or prefix_steps <= 0 or float(alpha) >= 1.0 - 1e-6:
        if had_prev:
            if prev_ov is not None:
                topts["optimized_attention_override"] = prev_ov
            else:
                topts.pop("optimized_attention_override", None)
            cloned.model_options["transformer_options"] = topts
        return cloned

    active_blocks = set(int(b) for b in block_indices) if block_indices is not None else None
    step_state: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
        "h3_v2a_decouple_step", default=None
    )
    p_steps = int(prefix_steps)
    p_guard = max(0, int(guard_steps))
    p_alpha = max(0.0, min(1.0, float(alpha)))
    p_min_sigma = float(min_sigma)
    p_target = str(target)
    p_qscope = str(q_scope)
    p_aud_ticks = int(prefix_audio_ticks) if prefix_audio_ticks is not None else None

    def _diffusion(executor, x, timestep, context=None, *args, **kwargs):
        sig_v = 0.0
        try:
            sig_v = float(timestep.flatten()[0].item()) / 1000.0 if torch.is_tensor(timestep) else float(timestep) / 1000.0
        except Exception:
            sig_v = 0.0
        st = {"sigma": sig_v, "block_idx": 0, "p_a_sum": 0.0, "n_calls": 0}
        tok = step_state.set(st)
        try:
            return executor(x, timestep, context, *args, **kwargs)
        finally:
            if st["n_calls"] > 0:
                logger.info(
                    "[V2A-Decouple] sigma=%.3f q=%s target=%s alpha=%.2f calls=%d mean_pA=%.4f",
                    sig_v, p_qscope, p_target, p_alpha, st["n_calls"], st["p_a_sum"] / st["n_calls"],
                )
            step_state.reset(tok)

    block_prefs = extract_block_preferred_attentions(cloned)

    def _fallback(func, q, k, v, heads, *args, b_idx: Optional[int] = None, **kwargs):
        return call_attention_fallback(
            func,
            q,
            k,
            v,
            heads,
            *args,
            prev_override=prev_ov,
            block_prefs=block_prefs,
            b_idx=b_idx,
            **kwargs,
        )

    def _override(
        func, q, k, v, heads,
        mask=None, attn_precision=None,
        skip_reshape=False, skip_output_reshape=False,
        transformer_options=None, **kw,
    ):
        t_opts = transformer_options if isinstance(transformer_options, dict) else {}
        explicit_b = t_opts.get("block_index", None)
        st = step_state.get()
        if st is None or st["sigma"] <= p_min_sigma:
            return _fallback(
                func, q, k, v, heads,
                b_idx=(int(explicit_b) if explicit_b is not None else None),
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        layout = t_opts.get("minimax_h3_layout")
        seq_dim = 2 if skip_reshape else 1
        b_idx, seq_ok = resolve_block_index_and_check_seq(t_opts, st, layout, int(q.shape[seq_dim]))
        if not seq_ok or b_idx is None:
            return _fallback(
                func, q, k, v, heads,
                b_idx=(int(explicit_b) if explicit_b is not None else None),
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        if (
            (active_blocks is not None and b_idx not in active_blocks)
            or not skip_reshape
            or mask is not None
            or q.ndim != 4
            or int(q.shape[0]) != 1
        ):
            return _fallback(
                func, q, k, v, heads,
                b_idx=b_idx,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        latent_t = int(layout.signature[1])
        video_seg = next((s for s in layout.segments if s[2] == "video"), None)
        if video_seg is None or latent_t <= p_steps + p_guard or int(video_seg[1]) > int(q.shape[2]) or int(video_seg[1]) > int(k.shape[2]):
            return _fallback(
                func, q, k, v, heads,
                b_idx=b_idx,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )
        a_idx = _collect_audio_key_indices(layout, latent_t, p_steps, p_aud_ticks, p_target, q.device)
        if a_idx is None or a_idx.numel() == 0:
            return _fallback(
                func, q, k, v, heads,
                b_idx=b_idx,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        _, h_all, s_len, hd = q.shape
        capstone = bool(t_opts.get("minimax_h3_capstone_appended", False))
        q_ranges = _collect_query_ranges(layout, latent_t, p_steps, p_guard, capstone, p_qscope, s_len)
        if not q_ranges:
            return _fallback(
                func, q, k, v, heads,
                b_idx=b_idx,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        # When alpha == 0.0, use exact TRUE_KEY_DROP (k/v without a_idx) so BF16 cancellation
        # can NEVER leak even 1e-4 of audio perturbation into the decoupled queries (exact 0.000e+00!).
        use_key_drop = p_alpha <= 1e-6
        keep_idx: Optional[torch.Tensor] = None
        if use_key_drop:
            drop_mask = torch.zeros((s_len,), dtype=torch.bool, device=q.device)
            drop_mask[a_idx] = True
            keep_idx = torch.nonzero(~drop_mask, as_tuple=False).squeeze(-1)
            if keep_idx.numel() == 0:
                return _fallback(
                    func, q, k, v, heads,
                    b_idx=b_idx,
                    mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                    transformer_options=transformer_options, **kw,
                )

        # Run prev_ov/func first so audio queries (and any non-decoupled queries) stay 100% untouched
        out_prev = _fallback(
            func, q, k, v, heads,
            b_idx=b_idx,
            mask=mask, attn_precision=attn_precision,
            skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
            transformer_options=transformer_options, **kw,
        )

        n_chunks = max(1, min(int(t_opts.get("minimax_head_chunks", 4) or 4), h_all))
        sizes = [h_all // n_chunks + (1 if i < h_all % n_chunks else 0) for i in range(n_chunks)]
        scale = 1.0 / math.sqrt(float(hd))

        # Normalize output view to [1, H, S, D] for in-place slice update
        if skip_output_reshape:
            out_hnd = out_prev.clone()
        else:
            out_hnd = out_prev.reshape(1, s_len, h_all, hd).transpose(1, 2).contiguous()

        pa_vals: List[float] = []
        if use_key_drop and keep_idx is not None:
            k_keep = k.index_select(2, keep_idx)
            v_keep = v.index_select(2, keep_idx)
            route_via_fallback = prev_ov is not None and not hasattr(prev_ov, "is_dense_step")
            for q0, q1 in q_ranges:
                q_sub = q[:, :, q0:q1]
                q_len = int(q1 - q0)
                try:
                    if route_via_fallback:
                        o_drop = _fallback(
                            func, q_sub, k_keep, v_keep, heads,
                            b_idx=b_idx,
                            mask=None, attn_precision=attn_precision,
                            skip_reshape=True, skip_output_reshape=True,
                            transformer_options=transformer_options, **kw,
                        )
                    else:
                        o_drop = call_attention_fallback(
                            func, q_sub, k_keep, v_keep, heads,
                            prev_override=None,
                            block_prefs=block_prefs,
                            b_idx=b_idx,
                            mask=None, attn_precision=attn_precision,
                            skip_reshape=True, skip_output_reshape=True,
                            transformer_options=transformer_options, **kw,
                        )
                    if o_drop.ndim == 3:
                        o_drop = o_drop.reshape(1, q_len, h_all, hd).transpose(1, 2)
                    out_hnd[:, :, q0:q1] = o_drop.to(out_hnd.dtype)
                except Exception as exc:
                    if (
                        (hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError))
                        or "out of memory" in str(exc).lower()
                    ):
                        raise
                    hs = 0
                    for sz in sizes:
                        he = hs + sz
                        o_drop = F.scaled_dot_product_attention(
                            q[:, hs:he, q0:q1], k_keep[:, hs:he], v_keep[:, hs:he], scale=scale
                        )
                        out_hnd[:, hs:he, q0:q1] = o_drop.to(out_hnd.dtype)
                        hs = he
            st["n_calls"] += 1
        else:
            for q0, q1 in q_ranges:
                hs = 0
                for sz in sizes:
                    he = hs + sz
                    res = compute_v2a_attenuation_delta(
                        q[:, hs:he, q0:q1], k[:, hs:he], v[:, hs:he], a_idx, alpha=p_alpha, scale=scale
                    )
                    if res is not None:
                        d_sub, pa_mean = res
                        out_hnd[:, hs:he, q0:q1] = (out_hnd[:, hs:he, q0:q1].float() + d_sub).to(out_hnd.dtype)
                        pa_vals.append(pa_mean)
                    hs = he
            if pa_vals:
                st["p_a_sum"] += sum(pa_vals) / len(pa_vals)
                st["n_calls"] += 1

        if skip_output_reshape:
            return out_hnd
        return out_hnd.transpose(1, 2).reshape(1, s_len, h_all * hd)

    def _passthrough_pred(q, k, v, heads, kwargs):
        t_opts = kwargs.get("transformer_options")
        t_opts = t_opts if isinstance(t_opts, dict) else {}
        explicit_b = t_opts.get("block_index", None)
        st = step_state.get()
        if st is None or st["sigma"] <= p_min_sigma:
            return True, (int(explicit_b) if explicit_b is not None else None)
        layout = t_opts.get("minimax_h3_layout")
        seq_dim = 2 if kwargs.get("skip_reshape", False) else 1
        seq_len_q = int(q.shape[seq_dim]) if q.ndim >= seq_dim + 1 else -1
        b_idx, seq_ok = resolve_block_index_and_check_seq(t_opts, st, layout, seq_len_q)
        if not seq_ok or b_idx is None:
            return True, (int(explicit_b) if explicit_b is not None else None)
        is_pt = (
            (active_blocks is not None and b_idx not in active_blocks)
            or not kwargs.get("skip_reshape", False)
            or kwargs.get("mask", None) is not None
            or q.ndim != 4
            or int(q.shape[0]) != 1
        )
        return is_pt, b_idx

    _override._minimax_h3_v2a_decouple = True  # type: ignore[attr-defined]
    _override._minimax_prev_override = prev_ov  # type: ignore[attr-defined]
    attach_override_compat_attrs(
        _override,
        prev_ov,
        block_prefs=block_prefs,
        passthrough_predicate=_passthrough_pred,
    )

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(dm_key, AV_DECOUPLE_WRAPPER_KEY, _diffusion)
    topts["optimized_attention_override"] = _override
    cloned.model_options["transformer_options"] = topts
    return cloned
