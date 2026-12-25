"""FastStream-compatible mid-block DiT Joint-AV attention sink & prefix-tail attenuation.

Intercepts DiT mid-level structure/texture blocks (default 18, 21, 24, 27, 30)
inside ``optimized_attention_override``, chaining safely outside ``anchor_sink``
lighting blocks (31-47) and FastStream/SLA.

Uses fused CUDA ``_scaled_dot_product_efficient_attention`` (exact LSE in 1 pass)
for exact multi-subset softmax reweighting on non-seam generated queries
(``t >= prefix_steps + seam_guard_steps``):
  adj = (out + (b - 1) * pK * oK + (sT - 1) * pT * oT) / (1 + (b - 1) * pK + (sT - 1) * pT)
with proper per-frame spatial DC removal when ``dc_retain < 1.0`` (preserving
100% of AC identity/texture transfer without importing reference-sheet backdrop
lighting across One-Take scene transitions) plus optional joint audio tail
attenuation on non-seam generated audio tokens.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

try:
    from .anchor_sink import (
        _KEYSTONE_BLEND_SLICE,
        _balanced_attention_group,
        _collect_ref_and_sink_indices,
        _has_root_sink_anchor,
    )
except (ImportError, ValueError):
    from pipeline.anchor_sink import (
        _KEYSTONE_BLEND_SLICE,
        _balanced_attention_group,
        _collect_ref_and_sink_indices,
        _has_root_sink_anchor,
    )

logger = logging.getLogger("minimax_prefix_stream")

DEFAULT_MIDBLOCK_INDICES: Tuple[int, ...] = (18, 21, 24, 27, 30)
DEFAULT_MIDBLOCK_BALANCE: float = 1.30
DEFAULT_MIDBLOCK_TAIL_SCALE: float = 0.70
DEFAULT_MIDBLOCK_AUDIO_TAIL_SCALE: float = 1.00
DEFAULT_MIDBLOCK_TAIL_STEPS: int = 3
DEFAULT_MIDBLOCK_SEAM_GUARD: int = 2


def _sdpa_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Return ``(out [1,h,Nq,D], lse [1,h,Nq])`` using fused CUDA kernel or exact CPU math."""
    if q.is_cuda:
        try:
            out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(
                q, k, v, None, True, 0.0, False, scale=scale
            )[:2]
            return out, lse.float()[..., : q.shape[2]]
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise
            return None
    if int(q.shape[2]) * int(k.shape[2]) > 4_000_000:
        return None
    logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    lse = torch.logsumexp(logits, dim=-1)
    probs = torch.exp(logits - lse.unsqueeze(-1))
    out = torch.matmul(probs, v.float()).to(q.dtype)
    return out, lse


def _scaled_tail_balanced_group(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ki: torch.Tensor,
    ci_mem: torch.Tensor,
    ci_tail: torch.Tensor,
    balance: float,
    tail_scale: float,
    q_range: Tuple[int, int],
    dc_retain: float = 1.0,
    frame_tokens: int = 0,
    audio_q_range: Optional[Tuple[int, int]] = None,
    audio_ki: Optional[torch.Tensor] = None,
    audio_tail: Optional[torch.Tensor] = None,
    audio_bal: float = 1.0,
    audio_tail_scale: float = 1.0,
) -> Optional[torch.Tensor]:
    """Exact fused-LSE multi-subset softmax reweighting for video + audio."""
    b, h, s_len, hd = q.shape
    scale = float(hd) ** -0.5
    base = _sdpa_with_lse(q, k, v, scale)
    if base is None:
        return None
    out, lse_full = base

    def _apply_subset_reweight(
        qs: int,
        qe: int,
        sub_ki: Optional[torch.Tensor],
        sub_bal: float,
        sub_ti: Optional[torch.Tensor],
        sub_tscale: float,
        sub_dc_retain: float,
        sub_frame_tokens: int,
    ) -> None:
        nonlocal out
        qs = max(0, int(qs))
        qe = min(s_len, int(qe))
        q_len = qe - qs
        if q_len <= 0:
            return
        do_k = (sub_ki is not None and sub_ki.numel() > 0 and abs(float(sub_bal) - 1.0) >= 1e-4)
        do_t = (sub_ti is not None and sub_ti.numel() > 0 and abs(float(sub_tscale) - 1.0) >= 1e-4)
        if not do_k and not do_t:
            return

        q_sub = q[:, :, qs:qe]
        lse_sub = lse_full[:, :, qs:qe]
        o_base = out[:, :, qs:qe].float()
        num = o_base.clone()
        denom = torch.ones((b, h, q_len, 1), device=q.device, dtype=torch.float32)

        if do_k:
            kK, vK = k.index_select(2, sub_ki), v.index_select(2, sub_ki)
            rk = _sdpa_with_lse(q_sub, kK, vK, scale)
            if rk is not None:
                oK, lseK = rk
                pK = torch.exp((lseK - lse_sub).clamp(max=0.0)).unsqueeze(-1)
                dK = (float(sub_bal) - 1.0) * pK
                num = num + dK * oK.float()
                denom = denom + dK

        if do_t:
            kT, vT = k.index_select(2, sub_ti), v.index_select(2, sub_ti)
            rt = _sdpa_with_lse(q_sub, kT, vT, scale)
            if rt is not None:
                oT, lseT = rt
                pT = torch.exp((lseT - lse_sub).clamp(max=0.0)).unsqueeze(-1)
                dT = (float(sub_tscale) - 1.0) * pT
                num = num + dT * oT.float()
                denom = denom + dT

        adj = num / denom.clamp_min(1e-4)
        diff = adj - o_base
        if sub_dc_retain < 1.0 - 1e-5 and sub_frame_tokens > 0 and q_len % int(sub_frame_tokens) == 0:
            dc_remove = 1.0 - max(0.0, float(sub_dc_retain))
            n_frames = q_len // int(sub_frame_tokens)
            ft = int(sub_frame_tokens)
            fpc = max(1, _KEYSTONE_BLEND_SLICE // ft)
            for f0 in range(0, n_frames, fpc):
                f1 = min(n_frames, f0 + fpc)
                r0, r1 = f0 * ft, f1 * ft
                df = diff[:, :, r0:r1].view(b, h, f1 - f0, ft, hd)
                df = df - dc_remove * df.mean(dim=3, keepdim=True)
                out[:, :, qs + r0 : qs + r1] = (o_base[:, :, r0:r1] + df.view(b, h, r1 - r0, hd)).to(out.dtype)
        else:
            out[:, :, qs:qe] = (o_base + diff).to(out.dtype)

    _apply_subset_reweight(
        q_range[0], q_range[1],
        ki, balance,
        ci_tail, tail_scale,
        dc_retain, frame_tokens,
    )

    if audio_q_range is not None:
        _apply_subset_reweight(
            audio_q_range[0], audio_q_range[1],
            audio_ki, audio_bal,
            audio_tail, audio_tail_scale,
            1.0, 0,
        )

    return out


def attach_midblock_attn_sink_wrapper(
    model_patcher: Any,
    prefix_steps: int,
    block_indices: Sequence[int] = DEFAULT_MIDBLOCK_INDICES,
    balance: float = DEFAULT_MIDBLOCK_BALANCE,
    tail_scale: float = DEFAULT_MIDBLOCK_TAIL_SCALE,
    tail_steps: int = DEFAULT_MIDBLOCK_TAIL_STEPS,
    audio_tail_scale: float = DEFAULT_MIDBLOCK_AUDIO_TAIL_SCALE,
    seam_guard_steps: int = DEFAULT_MIDBLOCK_SEAM_GUARD,
    enabled: bool = True,
) -> Any:
    """Attach (or clear when disabled) FastStream-safe mid-block Joint-AV attention sink."""
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    if not hasattr(cloned, "model_options") or not isinstance(cloned.model_options, dict):
        return cloned
    try:
        cloned.model_options = dict(cloned.model_options)
    except AttributeError:
        pass
    topts = dict(cloned.model_options.get("transformer_options") or {})
    prev_ov = topts.get("optimized_attention_override")
    had_midblock = bool(prev_ov is not None and getattr(prev_ov, "_minimax_h3_midblock_override", False))
    while prev_ov is not None and getattr(prev_ov, "_minimax_h3_midblock_override", False):
        prev_ov = getattr(prev_ov, "_minimax_prev_override", None)

    try:
        from comfy.patcher_extension import WrappersMP
        dm_key = WrappersMP.DIFFUSION_MODEL
    except ImportError:
        dm_key = "diffusion_model"
    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(dm_key, "minimax_h3_midblock_attn_reset")

    if not enabled or prefix_steps <= 0 or (
        abs(float(balance) - 1.0) < 1e-4
        and abs(float(tail_scale) - 1.0) < 1e-4
        and abs(float(audio_tail_scale) - 1.0) < 1e-4
    ):
        if had_midblock:
            if prev_ov is not None:
                topts["optimized_attention_override"] = prev_ov
            else:
                topts.pop("optimized_attention_override", None)
            cloned.model_options["transformer_options"] = topts
        return cloned

    active_blocks = set(int(b) for b in block_indices)
    call_state: Dict[str, Any] = {"block_idx": 0}
    p_steps = int(prefix_steps)
    p_bal = float(balance)
    p_tscale = float(tail_scale)
    p_atscale = float(audio_tail_scale)
    p_tsteps = max(0, int(tail_steps))
    p_guard = max(1, int(seam_guard_steps))
    use_fast_bal = (abs(p_tscale - 1.0) < 1e-4) and (abs(p_atscale - 1.0) < 1e-4)

    def _fallback(func, q, k, v, heads, *args, **kwargs):
        if prev_ov is not None:
            return prev_ov(func, q, k, v, heads, *args, **kwargs)
        return func(q, k, v, heads, *args, **kwargs)

    def _override(
        func, q, k, v, heads,
        mask=None, attn_precision=None,
        skip_reshape=False, skip_output_reshape=False,
        transformer_options=None, **kw,
    ):
        b_idx = int(call_state.get("block_idx", 0))
        call_state["block_idx"] = b_idx + 1
        t_opts = transformer_options if isinstance(transformer_options, dict) else {}
        if (
            b_idx not in active_blocks
            or not skip_reshape
            or mask is not None
            or q.ndim != 4
            or int(q.shape[0]) != 1
            or not t_opts.get("minimax_h3_ref_lighting_active", False)
        ):
            return _fallback(
                func, q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        layout = t_opts.get("minimax_h3_layout")
        if layout is None or not hasattr(layout, "segments") or not hasattr(layout, "signature"):
            return _fallback(
                func, q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )
        latent_t = int(layout.signature[1])
        video_seg = next((s for s in layout.segments if s[2] == "video"), None)
        if video_seg is None or latent_t <= p_steps + p_guard:
            return _fallback(
                func, q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )
        va, vb, _ = video_seg
        frame_tokens = (vb - va) // latent_t
        if frame_tokens <= 0:
            return _fallback(
                func, q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        device, dtype = q.device, q.dtype
        sink_conds = t_opts.get("minimax_h3_sink_cond_indices")
        ki = _collect_ref_and_sink_indices(layout, sink_conds, device=device)
        if ki is None or ki.numel() == 0:
            return _fallback(
                func, q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )
        dc_retain = 1.0 if _has_root_sink_anchor(layout, sink_conds) else 0.0
        capstone_appended = bool(t_opts.get("minimax_h3_capstone_appended", False))
        gen_end_step = latent_t - 1 if (capstone_appended and latent_t > p_steps + p_guard + 1) else latent_t
        q_range = (va + (p_steps + p_guard) * frame_tokens, va + gen_end_step * frame_tokens)
        if q_range[1] <= q_range[0]:
            return _fallback(
                func, q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        ci = torch.arange(va, va + p_steps * frame_tokens, device=device, dtype=torch.long)
        _, h_all, s_len, hd = q.shape
        n_chunks = max(1, min(int(t_opts.get("minimax_head_chunks", 4) or 4), h_all))
        sizes = [h_all // n_chunks + (1 if i < h_all % n_chunks else 0) for i in range(n_chunks)]
        out_hnd = torch.empty((1, h_all, s_len, hd), dtype=dtype, device=device)
        hs = 0
        if use_fast_bal:
            for sz in sizes:
                he = hs + sz
                o_g = _balanced_attention_group(
                    q[:, hs:he], k[:, hs:he], v[:, hs:he], ki, ci, p_bal,
                    q_range=q_range, dc_retain=dc_retain, frame_tokens=frame_tokens,
                )
                if o_g is None:
                    return _fallback(
                        func, q, k, v, heads,
                        mask=mask, attn_precision=attn_precision,
                        skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                        transformer_options=transformer_options, **kw,
                    )
                out_hnd[:, hs:he] = o_g.to(dtype)
                hs = he
        else:
            tail_n = min(p_tsteps, p_steps)
            ci_tail = torch.arange(va + (p_steps - tail_n) * frame_tokens, va + p_steps * frame_tokens, device=device, dtype=torch.long)
            ci_mem = torch.arange(va, va + (p_steps - tail_n) * frame_tokens, device=device, dtype=torch.long)
            ai_tail = None
            a_q_range = None
            cond_aud_idx = None
            if abs(p_atscale - 1.0) >= 1e-4:
                aud_seg = next((s for s in layout.segments if s[2] == "audio"), None)
                if aud_seg is not None:
                    aa, ab, _ = aud_seg
                    a_len = ab - aa
                    a_pref = int(round(a_len * (p_steps / float(latent_t))))
                    a_tail = max(1, int(round(a_len * (tail_n / float(latent_t)))))
                    a_guard = max(1, int(round(a_len * (p_guard / float(latent_t)))))
                    if a_pref >= 2 and a_pref + a_guard < a_len:
                        ai_tail = torch.arange(aa + max(0, a_pref - a_tail), aa + a_pref, device=device, dtype=torch.long)
                        a_q_range = (aa + a_pref + a_guard, ab)
                        c_segs = [torch.arange(s[0], s[1], device=device, dtype=torch.long) for s in layout.segments if s[2] == "cond_audio"]
                        if c_segs:
                            cond_aud_idx = torch.cat(c_segs, dim=0)
            for sz in sizes:
                he = hs + sz
                o_g = _scaled_tail_balanced_group(
                    q[:, hs:he], k[:, hs:he], v[:, hs:he], ki, ci_mem, ci_tail,
                    balance=p_bal, tail_scale=p_tscale, q_range=q_range,
                    dc_retain=dc_retain, frame_tokens=frame_tokens,
                    audio_q_range=a_q_range, audio_ki=cond_aud_idx, audio_tail=ai_tail,
                    audio_bal=(1.25 if cond_aud_idx is not None else 1.0),
                    audio_tail_scale=p_atscale,
                )
                if o_g is None:
                    return _fallback(
                        func, q, k, v, heads,
                        mask=mask, attn_precision=attn_precision,
                        skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                        transformer_options=transformer_options, **kw,
                    )
                out_hnd[:, hs:he] = o_g.to(dtype)
                hs = he

        if skip_output_reshape:
            return out_hnd
        return out_hnd.transpose(1, 2).reshape(1, s_len, h_all * hd)

    _override._minimax_h3_midblock_override = True
    _override._minimax_prev_override = prev_ov
    if prev_ov is not None and hasattr(prev_ov, "is_dense_step"):
        _override.is_dense_step = prev_ov.is_dense_step

    def _reset_wrapper(executor, *args, **kwargs):
        call_state["block_idx"] = 0
        return executor(*args, **kwargs)

    topts["optimized_attention_override"] = _override
    cloned.model_options["transformer_options"] = topts
    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(dm_key, "minimax_h3_midblock_attn_reset", _reset_wrapper)
    logger.info(
        "[MidBlock-AttnSink] attached on blocks %s (bal=%.2f, tail_scale=%.2f, a_tail=%.2f, tail_steps=%d, guard=%d)",
        tuple(sorted(active_blocks)), p_bal, p_tscale, p_atscale, p_tsteps, p_guard,
    )
    return cloned
