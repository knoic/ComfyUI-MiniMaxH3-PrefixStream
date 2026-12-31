"""FastStream-compatible Deep Split-Anchor Joint-AV Attention Sink & Tail Value Cleansing (v2.10.0).

Intercepts DiT structural (10, 12, 14, 16), mid-level (18, 21, 24, 27, 30), and
late lighting/detail blocks (31-47) inside ``optimized_attention_override`` using
exact ``transformer_options["block_index"]`` (eliminating the +2 TokenRefiner
counter shift that skipped blocks 46-47 in v2.9.0).

Key v2.10.0 mechanisms (strictly on-manifold, zero extra NFE/tokens, prefix bit-exact):
1. Split Reference Anchoring: separates same-scene Shot-1 ``Ref2V`` (``dc_retain=1.0``,
   full lighting/skin/bokeh transfer) from external character-sheet ``ref_img``
   (``dc_retain=0.0``, pure AC identity transfer).
2. Head-Role-Gated Tail Attenuation across blocks 10-47: preserves ``tail_scale=1.0``
   on local motion heads (seam continuity) while attenuating degraded parent tail
   steps (last 2 prefix steps) on memory/anchor heads.
3. Body-Only On-Manifold Tail Value Cleansing: for non-seam body queries
   (``t >= prefix_steps + seam_guard_steps``), pulls matched degraded ``V_tail``
   tokens toward clean same-scene ``V_ref2v`` via centered-cosine gating while
   keeping seam queries 100% raw.
4. Native Joint-AV ``Ref2A`` Attention Boost: detects ``ref_audio`` segments
   (in addition to ``cond_audio``) and boosts clean Shot-1 audio reference tokens
   while gently attenuating stale audio prefix tokens on non-seam audio queries.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    from .anchor_sink import (
        _KEYSTONE_BLEND_SLICE,
        _balanced_attention_group,
        _classify_head_forcing_balances,
        _collect_ref_and_sink_indices,
        _has_root_sink_anchor,
    )
    from .attn_compat import (
        attach_override_compat_attrs,
        call_attention_fallback,
        extract_block_preferred_attentions,
        is_anchor_lighting_override,
        pause_malloc_graph,
        resolve_head_chunks,
    )
except (ImportError, ValueError):
    from pipeline.anchor_sink import (
        _KEYSTONE_BLEND_SLICE,
        _balanced_attention_group,
        _classify_head_forcing_balances,
        _collect_ref_and_sink_indices,
        _has_root_sink_anchor,
    )
    from pipeline.attn_compat import (
        attach_override_compat_attrs,
        call_attention_fallback,
        extract_block_preferred_attentions,
        is_anchor_lighting_override,
        pause_malloc_graph,
        resolve_head_chunks,
    )

logger = logging.getLogger("minimax_prefix_stream")

DEFAULT_EARLY_BLOCK_INDICES: Tuple[int, ...] = (10, 12, 14, 16)
DEFAULT_MIDBLOCK_INDICES: Tuple[int, ...] = (18, 21, 24, 27, 30)
DEFAULT_LATE_BLOCK_INDICES: Tuple[int, ...] = tuple(range(31, 48))
DEFAULT_MIDBLOCK_BALANCE: float = 1.30
DEFAULT_MIDBLOCK_TAIL_SCALE: float = 0.70
DEFAULT_MIDBLOCK_AUDIO_TAIL_SCALE: float = 1.00
DEFAULT_MIDBLOCK_TAIL_STEPS: int = 3
DEFAULT_MIDBLOCK_SEAM_GUARD: int = 2

# v2.10.0 Deep Split-Anchor Joint-AV defaults (verified S33 champion R2_B)
DEFAULT_V210_R2V_EARLY: float = 1.30
DEFAULT_V210_R2V_MID: float = 1.50
DEFAULT_V210_R2V_LATE: float = 1.90
DEFAULT_V210_CHAR_BAL: float = 1.25
DEFAULT_V210_TAIL_EARLY: float = 0.78
DEFAULT_V210_TAIL_MID: float = 0.62
DEFAULT_V210_TAIL_LATE: float = 0.55
DEFAULT_V210_TAIL_VC_BETA: float = 0.40
DEFAULT_V210_TAIL_VC_TAU: float = 0.65
DEFAULT_V210_REF2A_BAL: float = 1.18
DEFAULT_V210_AUDIO_PREF_SCALE: float = 0.94


def _sdpa_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Return ``(out [1,h,Nq,D], lse [1,h,Nq])`` using fused CUDA kernel or exact CPU math."""
    if q.is_cuda:
        if q.dtype in (torch.bfloat16, torch.float16):
            try:
                out, lse = torch.ops.aten._scaled_dot_product_flash_attention(
                    q, k, v, 0.0, False, scale=scale
                )[:2]
                return out, lse.float()[..., : q.shape[2]]
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    raise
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


def split_ref_and_audio_segments(
    layout: Any,
    frame_tokens: int,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Split ``layout.segments`` into ``(char_sheet_idx, ref2v_idx, ref2a_idx)``.

    Distinguishes user external character-sheet ``ref_img`` (different aspect/size or
    leading single-frame ref before appended same-scene ``Ref2V`` blocks) from
    same-scene Shot-1 ``Ref2V`` blocks and native ``ref_audio``/``cond_audio`` blocks.
    """
    segs = getattr(layout, "segments", None) or ()
    char_idx: List[torch.Tensor] = []
    ref2v_idx: List[torch.Tensor] = []
    ref2a_idx: List[torch.Tensor] = []
    ref_img_segs = [(int(a), int(b)) for a, b, k in segs if k == "ref_img" and int(b) > int(a)]
    ft = max(1, int(frame_tokens))
    for idx_i, (a, b) in enumerate(ref_img_segs):
        n = b - a
        t_ar = torch.arange(a, b, device=device, dtype=torch.long)
        if idx_i == 0 and (n != ft and n % ft != 0):
            char_idx.append(t_ar)
        elif idx_i == 0 and len(ref_img_segs) > 1:
            char_idx.append(t_ar)
        elif len(ref_img_segs) == 1 and n == ft:
            # Single frame ref_img with matching frame_tokens: treat conservatively as char_sheet (dc=0)
            char_idx.append(t_ar)
        else:
            ref2v_idx.append(t_ar)
    for a, b, k in segs:
        if int(b) > int(a) and k in ("ref_audio", "cond_audio"):
            ref2a_idx.append(torch.arange(int(a), int(b), device=device, dtype=torch.long))

    def _cat(lst: List[torch.Tensor]) -> Optional[torch.Tensor]:
        if not lst:
            return None
        return lst[0] if len(lst) == 1 else torch.cat(lst, dim=0)

    return _cat(char_idx), _cat(ref2v_idx), _cat(ref2a_idx)


def cleanse_tail_values_on_manifold(
    k: torch.Tensor,
    v: torch.Tensor,
    r2v_i: torch.Tensor,
    ci_tail: torch.Tensor,
    tau: float = DEFAULT_V210_TAIL_VC_TAU,
    beta: float = DEFAULT_V210_TAIL_VC_BETA,
) -> torch.Tensor:
    """Compute centered-cosine confidence-gated Value pullback on ``ci_tail`` toward ``r2v_i``.

    Returns ``v_tail_clean`` of shape ``[1, H, len(ci_tail), D]`` without mutating ``v``,
    so seam queries continue reading untouched raw prefix values while body queries
    receive on-manifold cleansed tail values.
    """
    _, _, _, hd = v.shape
    kt = k.index_select(2, ci_tail)
    vt = v.index_select(2, ci_tail)
    kr = k.index_select(2, r2v_i)
    vr = v.index_select(2, r2v_i)
    nt = int(kt.shape[2])
    if nt == 0 or int(kr.shape[2]) == 0 or float(beta) <= 0.0:
        return vt

    k_mu = torch.cat([kt, kr], dim=2).mean(dim=2, keepdim=True)
    kt_n = F.normalize((kt - k_mu).float(), dim=-1).to(kt.dtype)
    kr_nt = F.normalize((kr - k_mu).float(), dim=-1).to(kt.dtype).transpose(-2, -1)

    v_clean = vt.clone()
    for p0 in range(0, nt, 512):
        p1 = min(nt, p0 + 512)
        sc = torch.matmul(kt_n[:, :, p0:p1], kr_nt)
        best_s, best_i = sc.max(dim=-1)
        gate = ((best_s.float() - float(tau)) / 0.25).clamp(0.0, 1.0).unsqueeze(-1)
        v_match = torch.gather(vr, 2, best_i.unsqueeze(-1).expand(-1, -1, -1, hd))
        vp = vt[:, :, p0:p1]
        v_clean[:, :, p0:p1] = (vp.float() + (float(beta) * gate) * (v_match.float() - vp.float())).to(vp.dtype)
    return v_clean


def cleanse_tail_kv_soft_on_manifold(
    k: torch.Tensor,
    v: torch.Tensor,
    r2v_i: torch.Tensor,
    ci_tail: torch.Tensor,
    tau: float = DEFAULT_V210_TAIL_VC_TAU,
    beta: float = DEFAULT_V210_TAIL_VC_BETA,
    temp: float = 0.10,
    topk: int = 8,
    chunk: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Paired ``(K, V)`` soft top-k retrieval pullback on ``ci_tail`` toward ``r2v_i``.

    Pulls both ``K_tail`` and ``V_tail`` toward the same temperature-weighted top-k
    ``Ref2V`` neighborhood with an identical confidence gate ``beta * gate`` and
    returns ``(k_tail_clean, v_tail_clean)`` without mutating ``k`` or ``v``.
    Uses sparse top-k gather (no dense scatter matmul) to keep VRAM and latency minimal.
    """
    kt = k.index_select(2, ci_tail)
    vt = v.index_select(2, ci_tail)
    kr = k.index_select(2, r2v_i)
    vr = v.index_select(2, r2v_i)
    b, hh, nt, d = kt.shape
    nr = int(kr.shape[2])
    if nt == 0 or nr == 0 or float(beta) <= 0.0:
        return kt, vt

    kk = max(1, min(int(topk), nr))
    eff_temp = max(1e-3, float(temp))
    eff_chunk = max(64, min(int(chunk), max(64, 10_000_000 // max(1, int(hh) * nr))))

    k_mu = torch.cat([kt, kr], dim=2).mean(dim=2, keepdim=True)
    use_tc = bool(kt.is_cuda and kt.dtype in (torch.bfloat16, torch.float16))
    if use_tc:
        kt_n_fast = F.normalize((kt - k_mu).float(), dim=-1).to(kt.dtype)
        kr_nt_fast = F.normalize((kr - k_mu).float(), dim=-1).to(kt.dtype).transpose(-2, -1)
    else:
        kt_n_fast = F.normalize((kt - k_mu).float(), dim=-1)
        kr_nt_fast = F.normalize((kr - k_mu).float(), dim=-1).transpose(-2, -1)

    kr_flat = kr.contiguous().reshape(b * hh * nr, d)
    vr_flat = vr.contiguous().reshape(b * hh * nr, d)
    h_off = (torch.arange(b * hh, device=kt.device, dtype=torch.long) * nr).view(b, hh, 1, 1)

    k_clean = kt.clone()
    v_clean = vt.clone()
    for p0 in range(0, nt, eff_chunk):
        p1 = min(nt, p0 + eff_chunk)
        sc = torch.matmul(kt_n_fast[:, :, p0:p1], kr_nt_fast)
        top_s, top_i = sc.topk(kk, dim=-1)
        top_s_f = top_s.float()
        w = torch.softmax(top_s_f / eff_temp, dim=-1).unsqueeze(-1)
        fidx = (top_i + h_off).reshape(-1)
        k_match = (kr_flat.index_select(0, fidx).view(b, hh, p1 - p0, kk, d).float() * w).sum(dim=-2)
        v_match = (vr_flat.index_select(0, fidx).view(b, hh, p1 - p0, kk, d).float() * w).sum(dim=-2)
        best_s = top_s_f[..., 0]
        gate = ((best_s - float(tau)) / 0.25).clamp(0.0, 1.0).unsqueeze(-1)
        gamma = float(beta) * gate
        kp = kt[:, :, p0:p1].float()
        vp = vt[:, :, p0:p1].float()
        k_clean[:, :, p0:p1] = (kp + gamma * (k_match - kp)).to(kt.dtype)
        v_clean[:, :, p0:p1] = (vp + gamma * (v_match - vp)).to(vt.dtype)
    return k_clean, v_clean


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


def _split_av_rebalance_group(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r2v_i: Optional[torch.Tensor],
    char_i: Optional[torch.Tensor],
    ci_tail: torch.Tensor,
    r2v_bal_h: torch.Tensor,
    tail_scale_h: torch.Tensor,
    char_bal: float,
    q_range: Tuple[int, int],
    frame_tokens: int,
    do_tail_vc: bool = False,
    tail_vc_beta: float = DEFAULT_V210_TAIL_VC_BETA,
    tail_vc_tau: float = DEFAULT_V210_TAIL_VC_TAU,
    audio_q_range: Optional[Tuple[int, int]] = None,
    r2a_i: Optional[torch.Tensor] = None,
    audio_pref_idx: Optional[torch.Tensor] = None,
    ref2a_bal: float = DEFAULT_V210_REF2A_BAL,
    audio_pref_scale: float = DEFAULT_V210_AUDIO_PREF_SCALE,
    precomputed_tail_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Optional[torch.Tensor]:
    """Exact fused-LSE split-anchor Joint-AV reweighting for one head chunk."""
    b, sz, s_len, hd = q.shape
    scale = float(hd) ** -0.5
    base = _sdpa_with_lse(q, k, v, scale)
    if base is None:
        return None
    out, lse_full = base

    q0, q1 = max(0, int(q_range[0])), min(s_len, int(q_range[1]))
    if q1 > q0:
        q_sub = q[:, :, q0:q1]
        lse_sub = lse_full[:, :, q0:q1]
        o_base = out[:, :, q0:q1].float()
        num = o_base.clone()
        denom = torch.ones((b, sz, q1 - q0, 1), device=q.device, dtype=torch.float32)

        if r2v_i is not None and r2v_i.numel() > 0:
            kr_g = k.index_select(2, r2v_i)
            vr_g = v.index_select(2, r2v_i)
            rk = _sdpa_with_lse(q_sub, kr_g, vr_g, scale)
            del kr_g, vr_g
            if rk is not None:
                oR, lseR = rk
                pR = torch.exp((lseR - lse_sub).clamp(max=0.0)).unsqueeze(-1)
                dR = (r2v_bal_h - 1.0) * pR
                num = num + dR * oR.float()
                denom = denom + dR
                del oR, lseR, pR, dR

        if ci_tail is not None and ci_tail.numel() > 0:
            kt_g = k.index_select(2, ci_tail)
            vt_g = v.index_select(2, ci_tail)
            rt = _sdpa_with_lse(q_sub, kt_g, vt_g, scale)
            del kt_g, vt_g
            if rt is not None:
                oT_raw, lseT = rt
                pT = torch.exp((lseT - lse_sub).clamp(max=0.0)).unsqueeze(-1)
                if do_tail_vc and r2v_i is not None and r2v_i.numel() > 0:
                    # Mass-matched Paired-KV soft retrieval: pulls (K_tail, V_tail) coherently
                    # toward verified same-scene Ref2V while locking routing mass to pT.
                    if precomputed_tail_kv is not None:
                        kt_clean, vt_clean = precomputed_tail_kv
                    else:
                        kt_clean, vt_clean = cleanse_tail_kv_soft_on_manifold(
                            k, v, r2v_i, ci_tail, tau=tail_vc_tau, beta=tail_vc_beta
                        )
                    rtc = _sdpa_with_lse(q_sub, kt_clean, vt_clean, scale)
                    del kt_clean, vt_clean
                    if rtc is not None:
                        oT_clean, _ = rtc
                        num = num + pT * (tail_scale_h * oT_clean.float() - oT_raw.float())
                        denom = denom + (tail_scale_h - 1.0) * pT
                        del oT_clean
                    else:
                        dT = (tail_scale_h - 1.0) * pT
                        num = num + dT * oT_raw.float()
                        denom = denom + dT
                else:
                    dT = (tail_scale_h - 1.0) * pT
                    num = num + dT * oT_raw.float()
                    denom = denom + dT
                del oT_raw, lseT, pT

        adj_same = num / denom.clamp_min(1e-4)

        if char_i is not None and char_i.numel() > 0 and abs(float(char_bal) - 1.0) >= 1e-3:
            kc_g = k.index_select(2, char_i)
            vc_g = v.index_select(2, char_i)
            rc = _sdpa_with_lse(q_sub, kc_g, vc_g, scale)
            del kc_g, vc_g
            if rc is not None:
                oC, lseC = rc
                pC = torch.exp((lseC - lse_sub).clamp(max=0.0)).unsqueeze(-1)
                dC = (float(char_bal) - 1.0) * pC
                adj_c = (o_base + dC * oC.float()) / (1.0 + dC).clamp_min(1e-4)
                diff_c = adj_c - o_base
                ft = int(frame_tokens)
                if ft > 0 and (q1 - q0) % ft == 0:
                    n_fr = (q1 - q0) // ft
                    fpc = max(1, _KEYSTONE_BLEND_SLICE // ft)
                    for f0 in range(0, n_fr, fpc):
                        f1 = min(n_fr, f0 + fpc)
                        r0, r1 = f0 * ft, f1 * ft
                        dv = diff_c[:, :, r0:r1].view(b, sz, f1 - f0, ft, hd)
                        diff_c[:, :, r0:r1] = (dv - dv.mean(dim=3, keepdim=True)).view(b, sz, r1 - r0, hd)
                adj_same = adj_same + diff_c
                del oC, lseC, pC, dC, adj_c, diff_c

        out[:, :, q0:q1] = adj_same.to(out.dtype)

    if audio_q_range is not None:
        aq0, aq1 = max(0, int(audio_q_range[0])), min(s_len, int(audio_q_range[1]))
        if aq1 > aq0:
            aq_sub = q[:, :, aq0:aq1]
            alse_sub = lse_full[:, :, aq0:aq1]
            ao_base = out[:, :, aq0:aq1].float()
            anum = ao_base.clone()
            aden = torch.ones((b, sz, aq1 - aq0, 1), device=q.device, dtype=torch.float32)
            if r2a_i is not None and r2a_i.numel() > 0 and abs(float(ref2a_bal) - 1.0) >= 1e-3:
                ka_g = k.index_select(2, r2a_i)
                va_g = v.index_select(2, r2a_i)
                ra = _sdpa_with_lse(aq_sub, ka_g, va_g, scale)
                del ka_g, va_g
                if ra is not None:
                    oA, lseA = ra
                    pA = torch.exp((lseA - alse_sub).clamp(max=0.0)).unsqueeze(-1)
                    dA = (float(ref2a_bal) - 1.0) * pA
                    anum = anum + dA * oA.float()
                    aden = aden + dA
                    del oA, lseA, pA, dA
            if audio_pref_idx is not None and audio_pref_idx.numel() > 0 and abs(float(audio_pref_scale) - 1.0) >= 1e-3:
                kp_g = k.index_select(2, audio_pref_idx)
                vp_g = v.index_select(2, audio_pref_idx)
                rp = _sdpa_with_lse(aq_sub, kp_g, vp_g, scale)
                del kp_g, vp_g
                if rp is not None:
                    oP, lseP = rp
                    pP = torch.exp((lseP - alse_sub).clamp(max=0.0)).unsqueeze(-1)
                    dP = (float(audio_pref_scale) - 1.0) * pP
                    anum = anum + dP * oP.float()
                    aden = aden + dP
                    del oP, lseP, pP, dP
            out[:, :, aq0:aq1] = (anum / aden.clamp_min(1e-4)).to(out.dtype)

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
    unified_split_av: bool = False,
    early_block_indices: Sequence[int] = DEFAULT_EARLY_BLOCK_INDICES,
    late_block_indices: Sequence[int] = DEFAULT_LATE_BLOCK_INDICES,
    ref2v_bal_early: float = DEFAULT_V210_R2V_EARLY,
    ref2v_bal_mid: float = DEFAULT_V210_R2V_MID,
    ref2v_bal_late: float = DEFAULT_V210_R2V_LATE,
    char_bal: float = DEFAULT_V210_CHAR_BAL,
    tail_scale_early: float = DEFAULT_V210_TAIL_EARLY,
    tail_scale_mid: float = DEFAULT_V210_TAIL_MID,
    tail_scale_late: float = DEFAULT_V210_TAIL_LATE,
    tail_vc_beta: float = DEFAULT_V210_TAIL_VC_BETA,
    tail_vc_tau: float = DEFAULT_V210_TAIL_VC_TAU,
    ref2a_bal: float = DEFAULT_V210_REF2A_BAL,
    audio_pref_scale: float = DEFAULT_V210_AUDIO_PREF_SCALE,
) -> Any:
    """Attach (or clear when disabled) FastStream-safe Deep Split-Anchor Joint-AV attention sink."""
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

    # When unified_split_av=True, this override subsumes blocks 31-47 cleanly (avoiding double reweighting).
    if enabled and unified_split_av:
        while is_anchor_lighting_override(prev_ov):
            prev_ov = getattr(prev_ov, "_minimax_prev_override", None)

    try:
        from comfy.patcher_extension import WrappersMP
        dm_key = WrappersMP.DIFFUSION_MODEL
    except ImportError:
        dm_key = "diffusion_model"
    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(dm_key, "minimax_h3_midblock_attn_reset")

    if not enabled or prefix_steps <= 0 or (
        not unified_split_av
        and abs(float(balance) - 1.0) < 1e-4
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

    mid_set = set(int(b) for b in block_indices)
    early_set = set(int(b) for b in early_block_indices) if unified_split_av else set()
    late_set = set(int(b) for b in late_block_indices) if unified_split_av else set()
    active_blocks = early_set | mid_set | late_set

    call_state: Dict[str, Any] = {"block_idx": 0}
    block_cache: Dict[int, torch.Tensor] = {}
    active_key = "minimax_h3_ref_lighting_active"
    lse_disabled: Dict[str, Any] = {"flag": False}
    p_steps = int(prefix_steps)
    p_bal = float(balance)
    p_tscale = float(tail_scale)
    p_atscale = float(audio_tail_scale)
    p_tsteps = max(0, int(tail_steps))
    p_guard = max(1, int(seam_guard_steps))
    use_fast_bal = (not unified_split_av) and (abs(p_tscale - 1.0) < 1e-4) and (abs(p_atscale - 1.0) < 1e-4)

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
        layout = t_opts.get("minimax_h3_layout")
        if explicit_b is not None:
            b_idx = int(explicit_b)
        else:
            seq_ok = (
                layout is not None
                and hasattr(layout, "segments")
                and hasattr(layout, "signature")
                and q.ndim == 4
            )
            if seq_ok:
                seq_len_q = int(q.shape[2])
                layout_len = getattr(layout, "seq_len", None)
                if layout_len is not None and seq_len_q != int(layout_len):
                    seq_ok = False
                else:
                    v_seg = next((s for s in layout.segments if s[2] == "video"), None)
                    if v_seg is None or int(v_seg[1]) > seq_len_q:
                        seq_ok = False
            if not seq_ok:
                return _fallback(
                    func, q, k, v, heads,
                    b_idx=None,
                    mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                    transformer_options=transformer_options, **kw,
                )
            b_idx = int(call_state.get("block_idx", 0))
            call_state["block_idx"] = b_idx + 1

        if (
            b_idx not in active_blocks
            or not skip_reshape
            or mask is not None
            or q.ndim != 4
            or int(q.shape[0]) != 1
            or not t_opts.get(active_key, False)
            or lse_disabled.get("flag", False)
        ):
            return _fallback(
                func, q, k, v, heads,
                b_idx=b_idx,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        if layout is None or not hasattr(layout, "segments") or not hasattr(layout, "signature"):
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
        va, vb, _ = video_seg
        frame_tokens = (vb - va) // latent_t
        if frame_tokens <= 0:
            return _fallback(
                func, q, k, v, heads,
                b_idx=b_idx,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        device, dtype = q.device, q.dtype
        capstone_appended = bool(t_opts.get("minimax_h3_capstone_appended", False))
        gen_end_step = latent_t - 1 if (capstone_appended and latent_t > p_steps + p_guard + 1) else latent_t
        q_range = (va + (p_steps + p_guard) * frame_tokens, va + gen_end_step * frame_tokens)
        if q_range[1] <= q_range[0]:
            return _fallback(
                func, q, k, v, heads,
                b_idx=b_idx,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        _, h_all, s_len, hd = q.shape
        n_chunks = resolve_head_chunks(t_opts, h_all, s_len)
        sizes = [h_all // n_chunks + (1 if i < h_all % n_chunks else 0) for i in range(n_chunks)]
        out_hnd = None
        fallback_needed = False

        with pause_malloc_graph():
            if unified_split_av:
                char_i, r2v_i, r2a_i = split_ref_and_audio_segments(layout, frame_tokens, device)
                if r2v_i is None and char_i is None and r2a_i is None:
                    fallback_needed = True
                else:
                    is_early = b_idx in early_set
                    is_late = b_idx in late_set
                    tail_n = min(2, p_steps)
                    ci_tail = torch.arange(va + (p_steps - tail_n) * frame_tokens, va + p_steps * frame_tokens, device=device, dtype=torch.long)
                    ci_clean = torch.arange(va, va + (p_steps - tail_n) * frame_tokens, device=device, dtype=torch.long)

                    ki_role = r2v_i if (r2v_i is not None and r2v_i.numel() > 0) else char_i
                    roles_bal = None
                    if ki_role is not None and p_steps >= 3:
                        cached = block_cache.get(b_idx)
                        if cached is None or cached.device != device or int(cached.shape[1]) != h_all:
                            cached = _classify_head_forcing_balances(
                                q, k, v, ki_role, ci_tail, ci_clean, q_range,
                                anchor_bal=2.0, memory_bal=1.5, local_bal=1.0,
                            )
                            block_cache[b_idx] = cached
                        roles_bal = cached

                    base_r2v = ref2v_bal_early if is_early else (ref2v_bal_late if is_late else ref2v_bal_mid)
                    base_ts = tail_scale_early if is_early else (tail_scale_late if is_late else tail_scale_mid)
                    if roles_bal is not None:
                        is_anc = roles_bal > 1.75
                        is_mem = (roles_bal > 1.25) & (~is_anc)
                        r2v_b_h = torch.where(
                            is_anc, torch.full_like(roles_bal, base_r2v * 1.25),
                            torch.where(is_mem, torch.full_like(roles_bal, base_r2v), torch.full_like(roles_bal, 1.06)),
                        )
                        ts_h = torch.where(
                            is_anc, torch.full_like(roles_bal, base_ts),
                            torch.where(is_mem, torch.full_like(roles_bal, 0.5 * (1.0 + base_ts)), torch.full_like(roles_bal, 1.0)),
                        )
                    else:
                        r2v_b_h = torch.full((1, h_all, 1, 1), base_r2v, device=device, dtype=torch.float32)
                        ts_h = torch.full((1, h_all, 1, 1), base_ts, device=device, dtype=torch.float32)

                    a_q_range = None
                    a_pref_idx = None
                    if (
                        not is_early
                        and r2a_i is not None
                        and r2a_i.numel() > 0
                        and (abs(float(ref2a_bal) - 1.0) >= 1e-3 or abs(float(audio_pref_scale) - 1.0) >= 1e-3)
                    ):
                        aud_seg = next((s for s in layout.segments if s[2] == "audio"), None)
                        if aud_seg is not None:
                            aa, ab, _ = aud_seg
                            a_len = ab - aa
                            a_pref = int(round(a_len * (p_steps / float(latent_t))))
                            a_guard = max(2, int(round(a_len * (p_guard / float(latent_t)))))
                            if a_pref >= 4 and a_pref + a_guard < a_len:
                                a_q_range = (aa + a_pref + a_guard, ab)
                                a_pref_idx = torch.arange(aa, aa + a_pref, device=device, dtype=torch.long)

                    do_tvc = (not is_early) and float(tail_vc_beta) > 0.0 and r2v_i is not None and r2v_i.numel() > 0
                    tail_kv_all = None
                    if do_tvc and ci_tail.numel() > 0:
                        tail_kv_all = cleanse_tail_kv_soft_on_manifold(
                            k, v, r2v_i, ci_tail, tau=tail_vc_tau, beta=tail_vc_beta
                        )
                    if n_chunks > 1:
                        out_hnd = torch.empty((1, h_all, s_len, hd), dtype=dtype, device=device)
                    hs = 0
                    for sz in sizes:
                        he = hs + sz
                        pre_kv = None
                        if tail_kv_all is not None:
                            pre_kv = tail_kv_all if n_chunks == 1 else (tail_kv_all[0][:, hs:he], tail_kv_all[1][:, hs:he])
                        o_g = _split_av_rebalance_group(
                            q[:, hs:he], k[:, hs:he], v[:, hs:he],
                            r2v_i=r2v_i, char_i=char_i, ci_tail=ci_tail,
                            r2v_bal_h=r2v_b_h[:, hs:he], tail_scale_h=ts_h[:, hs:he],
                            char_bal=char_bal, q_range=q_range, frame_tokens=frame_tokens,
                            do_tail_vc=do_tvc, tail_vc_beta=tail_vc_beta, tail_vc_tau=tail_vc_tau,
                            audio_q_range=a_q_range, r2a_i=r2a_i, audio_pref_idx=a_pref_idx,
                            ref2a_bal=ref2a_bal, audio_pref_scale=audio_pref_scale,
                            precomputed_tail_kv=pre_kv,
                        )
                        if o_g is None:
                            lse_disabled["flag"] = True
                            fallback_needed = True
                            break
                        if n_chunks == 1:
                            out_hnd = o_g if o_g.dtype == dtype else o_g.to(dtype)
                        else:
                            out_hnd[:, hs:he] = o_g.to(dtype)
                        del o_g
                        hs = he
                    del tail_kv_all
            else:
                # Legacy v2.9.0 path (preserved for unit tests & explicit mid-block only calls)
                sink_conds = t_opts.get("minimax_h3_sink_cond_indices")
                ki = _collect_ref_and_sink_indices(layout, sink_conds, device=device)
                if ki is None or ki.numel() == 0:
                    fallback_needed = True
                else:
                    dc_retain = 1.0 if _has_root_sink_anchor(layout, sink_conds) else 0.0
                    ci = torch.arange(va, va + p_steps * frame_tokens, device=device, dtype=torch.long)
                    if n_chunks > 1:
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
                                lse_disabled["flag"] = True
                                fallback_needed = True
                                break
                            if n_chunks == 1:
                                out_hnd = o_g if o_g.dtype == dtype else o_g.to(dtype)
                            else:
                                out_hnd[:, hs:he] = o_g.to(dtype)
                            del o_g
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
                                    c_segs = [
                                        torch.arange(s[0], s[1], device=device, dtype=torch.long)
                                        for s in layout.segments if s[2] in ("ref_audio", "cond_audio")
                                    ]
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
                                lse_disabled["flag"] = True
                                fallback_needed = True
                                break
                            if n_chunks == 1:
                                out_hnd = o_g if o_g.dtype == dtype else o_g.to(dtype)
                            else:
                                out_hnd[:, hs:he] = o_g.to(dtype)
                            del o_g
                            hs = he

        if fallback_needed or out_hnd is None:
            return _fallback(
                func, q, k, v, heads,
                b_idx=b_idx,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        if skip_output_reshape:
            return out_hnd
        return out_hnd.transpose(1, 2).reshape(1, s_len, h_all * hd)

    def _passthrough_pred(q, k, v, heads, kwargs):
        t_opts = kwargs.get("transformer_options")
        t_opts = t_opts if isinstance(t_opts, dict) else {}
        explicit_b = t_opts.get("block_index", None)
        if explicit_b is not None:
            b_idx = int(explicit_b)
            seq_ok = True
        else:
            layout = t_opts.get("minimax_h3_layout")
            seq_ok = (
                layout is not None
                and hasattr(layout, "segments")
                and hasattr(layout, "signature")
                and q.ndim == 4
            )
            if seq_ok:
                seq_len_q = int(q.shape[2])
                layout_len = getattr(layout, "seq_len", None)
                if layout_len is not None and seq_len_q != int(layout_len):
                    seq_ok = False
                else:
                    v_seg = next((s for s in layout.segments if s[2] == "video"), None)
                    if v_seg is None or int(v_seg[1]) > seq_len_q:
                        seq_ok = False
            b_idx = int(call_state.get("block_idx", 0)) if seq_ok else None
        is_pt = (
            b_idx is None
            or b_idx not in active_blocks
            or not kwargs.get("skip_reshape", False)
            or kwargs.get("mask", None) is not None
            or q.ndim != 4
            or int(q.shape[0]) != 1
            or not t_opts.get(active_key, False)
            or lse_disabled.get("flag", False)
        )
        if is_pt and explicit_b is None and seq_ok:
            call_state["block_idx"] = b_idx + 1
        return is_pt, b_idx

    _override._minimax_h3_midblock_override = True
    _override._minimax_h3_lighting_override = True
    _override._minimax_prev_override = prev_ov
    attach_override_compat_attrs(
        _override,
        prev_ov,
        block_prefs=block_prefs,
        passthrough_predicate=_passthrough_pred,
    )

    def _reset_wrapper(executor, *args, **kwargs):
        call_state["block_idx"] = 0
        return executor(*args, **kwargs)

    topts["optimized_attention_override"] = _override
    cloned.model_options["transformer_options"] = topts
    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(dm_key, "minimax_h3_midblock_attn_reset", _reset_wrapper)
    logger.info(
        "[MidBlock-AttnSink] attached (%s) on %d blocks (r2v=%.2f/%.2f/%.2f, tail_vc=%.2f, r2a=%.2f)",
        "v2.10-SplitAV" if unified_split_av else "legacy",
        len(active_blocks), ref2v_bal_early, ref2v_bal_mid, ref2v_bal_late,
        tail_vc_beta if unified_split_av else 0.0, ref2a_bal if unified_split_av else 1.0,
    )
    return cloned
