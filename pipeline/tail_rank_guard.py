"""21D Tail-vs-Top6 Effective-Rank, Border HF, and Firefly Outlier Guards (v2.12).

Addresses three residual long-chain 21D manifold distortions uncovered by the
forensic audit across ``Prod_v210r2_TH50``, ``Prod_v210r2_3minTail``,
``Prod_v210r2_OneTake_60s``, and ``Prod_v210_Pullback``:

1. ``apply_tail_rank_guard_21d`` (Top-6-Anchored Tail Eigenvalue Cap):
   - In Talking Head (S10-S36), ``top6_r`` stays ~1.00 while ``tail15_r`` inflates
     ``+11% .. +30.5%`` (``pr21`` 1.00 -> 1.20, ``W_lam_max`` 2.15 -> 3.37).
   - In One-Take (S08-S12), ``top6_r`` is 0.61-0.85 while ``tail15_r`` explodes
     ``+30% .. +73.3%`` (``W_lam_max`` 5.06 -> 8.33) because median-eigenvalue
     normalization inflates WITH the tail!
   - Projects strictly onto the root 21D covariance eigenbasis, keeps ``top6``
     (macro pose/identity/scene layout) 100% untouched, and softly caps ONLY
     excess ``tail15`` eigenvalue inflation relative to the ``top6`` scale (when
     ``scale_invariant=True``) or absolute root variance (when ``False``).

2. ``apply_border_hf_clamp_21d`` (2-Pixel Latent Border HF Clamp):
   - Causal/padded 3D convolutions inflate outer 2-pixel border HF energy
     (``bdr21`` +5%..+8% on pullbacks & late chains). Gently damps excess border
     3x3 HF energy back toward ``root_border_ratio`` without touching the interior.

3. ``apply_firefly_soft_clamp_21d`` (Smooth Huber/Tanh Outlier Suppressor):
   - Rare heavy-tail 21D HF spikes (``> 4.5 * local_rms``) amplify nonlinearly
     through H3's Video VAE and feed back into child segments. Applies a C1-smooth
     tanh soft-cap strictly above threshold, leaving 99.9% of latents bit-exact.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .subspace_ops import Root21DCache, get_subspace_ops, smooth_local_energy, split_hf_3x3
except (ImportError, ValueError):
    from pipeline.subspace_ops import Root21DCache, get_subspace_ops, smooth_local_energy, split_hf_3x3

DEFAULT_TAIL_RANK_KEEP_TOP_K = 6
DEFAULT_TAIL_RANK_TOL = 1.10
DEFAULT_TAIL_RANK_STRENGTH = 0.65
DEFAULT_TAIL_RANK_MIN_GAIN = 0.68
DEFAULT_BORDER_HF_TOL = 1.04
DEFAULT_BORDER_HF_STRENGTH = 0.60
DEFAULT_BORDER_HF_MIN_GAIN = 0.72
DEFAULT_FIREFLY_SIGMA = 4.5


def apply_tail_rank_guard_21d(
    body: torch.Tensor,
    r_clean: torch.Tensor,
    keep_top_k: int = DEFAULT_TAIL_RANK_KEEP_TOP_K,
    tol: float = DEFAULT_TAIL_RANK_TOL,
    strength: float = DEFAULT_TAIL_RANK_STRENGTH,
    min_gain: float = DEFAULT_TAIL_RANK_MIN_GAIN,
    scale_invariant: bool = False,
    root_cache: Optional[Root21DCache] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Return strictly 21D delta ``d24`` capping inflated ``tail(21-K)`` eigenvalues.

    ``top-K`` macro directions are guaranteed untouched (exact gain = 1.0).
    In ``scale_invariant=True`` mode (One-Take moving camera), tail ratios are
    normalized by the median of the ``top-K`` ratios so changing scene texture
    contrast yields zero false damping while ``tail/top > tol`` is cleanly capped.
    """
    zero = torch.zeros_like(body)
    s_base = float(strength or 0.0)
    k = max(1, min(18, int(keep_top_k)))
    if s_base <= 0.0 or body.ndim != 5 or int(body.shape[3]) < 4 or int(body.shape[4]) < 4:
        return zero, {"tail_rank_applied": False}

    dev = body.device
    _, b21, _, _ = get_subspace_ops(dev)
    h, w = int(body.shape[3]), int(body.shape[4])
    use_cache = root_cache is not None and root_cache.shape_hw == (h, w)

    if use_cache:
        ev_r, q_r, _, _ = root_cache.cov_r_full(dev)
    else:
        r21 = torch.einsum("bdthw,dk->bkthw", r_clean.to(device=dev, dtype=torch.float32), b21)
        rf = r21[0].permute(1, 2, 3, 0).reshape(-1, 21)
        rf = rf - rf.mean(0, keepdim=True)
        cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1) + 1e-5 * torch.eye(21, device=dev, dtype=torch.float32)
        ev_all, q_all = torch.linalg.eigh(cov_r)
        order = torch.argsort(ev_all, descending=True)
        ev_r = ev_all[order].clamp_min(1e-6)
        q_r = q_all[:, order]

    x21 = torch.einsum("bdthw,dk->bkthw", body.float(), b21)
    t_b = int(x21.shape[2])
    xf = x21[0].permute(1, 2, 3, 0).reshape(-1, 21)
    xf_c = xf - xf.mean(0, keepdim=True)

    # Project directly into root descending eigenbasis (zero matrix inversion!)
    proj = xf_c @ q_r  # [N, 21]
    var_x = proj.square().mean(dim=0).clamp_min(1e-6)  # [21]
    ratios = var_x / ev_r.clamp_min(1e-6)

    if scale_invariant:
        # Robust anchor from top-K macro modes so moving-camera scene contrast changes never fool us
        top_scale = ratios[:k].median().clamp(0.05, 25.0)
    else:
        top_scale = torch.tensor(1.0, device=dev, dtype=torch.float32)

    # v2.13 Generalized Partial-CORAL projected strictly onto tail(21-K) subspace:
    # catches BOTH diagonal variance inflation AND off-diagonal rotational coupling
    # between macro modes (e.g. #2) and tail modes (e.g. #12/#18/#20) that created
    # wlam_max=7.03 on One-Take S10, while keeping top-K & 3D-RGB 100% untouched!
    if use_cache:
        _, _, cr_s, cr_is = root_cache.cov_r_full(dev)
    else:
        ev_c = ev_r.clamp_min(1e-6)
        cr_s = (q_r * ev_c.sqrt().unsqueeze(0)) @ q_r.T
        cr_is = (q_r * ev_c.rsqrt().unsqueeze(0)) @ q_r.T

    cov_x = (xf_c.T @ xf_c) / max(1, xf_c.shape[0] - 1) + 1e-5 * torch.eye(21, device=dev, dtype=torch.float32)
    m_mat = cr_is @ cov_x @ cr_is
    lam, q_m = torch.linalg.eigh(0.5 * (m_mat + m_mat.T))
    lam = lam.clamp_min(1e-6)
    rel_lam = lam / top_scale
    tail_max = float(rel_lam.max().item())
    if tail_max <= float(tol):
        return zero, {
            "tail_rank_applied": False,
            "tr_tail_mx": round(tail_max, 3),
            "tr_top_sc": round(float(top_scale.item()), 3),
        }

    # Strictly one-sided damping on generalized eigenvalues > tol
    g_raw = (rel_lam.clamp(max=float(tol)) / rel_lam).sqrt().clamp(float(min_gain), 1.0)
    gain_l = 1.0 + min(1.0, s_base) * (g_raw - 1.0)
    a_mat = cr_s @ ((q_m * gain_l.unsqueeze(0)) @ q_m.T) @ cr_is
    d_full_21 = xf_c @ (a_mat.T - torch.eye(21, device=dev, dtype=torch.float32))

    # Project delta strictly onto tail(21-K) subspace (zero top-K macro pose/framing change!)
    q_tail = q_r[:, k:]
    d_proj_tail = (d_full_21 @ q_tail) @ q_tail.T
    dx21 = d_proj_tail.reshape(t_b, h, w, 21).permute(3, 0, 1, 2).unsqueeze(0)
    d24 = torch.einsum("bkthw,dk->bdthw", dx21, b21)
    if not bool(torch.isfinite(d24).all()):
        return zero, {"tail_rank_applied": False, "reason": "nonfinite"}

    return d24, {
        "tail_rank_applied": True,
        "tr_tail_mx": round(tail_max, 3),
        "tr_tail_mean": round(float(rel_lam[k:].mean().item()), 3),
        "tr_top_sc": round(float(top_scale.item()), 3),
        "tr_min_g": round(float(gain_l.min().item()), 4),
    }


def apply_border_hf_clamp_21d(
    body: torch.Tensor,
    r_clean: torch.Tensor,
    border_px: int = 2,
    tol: float = DEFAULT_BORDER_HF_TOL,
    strength: float = DEFAULT_BORDER_HF_STRENGTH,
    min_gain: float = DEFAULT_BORDER_HF_MIN_GAIN,
    root_cache: Optional[Root21DCache] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Damp excess 2-pixel border 3x3 HF energy strictly in 21D (interior untouched)."""
    zero = torch.zeros_like(body)
    s_base = float(strength or 0.0)
    bp = max(1, int(border_px))
    h, w = int(body.shape[3]), int(body.shape[4])
    if s_base <= 0.0 or body.ndim != 5 or h < bp * 4 or w < bp * 4:
        return zero, {"bdr_hf_applied": False}

    dev = body.device
    _, b21, _, _ = get_subspace_ops(dev)
    use_cache = root_cache is not None and root_cache.shape_hw == (h, w)
    bmask = torch.zeros((h, w), device=dev, dtype=torch.bool)
    bmask[:bp, :] = True
    bmask[-bp:, :] = True
    bmask[:, :bp] = True
    bmask[:, -bp:] = True

    def _ratio(hf21: torch.Tensor) -> float:
        eb = float(hf21[..., bmask].square().mean().sqrt().item())
        ei = float(hf21[..., ~bmask].square().mean().sqrt().clamp_min(1e-6).item())
        return eb / ei

    r_hf = root_cache.r_hf_21(dev) if use_cache else split_hf_3x3(torch.einsum("bdthw,dk->bkthw", r_clean.to(device=dev, dtype=torch.float32), b21))
    r_rat = _ratio(r_hf)
    x_hf = split_hf_3x3(torch.einsum("bdthw,dk->bkthw", body.float(), b21))
    b_rat = _ratio(x_hf)
    if r_rat <= 1e-6 or b_rat <= r_rat * float(tol):
        return zero, {"bdr_hf_applied": False, "bdr_b_rat": round(b_rat, 3), "bdr_r_rat": round(r_rat, 3)}

    g_raw = max(float(min_gain), (r_rat * float(tol)) / max(b_rat, 1e-6))
    g_eff = 1.0 + min(1.0, s_base) * (g_raw - 1.0)
    # Soft 1-pixel cosine fade inward across the border band
    w_map = torch.zeros((h, w), device=dev, dtype=torch.float32)
    w_map[bmask] = 1.0
    if bp >= 2:
        inner = torch.zeros((h, w), device=dev, dtype=torch.bool)
        inner[bp - 1 : h - bp + 1, bp - 1 : w - bp + 1] = True
        w_map[bmask & inner] = 0.55

    dz21 = (g_eff - 1.0) * x_hf * w_map.view(1, 1, 1, h, w)
    d24 = torch.einsum("bkthw,dk->bdthw", dz21, b21)
    return d24, {
        "bdr_hf_applied": True,
        "bdr_g": round(g_eff, 4),
        "bdr_b_rat": round(b_rat, 3),
        "bdr_r_rat": round(r_rat, 3),
    }


def apply_firefly_soft_clamp_21d(
    body: torch.Tensor,
    sigma_mult: float = DEFAULT_FIREFLY_SIGMA,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """C1-smooth tanh soft-cap on extreme (>4.5x local RMS) 21D HF outlier spikes."""
    zero = torch.zeros_like(body)
    if body.ndim != 5 or int(body.shape[3]) < 6 or int(body.shape[4]) < 6 or float(sigma_mult) <= 0.0:
        return zero, {"firefly_applied": False}
    dev = body.device
    _, b21, _, _ = get_subspace_ops(dev)
    x21 = torch.einsum("bdthw,dk->bkthw", body.float(), b21)
    x_hf = split_hf_3x3(x21)
    loc_rms = smooth_local_energy(x_hf, k=5).clamp_min(1e-3)
    thresh = float(sigma_mult) * loc_rms
    abs_hf = x_hf.abs()
    over = abs_hf > thresh
    if not bool(over.any()):
        return zero, {"firefly_applied": False}
    # Soft tanh knee with headroom = 1.5 * loc_rms
    head = (1.5 * loc_rms).clamp_min(1e-3)
    excess = (abs_hf - thresh).clamp_min(0.0)
    capped = torch.where(over, thresh + head * torch.tanh(excess / head), abs_hf)
    dz21 = (x_hf.sign() * capped) - x_hf
    n_frac = float(over.float().mean().item())
    d24 = torch.einsum("bkthw,dk->bdthw", dz21, b21)
    return d24, {
        "firefly_applied": True,
        "firefly_frac": round(n_frac, 6),
        "firefly_rms": round(float(d24.square().mean().sqrt().item()), 5),
    }
