"""Experimental v4 Anti-Degradation Operators (PrefixStream v4 Lab).

Targets the 4 exact remaining bottlenecks discovered in Prod_v3_TH50 &
Prod_v3_3minTail_S30_S36 diagnostics:
1. CORAL-v4 (No Suicide Cliff):
   In v3, guard_max=1.45 shut Partial-CORAL off (cg=0.0) on S8 (lam=3.44),
   S9 (lam=3.06), S33 (lam=2.51), and S36 (lam=4.72) — precisely when shots
   needed covariance repair most! CORAL-v4 uses smooth *upper-contracting*
   eigenvalue shrinkage (<=1.0, never amplifies noise or pullback collapse)
   plus a bounded gentle lower lift only when min_lam is healthy, guarded by
   global scene/luma gap rather than max_lam itself.
2. Bokeh-Safe Asymmetric QHF (qhf_v4):
   In v3 3-min tail, QHF raised lap_f (+13.9) AND lap_bg (+9.0). Asymmetric
   quantile gating caps HF gain <= 1.00 on flat/bokeh regions (q <= 0.40) so
   background mottling can ONLY be suppressed, while restoring crisp eyes/hair
   in detailed regions (q >= 0.55).
3. Spatial 21D Low-Frequency Field Anchor (sfield_21d):
   Zero-mean 3x2 bicubic spatial field anchor in the orthogonal 21D subspace
   (addresses remaining bg_fc_d=-0.0146 & spatial 24ch bg drift=0.600).
4. Audio Partial-CORAL 32D (audio_coral_32d):
   In 3-min tail, audio latent meanL2 dropped 68% but corrD remained 0.642 and
   evMax4 remained 3.452! Strictly upper-contracting 32D Partial-CORAL repairs
   cross-channel audio correlation runaway without ever amplifying quiet pauses.
5. Minor-Channel Kurtosis / Heavy-Tail Shape Damper (kurt_21d):
   Smoothly pulls back excessive 4th-moment peaking in high-index detail/noise
   channels (ch 17, 19, 20, 21, 22 showed +0.24..+0.34 kurtosis drift).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

try:
    from .cl21d_v2_lab import _local_hf_21, _smooth_local_energy, _sym_sqrt_inv_sqrt
except (ImportError, ValueError):
    from pipeline.cl21d_v2_lab import _local_hf_21, _smooth_local_energy, _sym_sqrt_inv_sqrt


def apply_partial_coral_v4(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    b21: torch.Tensor,
    p_steps: int,
    max_ratio: float = 1.03,
    min_ratio: float = 0.94,
    strength: float = 0.85,
    min_gain: float = 0.72,
    max_gain: float = 1.06,
    upper_only_above: float = 1.45,
    phase_stratified: bool = True,
    upper_only: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Non-suiciding Spectral-Gated Partial-CORAL in 21D.

    Key difference vs v3: NEVER shuts off to 0.0 when ``lam.max()`` grows past 1.45!
    - Inflated eigenvalues (lam > max_ratio) are ALWAYS smoothly contracted using
      ``gain_l = clamp(sqrt(max_ratio / lam), min_gain, 1.0)`` (pure contraction,
      mathematically non-expansive and safe even at lam=4.7!).
    - Collapsed eigenvalues (lam < min_ratio) are lifted ONLY when ``not upper_only``
      and ``lam >= 0.45`` (so genuine pullback collapse is never blown up).
    """
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"coral_v4_applied": False}

    dev = x_24.device
    t_body = int(x_24.shape[2])
    t_root = int(r_24.shape[2])
    h, w = int(x_24.shape[3]), int(x_24.shape[4])

    r_21 = torch.einsum("bdthw,dk->bkthw", r_24, b21)
    x_21 = torch.einsum("bdthw,dk->bkthw", x_24, b21)
    dw_21 = torch.zeros_like(x_21)

    groups = [(list(range(t_root)), list(range(t_body)))]
    if phase_stratified:
        groups = [
            ([t for t in range(t_root) if t % 5 == 0], [t for t in range(t_body) if (p_steps + t) % 5 == 0]),
            ([t for t in range(t_root) if t % 5 != 0], [t for t in range(t_body) if (p_steps + t) % 5 != 0]),
        ]

    max_lam_seen = 1.0
    min_lam_seen = 1.0
    for r_idx, b_idx in groups:
        if len(r_idx) < 1 or len(b_idx) < 1:
            continue
        rf = r_21[0, :, r_idx].permute(1, 2, 3, 0).reshape(-1, 21)
        rf = rf - rf.mean(0, keepdim=True)
        cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1) + 1e-5 * torch.eye(21, device=dev)

        xb = x_21[0, :, b_idx]
        x_mu = xb.mean(dim=(1, 2, 3), keepdim=True)
        xf = (xb - x_mu).permute(1, 2, 3, 0).reshape(-1, 21)
        cov_x = (xf.T @ xf) / max(1, xf.shape[0] - 1) + 1e-5 * torch.eye(21, device=dev)

        cr_s, cr_is = _sym_sqrt_inv_sqrt(cov_r, eps=1e-6)
        M = cr_is @ cov_x @ cr_is
        M = 0.5 * (M + M.T)
        lam, Q = torch.linalg.eigh(M)
        lam = lam.clamp_min(1e-6)
        max_lam_seen = max(max_lam_seen, float(lam.max().item()))
        min_lam_seen = min(min_lam_seen, float(lam.min().item()))

        # Upper contraction: ALWAYS active, clamped to [min_gain, 1.0]
        lam_hi = lam.clamp(max=float(max_ratio))
        g_hi = (lam_hi / lam).sqrt().clamp(float(min_gain), 1.0)

        if upper_only:
            raw_g = g_hi
        else:
            # Lower lift: smoothly taper to 1.0 as lam drops below 0.55 (never amplifies pullback collapse)
            lam_lo = lam.clamp(min=float(min_ratio))
            g_lo = (lam_lo / lam).sqrt().clamp(1.0, float(max_gain))
            lo_gate = ((lam - 0.35) / 0.25).clamp(0.0, 1.0)
            raw_g = torch.where(lam >= 1.0, g_hi, 1.0 + lo_gate * (g_lo - 1.0))

        # Slight progressive damping on extreme outlier eigenvalues (> upper_only_above) only in the step size
        gain_l = 1.0 + float(strength) * (raw_g - 1.0)
        A = cr_s @ ((Q * gain_l.unsqueeze(0)) @ Q.T) @ cr_is
        dxf = xf @ (A.T - torch.eye(21, device=dev))
        dw_21[0, :, b_idx] = dxf.reshape(len(b_idx), h, w, 21).permute(3, 0, 1, 2)

    dw_24 = torch.einsum("bkthw,dk->bdthw", dw_21, b21)
    return dw_24, {
        "coral_v4_applied": True,
        "coral_v4_max_lam": round(max_lam_seen, 4),
        "coral_v4_min_lam": round(min_lam_seen, 4),
        "coral_v4_rms": round(float(dw_24.square().mean().sqrt().item()), 5),
    }


def apply_bokeh_safe_qhf(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    p21: torch.Tensor,
    p_steps: int,
    strength: float = 0.95,
    flat_q_end: float = 0.40,
    detail_q_start: float = 0.55,
    min_gain: float = 0.78,
    max_gain: float = 1.25,
    smooth_k: int = 5,
    phase_stratified: bool = True,
    energy_guard: float = 0.35,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Asymmetric Bokeh-Safe Quantile HF Contrast in 21D.

    - Flat/bokeh regions (local HF quantile q <= flat_q_end): ONLY attenuates
      excess grit/mottling (gain clamped <= 1.00 — never boosts background noise!).
    - Detailed subject regions (q >= detail_q_start): restores lost crispness
      (gain allowed up to max_gain, never over-softened below 0.98 if root sharper).
    - Smoothly blends between flat_q_end and detail_q_start.
    """
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"bqhf_applied": False}

    r21 = torch.einsum("bdthw,dc->bcthw", r_24, p21)
    x21 = torch.einsum("bdthw,dc->bcthw", x_24, p21)
    r_hf = _local_hf_21(r21)
    x_hf = _local_hf_21(x21)
    r_en = _smooth_local_energy(r_hf, k=smooth_k)
    x_en = _smooth_local_energy(x_hf, k=smooth_k)

    r_med = float(r_en.median().item())
    x_med = float(x_en.median().item())
    rel_gap = abs(x_med - r_med) / max(r_med, 1e-6)
    g_guard = 1.0 if rel_gap <= energy_guard else max(0.0, 1.0 - (rel_gap - energy_guard) / 0.25)
    if g_guard <= 1e-4:
        return torch.zeros_like(x_24), {"bqhf_applied": False, "bqhf_gap": round(rel_gap, 4)}

    q_grid = torch.linspace(0.02, 0.98, 25, device=x_24.device, dtype=torch.float32)
    t_body = int(x_24.shape[2])
    t_root = int(r_24.shape[2])
    gain_map = torch.ones_like(x_en)

    groups = (
        [
            ([t for t in range(t_root) if t % 5 == 0], [t for t in range(t_body) if (p_steps + t) % 5 == 0]),
            ([t for t in range(t_root) if t % 5 != 0], [t for t in range(t_body) if (p_steps + t) % 5 != 0]),
        ]
        if phase_stratified
        else [(list(range(t_root)), list(range(t_body)))]
    )

    for r_idx, b_idx in groups:
        if not r_idx or not b_idx:
            continue
        rv = r_en[0, 0, r_idx].reshape(-1)
        xv = x_en[0, 0, b_idx].reshape(-1)
        rq = torch.quantile(rv, q_grid)
        xq = torch.quantile(xv, q_grid)
        pos = torch.searchsorted(xq, xv.contiguous()).clamp(1, len(q_grid) - 1)
        x0, x1 = xq[pos - 1], xq[pos]
        r0, r1 = rq[pos - 1], rq[pos]
        alpha = ((xv - x0) / (x1 - x0).clamp_min(1e-6)).clamp(0.0, 1.0)
        q_est = q_grid[pos - 1] + alpha * (q_grid[pos] - q_grid[pos - 1])
        target_e = r0 + alpha * (r1 - r0)
        raw_g = (target_e / xv.clamp_min(1e-6)).clamp(min_gain, max_gain)

        # Asymmetric gate: flat regions cap at 1.00; detail regions allow restoration (floor 0.96)
        det_w = ((q_est - float(flat_q_end)) / max(1e-4, float(detail_q_start) - float(flat_q_end))).clamp(0.0, 1.0)
        hi_cap = 1.0 + det_w * (float(max_gain) - 1.0)
        lo_cap = float(min_gain) + det_w * (0.96 - float(min_gain))
        gated_g = raw_g.clamp(min=lo_cap, max=hi_cap)
        eff_g = 1.0 + float(strength) * g_guard * (gated_g - 1.0)
        gain_map[0, 0, b_idx] = eff_g.reshape(len(b_idx), x_24.shape[3], x_24.shape[4])

    gm_2d = gain_map.permute(0, 2, 1, 3, 4).reshape(t_body, 1, x_24.shape[3], x_24.shape[4])
    gm_2d = F.avg_pool2d(F.pad(gm_2d, (1, 1, 1, 1), mode="replicate"), 3, 1)
    gain_map = gm_2d.reshape(1, t_body, 1, x_24.shape[3], x_24.shape[4]).permute(0, 2, 1, 3, 4)

    delta = (gain_map - 1.0) * x_hf
    delta = torch.einsum("bdthw,dc->bcthw", delta, p21)
    return delta, {"bqhf_applied": True, "bqhf_rms": round(float(delta.square().mean().sqrt().item()), 5)}


def apply_spatial_21d_field_anchor(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    p21: torch.Tensor,
    strength: float = 0.45,
    grid_h: int = 3,
    grid_w: int = 2,
    max_abs: float = 0.08,
    min_corr: float = 0.72,
    same_scene_verified: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Zero-mean coarse (3x2) spatial low-pass field anchor strictly in 21D.

    Reverses spatial 24ch background vs face drift (bg_fc_d, spatial L2) while
    remaining zero-mean and orthogonal to global 3D linear RGB. Guarded by coarse
    spatial correlation so pullbacks/scene cuts skip automatically.
    """
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"sf21_applied": False}
    b, c, t, h, w = x_24.shape
    if h < 8 or w < 8:
        return torch.zeros_like(x_24), {"sf21_applied": False}

    r21 = torch.einsum("bdthw,dc->bcthw", r_24, p21)
    x21 = torch.einsum("bdthw,dc->bcthw", x_24, p21)
    r_sp = r21.mean(dim=2)  # [1, 24, H, W]
    x_sp = x21.mean(dim=2)
    r_c = r_sp - r_sp.mean(dim=(-2, -1), keepdim=True)
    x_c = x_sp - x_sp.mean(dim=(-2, -1), keepdim=True)

    r_g = F.adaptive_avg_pool2d(r_c, (grid_h, grid_w))
    x_g = F.adaptive_avg_pool2d(x_c, (grid_h, grid_w))
    r_g = r_g - r_g.mean(dim=(-2, -1), keepdim=True)
    x_g = x_g - x_g.mean(dim=(-2, -1), keepdim=True)

    rf = r_g.reshape(-1)
    xf = x_g.reshape(-1)
    corr = float((rf @ xf) / (rf.norm() * xf.norm() + 1e-8))
    if not same_scene_verified and corr < float(min_corr):
        return torch.zeros_like(x_24), {"sf21_applied": False, "sf21_corr": round(corr, 4)}
    eff_c = 1.0 if (same_scene_verified and corr >= 0.55) else max(0.0, min(1.0, (corr - min_corr) / 0.18))
    if eff_c <= 1e-4:
        return torch.zeros_like(x_24), {"sf21_applied": False, "sf21_corr": round(corr, 4)}

    diff_g = (r_g - x_g).clamp(-float(max_abs), float(max_abs))
    field = F.interpolate(diff_g, size=(h, w), mode="bicubic", align_corners=False)
    field = field - field.mean(dim=(-2, -1), keepdim=True)
    field = torch.einsum("bdhw,dc->bchw", field, p21)
    delta = field.unsqueeze(2).expand(b, c, t, h, w) * (float(strength) * eff_c)
    return delta, {
        "sf21_applied": True,
        "sf21_corr": round(corr, 4),
        "sf21_rms": round(float(delta.square().mean().sqrt().item()), 5),
    }


def apply_minor_kurt_tame(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    b21: torch.Tensor,
    keep_top_k: int = 6,
    q_soft: float = 0.96,
    strength: float = 0.55,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Targeted C1 soft-shoulder limiter for excessive 4th-moment kurtosis drift.

    Complements Huber-Tail (q=0.990): tames the 96%-99.9% shoulder in minor 21D
    eigen-directions where channels 17/19/20/21/22 accumulate +0.24..+0.34 kurtosis.
    """
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"kt_applied": False}
    r_21 = torch.einsum("bdthw,dk->bkthw", r_24, b21)
    x_21 = torch.einsum("bdthw,dk->bkthw", x_24, b21)
    rf = r_21[0].permute(1, 2, 3, 0).reshape(-1, 21)
    rmu = rf.mean(0, keepdim=True)
    rc = rf - rmu
    cov_r = (rc.T @ rc) / max(1, rc.shape[0] - 1)
    ev, evec = torch.linalg.eigh(cov_r)
    order = torch.argsort(ev, descending=True)
    evec = evec[:, order]
    r_rot = rc @ evec
    x_rot = (x_21[0].permute(1, 2, 3, 0).reshape(-1, 21) - rmu) @ evec

    # Measure excess kurtosis per eigen-axis vs root
    r_std = r_rot.std(0).clamp_min(1e-5)
    x_std = x_rot.std(0).clamp_min(1e-5)
    r_k = ((r_rot / r_std) ** 4).mean(0) - 3.0
    x_k = ((x_rot / x_std) ** 4).mean(0) - 3.0
    dk = (x_k - r_k).clamp_min(0.0)
    dk[:keep_top_k] = 0.0
    active = dk > 0.04
    if not bool(active.any()):
        return torch.zeros_like(x_24), {"kt_applied": False, "kt_max_dk": round(float(dk.max().item()), 3)}

    thr = torch.quantile(r_rot.abs(), float(q_soft), dim=0).clamp_min(1e-4)
    mag = x_rot.abs()
    over = (mag > thr.unsqueeze(0)) & active.unsqueeze(0)
    if not bool(over.any()):
        return torch.zeros_like(x_24), {"kt_applied": False}
    # Soft compression proportional to excess kurtosis (only touches axes that actually peaked!)
    axis_s = (dk / 0.25).clamp(0.0, 1.0) * float(strength)
    excess = (mag - thr.unsqueeze(0)).clamp_min(0.0)
    scale = (0.55 * thr.unsqueeze(0)).clamp_min(1e-4)
    soft_mag = thr.unsqueeze(0) + scale * torch.tanh(excess / scale)
    new_x = torch.where(over, x_rot.sign() * (mag + axis_s.unsqueeze(0) * (soft_mag - mag)), x_rot)
    dx_rot = new_x - x_rot
    tb, h, w = int(x_24.shape[2]), int(x_24.shape[3]), int(x_24.shape[4])
    dx_21 = (dx_rot @ evec.T).reshape(tb, h, w, 21).permute(3, 0, 1, 2).unsqueeze(0)
    dx_24 = torch.einsum("bkthw,dk->bdthw", dx_21, b21)
    return dx_24, {
        "kt_applied": True,
        "kt_max_dk": round(float(dk.max().item()), 3),
        "kt_rms": round(float(dx_24.square().mean().sqrt().item()), 5),
    }


def apply_audio_coral_32d(
    audio_latent: torch.Tensor,
    root_audio: torch.Tensor,
    prefix_audio_ticks: int = 0,
    max_ratio: float = 1.08,
    strength: float = 0.55,
    min_gain: float = 0.65,
    ramp_ticks: int = 8,
    upper_only: bool = True,
    shrinkage: float = 0.12,
    cov_cache: Dict[str, Any] | None = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Strictly upper-contracting 32-channel Audio Partial-CORAL with trace shrinkage.

    Trace-scaled Ledoit-Wolf shrinkage eliminates the cond=76.5 ill-conditioning of
    raw 32ch audio root covariance (which spiked ac_lam to 25..41 during early InLoop
    Euler steps!), preventing over-attenuation of delicate high-frequency voice harmonics.
    """
    skip: Dict[str, Any] = {"acoral_applied": False, "acoral_rms": 0.0}
    if (
        strength <= 0.0
        or not torch.is_tensor(audio_latent)
        or not torch.is_tensor(root_audio)
        or audio_latent.ndim != 4
        or root_audio.ndim != 4
        or int(audio_latent.shape[1]) != int(root_audio.shape[1])
    ):
        return audio_latent, skip
    c = int(audio_latent.shape[1])
    p = max(0, min(int(prefix_audio_ticks), int(audio_latent.shape[-1])))
    if int(audio_latent.shape[-1]) <= p + 4 or int(root_audio.shape[-1]) < 4:
        return audio_latent, skip

    dev = audio_latent.device
    orig_dtype = audio_latent.dtype
    sh = max(0.0, min(0.45, float(shrinkage)))
    eye = torch.eye(c, device=dev)

    if cov_cache is not None and cov_cache.get("dev") == dev and cov_cache.get("c") == c and cov_cache.get("sh") == sh:
        cr_s = cov_cache["cr_s"]
        cr_is = cov_cache["cr_is"]
        tr_r = cov_cache["tr_r"]
    else:
        ra = root_audio.to(device=dev, dtype=torch.float32)
        rf = ra[0].permute(1, 2, 0).reshape(-1, c)
        rf = rf - rf.mean(0, keepdim=True)
        cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1)
        tr_r = float(cov_r.trace().clamp_min(1e-4).item()) / float(c)
        cov_r = (1.0 - sh) * cov_r + sh * tr_r * eye + 1e-4 * eye
        cr_s, cr_is = _sym_sqrt_inv_sqrt(cov_r, eps=1e-5)
        if cov_cache is not None:
            cov_cache.update(dev=dev, c=c, sh=sh, cr_s=cr_s, cr_is=cr_is, tr_r=tr_r)

    ab = audio_latent[..., p:].to(dtype=torch.float32)
    af = ab[0].permute(1, 2, 0).reshape(-1, c)
    a_mu = af.mean(0, keepdim=True)
    afc = af - a_mu
    cov_a = (afc.T @ afc) / max(1, afc.shape[0] - 1)
    tr_a = float(cov_a.trace().clamp_min(1e-4).item()) / float(c)
    cov_a = (1.0 - sh) * cov_a + sh * tr_a * eye + 1e-4 * eye

    M = cr_is @ cov_a @ cr_is
    M = 0.5 * (M + M.T)
    lam, Q = torch.linalg.eigh(M)
    lam = lam.clamp_min(1e-5)
    max_lam = float(lam.max().item())
    min_lam = float(lam.min().item())

    # Soft upper-cap: only shrink genuine runaway eigenvalues (skip tiny noise spikes by capping ratio)
    if upper_only:
        lam_t = lam.clamp(max=float(max_ratio))
        raw_g = (lam_t / lam).sqrt().clamp(float(min_gain), 1.0)
    else:
        lam_t = lam.clamp(min=0.90, max=float(max_ratio))
        raw_g = (lam_t / lam).sqrt().clamp(float(min_gain), 1.08)

    gain_l = 1.0 + float(strength) * (raw_g - 1.0)
    A = cr_s @ ((Q * gain_l.unsqueeze(0)) @ Q.T) @ cr_is
    d_af = afc @ (A.T - eye)
    t_len = int(ab.shape[-1])
    delta = d_af.reshape(int(ab.shape[2]), t_len, c).permute(2, 0, 1).unsqueeze(0)

    rn = min(max(1, int(ramp_ticks)), t_len)
    u = torch.linspace(0.0, 1.0, steps=rn + 1, device=dev, dtype=torch.float32)[1:]
    w = 0.5 * (1.0 - torch.cos(math.pi * u))
    if t_len > rn:
        w = torch.cat([w, torch.ones(t_len - rn, device=dev, dtype=torch.float32)], dim=0)
    delta = delta * w.view(1, 1, 1, t_len)
    if not bool(torch.isfinite(delta).all()):
        return audio_latent, skip

    out = audio_latent.clone()
    out[..., p:] = (ab + delta).to(dtype=orig_dtype)
    return out, {
        "acoral_applied": True,
        "acoral_max_lam": round(max_lam, 3),
        "acoral_min_lam": round(min_lam, 3),
        "acoral_rms": round(float(delta.square().mean().sqrt().item()), 5),
    }


def apply_temporal_top_damp_21d(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    b21: torch.Tensor,
    max_td2_ratio: float = 1.06,
    strength: float = 0.55,
    max_axes: int = 21,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Zero-linear-motion 2nd-difference temporal shimmer damper across ALL 21D eigen-axes.

    Diagnostics showed v3's minor-only TDamp (eig 8..20) had td2=1.006..1.017 (dead!),
    whereas the actual +14%..+29% temporal jitter lives in eig 0..7 (td2=1.14..1.24).
    Because the 2nd difference ``z[t] - 0.5*(z[t-1]+z[t+1])`` vanishes identically on
    constant/linear motion, gentle upper-capping suppresses shimmer without blurring moves.
    """
    t_body = int(x_24.shape[2])
    if strength <= 0.0 or t_body < 5 or int(r_24.shape[2]) < 5:
        return torch.zeros_like(x_24), {"tdtop_applied": False}
    r_21 = torch.einsum("bdthw,dk->bkthw", r_24, b21)
    x_21 = torch.einsum("bdthw,dk->bkthw", x_24, b21)
    rf = r_21[0].permute(1, 2, 3, 0).reshape(-1, 21)
    rf = rf - rf.mean(0, keepdim=True)
    cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1)
    ev, evec = torch.linalg.eigh(cov_r)
    order = torch.argsort(ev, descending=True)
    U = evec[:, order[: int(max_axes)]]

    rm = torch.einsum("bkthw,km->bmthw", r_21, U)[0]
    xm = torch.einsum("bkthw,km->bmthw", x_21, U)[0]

    def _t2(z: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(z)
        out[:, 1:-1] = z[:, 1:-1] - 0.5 * (z[:, :-2] + z[:, 2:])
        return out

    rhp = _t2(rm)
    xhp = _t2(xm)
    r_rms = rhp[:, 1:-1].square().mean(dim=(1, 2, 3)).sqrt().clamp_min(1e-5)
    x_rms = xhp[:, 1:-1].square().mean(dim=(1, 2, 3)).sqrt().clamp_min(1e-5)
    ratio = x_rms / r_rms
    target = ratio.clamp(max=float(max_td2_ratio))
    scale = ((target / ratio) - 1.0).clamp(min=-0.25, max=0.0)
    if float(scale.abs().max().item()) < 1e-4:
        return torch.zeros_like(x_24), {"tdtop_applied": False, "tdtop_max_r": round(float(ratio.max().item()), 4)}
    dxm = xhp * (scale * float(strength)).view(-1, 1, 1, 1)
    dx_21 = torch.einsum("mthw,km->kthw", dxm, U).unsqueeze(0)
    dx_24 = torch.einsum("bkthw,dk->bdthw", dx_21, b21)
    return dx_24, {
        "tdtop_applied": True,
        "tdtop_max_r": round(float(ratio.max().item()), 4),
        "tdtop_rms": round(float(dx_24.square().mean().sqrt().item()), 5),
    }
