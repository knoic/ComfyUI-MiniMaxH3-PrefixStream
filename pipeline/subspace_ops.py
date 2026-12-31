"""Unified cached 3D-RGB / 21D subspace operators and per-root statistical cache.

Single source of truth shared across MiniMax H3 PrefixStream anti-degradation
modules so QR / Moore-Penrose pseudoinverse / eigen-decompositions and per-root
statistical baselines are computed once per root/device instead of on every step.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .anchor_sink import _H3_LATENT_RGB_FACTORS
except (ImportError, ValueError):
    from pipeline.anchor_sink import _H3_LATENT_RGB_FACTORS

_SUBSPACE_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_YCC_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}


def _device_key(device: torch.device) -> str:
    dev = torch.device(device)
    if dev.index is None:
        return dev.type
    return f"{dev.type}:{dev.index}"


def get_subspace_ops(
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached read-only float32 ``(p21, b21, f_mat, p_mat)`` on ``device``.

    - ``f_mat``: ``[24, 3]`` measured linear RGB basis of MiniMax H3 video VAE.
    - ``p_mat``: ``[3, 24]`` exact rank-3 Moore-Penrose pseudoinverse ``pinv(f_mat)``.
    - ``p21``: ``[24, 24]`` orthogonal projector onto the 21D subspace.
    - ``b21``: ``[24, 21]`` orthonormal basis spanning the 21D subspace.
    """
    dev = torch.device(device)
    key = _device_key(dev)
    cached = _SUBSPACE_CACHE.get(key)
    if cached is not None:
        return cached
    f_mat = _H3_LATENT_RGB_FACTORS.detach().to(device=dev, dtype=torch.float32).contiguous()
    p_mat = torch.linalg.pinv(f_mat).contiguous()
    u_rgb, _ = torch.linalg.qr(f_mat)
    p21 = (torch.eye(24, device=dev, dtype=torch.float32) - u_rgb @ u_rgb.T).contiguous()
    evals, evecs = torch.linalg.eigh(p21)
    b21 = evecs[:, evals > 0.5].contiguous()
    result = (p21, b21, f_mat, p_mat)
    _SUBSPACE_CACHE[key] = result
    return result


def get_ycc_matrices(
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cached read-only float32 ``(m_ycc, m_rgb)`` exact 3x3 RGB <-> YCbCr matrices."""
    dev = torch.device(device)
    key = _device_key(dev)
    cached = _YCC_CACHE.get(key)
    if cached is not None:
        return cached
    m_ycc = torch.tensor(
        [
            [0.299, 0.587, 0.114],
            [-0.299, -0.587, 0.886],
            [0.701, -0.587, -0.114],
        ],
        device=dev,
        dtype=torch.float32,
    ).contiguous()
    m_rgb = torch.linalg.inv(m_ycc).contiguous()
    result = (m_ycc, m_rgb)
    _YCC_CACHE[key] = result
    return result


def extract_video_tensor(obj: Any) -> Optional[torch.Tensor]:
    """Extract the 5D video stream tensor from a tensor, NestedTensor, or ComfyUI LATENT dict."""
    if torch.is_tensor(obj) and not getattr(obj, "is_nested", False):
        return obj
    if getattr(obj, "is_nested", False) and hasattr(obj, "unbind"):
        parts = obj.unbind()
        if len(parts) >= 1 and torch.is_tensor(parts[0]):
            return parts[0]
    if isinstance(obj, dict) and "samples" in obj:
        samples = obj["samples"]
        if torch.is_tensor(samples) and not getattr(samples, "is_nested", False):
            return samples
        if hasattr(samples, "unbind"):
            parts = samples.unbind()
            if len(parts) >= 1 and torch.is_tensor(parts[0]):
                return parts[0]
    return None


def extract_audio_tensor(obj: Any) -> Optional[torch.Tensor]:
    """Extract the 4D audio stream tensor from a tensor, NestedTensor, or nested ComfyUI LATENT dict."""
    if torch.is_tensor(obj) and not getattr(obj, "is_nested", False):
        return obj
    if getattr(obj, "is_nested", False) and hasattr(obj, "unbind"):
        parts = obj.unbind()
        if len(parts) > 1 and torch.is_tensor(parts[1]):
            return parts[1]
    if isinstance(obj, dict) and "samples" in obj:
        samples = obj["samples"]
        if getattr(samples, "is_nested", False) and hasattr(samples, "unbind"):
            parts = samples.unbind()
            if len(parts) > 1 and torch.is_tensor(parts[1]):
                return parts[1]
    return None


def phase_means_21(x: torch.Tensor, offset: int, p21: torch.Tensor) -> torch.Tensor:
    """Robust median-weighted per-phase (0..4) means projected onto the 21D subspace."""
    vals = x.float().mean((-2, -1)).transpose(1, 2)  # [B, T, 24]
    n = int(vals.shape[1]) // 5
    if n < 1:
        return torch.zeros((vals.shape[0], 5, 24), device=x.device, dtype=torch.float32)
    cycles = vals[:, : 5 * n].reshape(vals.shape[0], n, 5, 24).roll(offset, 2)
    center = cycles.median(1, keepdim=True).values
    dist = (cycles - center).square().mean(-1, keepdim=True).sqrt()
    w = (0.15 / dist.clamp_min(1e-6)).clamp_max(1.0) if n > 2 else torch.ones_like(dist)
    return ((cycles * w).sum(1) / w.sum(1)) @ p21.to(vals)


def split_3band(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a 5D ``[B, C, T, H, W]`` latent into ``(lf_zero_mean, mid, hf)``."""
    b, c, t, h, w = x.shape
    z = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    s3 = F.avg_pool2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), 3, 1)
    s7 = F.avg_pool2d(F.pad(z, (3, 3, 3, 3), mode="replicate"), 7, 1)
    lf = s7 - s7.mean(dim=(-2, -1), keepdim=True)
    mid = s3 - s7
    hf = z - s3
    return (
        lf.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4),
        mid.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4),
        hf.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4),
    )


def split_hf_3x3(x: torch.Tensor) -> torch.Tensor:
    """Return 3x3 spatial high-pass ``x - avg3x3(x)`` for arbitrary channel count."""
    b, c, t, h, w = x.shape
    z = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    lf = F.avg_pool2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return (z - lf).reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


def smooth_local_energy(hf: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Return smooth per-frame local HF RMS energy map ``[B, 1, T, H, W]``."""
    b, _, t, h, w = hf.shape
    e2 = hf.square().mean(dim=1, keepdim=True)
    e2_2d = e2.permute(0, 2, 1, 3, 4).reshape(b * t, 1, h, w)
    pad = k // 2
    sm = F.avg_pool2d(F.pad(e2_2d, (pad, pad, pad, pad), mode="replicate"), k, 1)
    return sm.clamp_min(1e-8).sqrt().reshape(b, t, 1, h, w).permute(0, 2, 1, 3, 4)


def cosine_seam_ramp(length: int, ramp_steps: int, device: torch.device) -> torch.Tensor:
    """Return 1D float32 cosine ramp ``[length]`` smoothly rising 0 -> 1 then holding 1."""
    t_len = int(length)
    if t_len <= 0:
        return torch.empty((0,), device=device, dtype=torch.float32)
    rn = min(max(1, int(ramp_steps)), t_len)
    u = torch.linspace(0.0, 1.0, steps=rn + 1, device=device, dtype=torch.float32)[1:]
    w = 0.5 * (1.0 - torch.cos(math.pi * u))
    if t_len > rn:
        w = torch.cat([w, torch.ones(t_len - rn, device=device, dtype=torch.float32)], dim=0)
    return w


def quintic_seam_ramp(length: int, ramp_steps: int, device: torch.device) -> torch.Tensor:
    """Return 1D float32 C2 quintic smoothstep ramp ``6u^5 - 15u^4 + 10u^3`` (0 -> 1).

    Zero first and second derivative at both ends eliminates the step-1/step-2
    velocity spike (``1.41-1.58x``) observed under short 4-step cosine ramps.
    """
    t_len = int(length)
    if t_len <= 0:
        return torch.empty((0,), device=device, dtype=torch.float32)
    rn = min(max(1, int(ramp_steps)), t_len)
    u = torch.linspace(0.0, 1.0, steps=rn + 1, device=device, dtype=torch.float32)[1:]
    u3 = u * u * u
    w = u3 * (u * (6.0 * u - 15.0) + 10.0)
    if t_len > rn:
        w = torch.cat([w, torch.ones(t_len - rn, device=device, dtype=torch.float32)], dim=0)
    return w


def sym_sqrt_inv_sqrt(mat: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(mat^(1/2), mat^(-1/2))`` for a symmetric PSD matrix."""
    evals, evecs = torch.linalg.eigh(mat)
    evals = evals.clamp_min(eps)
    sqrt_e = evals.sqrt()
    inv_sqrt_e = 1.0 / sqrt_e
    m_sqrt = (evecs * sqrt_e.unsqueeze(0)) @ evecs.T
    m_isqrt = (evecs * inv_sqrt_e.unsqueeze(0)) @ evecs.T
    return m_sqrt, m_isqrt


def apply_outer_sample_stream(
    out: Any,
    kwargs: Dict[str, Any],
    stream_idx: int,
    fn: Callable[[torch.Tensor], Tuple[torch.Tensor, Any]],
) -> Tuple[Any, Any]:
    """Apply ``fn(stream_tensor) -> (new_stream, stats)`` to an OUTER_SAMPLE output stream."""
    shapes = kwargs.get("latent_shapes", None)
    multi = shapes is not None and len(shapes) > 1
    if multi:
        if stream_idx >= len(shapes):
            return out, {"applied": False}
        import comfy.utils

        parts = [p.clone() for p in comfy.utils.unpack_latents(out, shapes)]
        parts[stream_idx], stats = fn(parts[stream_idx])
        return comfy.utils.pack_latents(parts)[0], stats
    if stream_idx != 0:
        return out, {"applied": False}
    part, stats = fn(out.clone())
    return part, stats


class Root21DCache:
    """Lazy per-root, per-device cache for 21D/3D-RGB projections and covariances.

    Reuses ``r_clean`` and derived statistics across all InLoop Euler steps and the
    final OUTER_SAMPLE pass without mutating cached tensors. Automatically resets
    if called on a different device or root tensor shape.
    """

    def __init__(self, root_video: torch.Tensor) -> None:
        r_raw = extract_video_tensor(root_video)
        if r_raw is None or r_raw.ndim != 5 or int(r_raw.shape[2]) < 5:
            raise ValueError("Root21DCache requires a 5D video tensor with T >= 5")
        r_t = int(r_raw.shape[2])
        self._r_clean_cpu = r_raw[:, :, : max(5, r_t - 5)].detach().float().cpu().contiguous().clone()
        self._shape_hw = (int(self._r_clean_cpu.shape[3]), int(self._r_clean_cpu.shape[4]))
        self._device_key: Optional[str] = None
        self._store: Dict[str, Any] = {}
        self.swot_caches: Dict[Tuple[int, int, bool], Dict[str, Any]] = {}

    @property
    def shape_hw(self) -> Tuple[int, int]:
        return self._shape_hw

    def ensure_device(self, device: torch.device) -> torch.Tensor:
        """Move/cache ``r_clean`` onto ``device`` and reset derived cache if device changed."""
        dev = torch.device(device)
        key = _device_key(dev)
        if self._device_key != key:
            self._device_key = key
            self._store = {
                "dev": dev,
                "r_clean": self._r_clean_cpu.to(device=dev, dtype=torch.float32).contiguous(),
            }
            self.swot_caches = {}
        return self._store["r_clean"]

    def _ops(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.ensure_device(device)
        return get_subspace_ops(device)

    def r_clean(self, device: torch.device) -> torch.Tensor:
        return self.ensure_device(device)

    def r_rgb(self, device: torch.device) -> torch.Tensor:
        r_clean = self.ensure_device(device)
        if "r_rgb" not in self._store:
            _, _, f_mat, _ = get_subspace_ops(device)
            self._store["r_rgb"] = torch.einsum("bdthw,dc->bcthw", r_clean, f_mat).contiguous()
        return self._store["r_rgb"]

    def r_rgb_median(self, device: torch.device) -> torch.Tensor:
        self.ensure_device(device)
        if "r_rgb_med" not in self._store:
            self._store["r_rgb_med"] = self.r_rgb(device).median()
        return self._store["r_rgb_med"]

    def r_ycc(self, device: torch.device) -> torch.Tensor:
        self.ensure_device(device)
        if "r_ycc" not in self._store:
            m_ycc, _ = get_ycc_matrices(device)
            self._store["r_ycc"] = torch.einsum("bcthw,kc->bkthw", self.r_rgb(device), m_ycc).contiguous()
        return self._store["r_ycc"]

    def r_ycc_stats(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        self.ensure_device(device)
        if "r_ycc_stats" not in self._store:
            ry = self.r_ycc(device)
            means = ry[0].mean(dim=(1, 2, 3))
            stds = ry[0].std(dim=(1, 2, 3)).clamp_min(1e-4)
            self._store["r_ycc_stats"] = (means, stds)
        return self._store["r_ycc_stats"]

    def r21(self, device: torch.device) -> torch.Tensor:
        r_clean = self.ensure_device(device)
        if "r21" not in self._store:
            _, b21, _, _ = get_subspace_ops(device)
            self._store["r21"] = torch.einsum("bdthw,dk->bkthw", r_clean, b21).contiguous()
        return self._store["r21"]

    def r24_21(self, device: torch.device) -> torch.Tensor:
        r_clean = self.ensure_device(device)
        if "r24_21" not in self._store:
            p21, _, _, _ = get_subspace_ops(device)
            self._store["r24_21"] = torch.einsum("bdthw,dc->bcthw", r_clean, p21).contiguous()
        return self._store["r24_21"]

    def mu_r_21(self, device: torch.device) -> torch.Tensor:
        r_clean = self.ensure_device(device)
        if "mu_r_21" not in self._store:
            p21, _, _, _ = get_subspace_ops(device)
            self._store["mu_r_21"] = phase_means_21(r_clean, 0, p21).contiguous()
        return self._store["mu_r_21"]

    def r21_mean_vec(self, device: torch.device) -> torch.Tensor:
        self.ensure_device(device)
        if "r21_mu_vec" not in self._store:
            self._store["r21_mu_vec"] = self.r21(device).mean(dim=(0, 2, 3, 4)).contiguous()
        return self._store["r21_mu_vec"]

    def r_hf_21(self, device: torch.device) -> torch.Tensor:
        self.ensure_device(device)
        if "r_hf_21" not in self._store:
            self._store["r_hf_21"] = split_hf_3x3(self.r21(device)).contiguous()
        return self._store["r_hf_21"]

    def r_sal_7(self, device: torch.device) -> torch.Tensor:
        self.ensure_device(device)
        if "r_sal_7" not in self._store:
            hf24 = split_hf_3x3(self.r24_21(device))
            self._store["r_sal_7"] = smooth_local_energy(hf24, k=7).mean(dim=2, keepdim=True).contiguous()
        return self._store["r_sal_7"]

    def cov_r_full(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cached ``(ev_r_desc, evec_r_desc, cr_s, cr_is)`` for full 21D root covariance."""
        self.ensure_device(device)
        if "cov_r_full" not in self._store:
            r21 = self.r21(device)
            rf = r21[0].permute(1, 2, 3, 0).reshape(-1, 21)
            rf = rf - rf.mean(0, keepdim=True)
            eye21 = torch.eye(21, device=device, dtype=torch.float32)
            cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1) + 1e-5 * eye21
            ev_r, q_r = torch.linalg.eigh(cov_r)
            ev_c = ev_r.clamp_min(1e-6)
            cr_s = (q_r * ev_c.sqrt().unsqueeze(0)) @ q_r.T
            cr_is = (q_r * ev_c.rsqrt().unsqueeze(0)) @ q_r.T
            order = torch.argsort(ev_r, descending=True)
            self._store["cov_r_full"] = (
                ev_r[order].clamp_min(1e-6).contiguous(),
                q_r[:, order].contiguous(),
                cr_s.contiguous(),
                cr_is.contiguous(),
            )
        return self._store["cov_r_full"]

    def cov_r_hf_full(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return cached ``(cr_s, cr_is)`` for zero-mean 3x3 spatial HF 21D root covariance."""
        self.ensure_device(device)
        if "cov_r_hf_full" not in self._store:
            r_hf = self.r_hf_21(device)
            rf = r_hf[0].permute(1, 2, 3, 0).reshape(-1, 21)
            rf = rf - rf.mean(0, keepdim=True)
            eye21 = torch.eye(21, device=device, dtype=torch.float32)
            cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1) + 1e-5 * eye21
            cr_s, cr_is = sym_sqrt_inv_sqrt(cov_r, eps=1e-6)
            self._store["cov_r_hf_full"] = (cr_s.contiguous(), cr_is.contiguous())
        return self._store["cov_r_hf_full"]

    def b_r_cross(self, device: torch.device) -> torch.Tensor:
        """Return cached ``[3, 21]`` regression slope ``Cov(RGB)^-1 Cov(RGB, 21D)``."""
        self.ensure_device(device)
        if "b_r_cross" not in self._store:
            rr = self.r_rgb(device)[0].permute(1, 2, 3, 0).reshape(-1, 3)
            r21_f = self.r21(device)[0].permute(1, 2, 3, 0).reshape(-1, 21)
            rr_c = rr - rr.mean(0, keepdim=True)
            r21_c = r21_f - r21_f.mean(0, keepdim=True)
            denom = max(1, rr_c.shape[0] - 1)
            cov_rr = (rr_c.T @ rr_c) / denom + 1e-4 * torch.eye(3, device=device, dtype=torch.float32)
            self._store["b_r_cross"] = torch.linalg.solve(cov_rr, (rr_c.T @ r21_c) / denom).contiguous()
        return self._store["b_r_cross"]

    def r_p_std_centered(self, device: torch.device) -> Tuple[torch.Tensor, ...]:
        """Return cached per-phase (0..4) within-channel centered RMS in 21D."""
        self.ensure_device(device)
        if "r_p_std_c" not in self._store:
            r21 = self.r21(device)
            vals = []
            for p in range(5):
                sl = r21[:, :, p::5]
                if sl.shape[2] == 0:
                    vals.append(torch.tensor(1e-4, device=device, dtype=torch.float32))
                else:
                    mu = sl.mean(dim=(0, 2, 3, 4), keepdim=True)
                    vals.append((sl - mu).square().mean().sqrt().clamp_min(1e-4))
            self._store["r_p_std_c"] = tuple(vals)
        return self._store["r_p_std_c"]

    def r_ycc_psd_shares(self, device: torch.device) -> torch.Tensor:
        """Return cached ``[3, 3]`` YCbCr radial PSD shares ``(lm, hi, nyq)`` for rgb_spectral_anchor."""
        self.ensure_device(device)
        if "r_ycc_psd_shares" not in self._store:
            try:
                from .rgb_spectral_anchor import _radial_band_masks, _ycc_band_shares
            except (ImportError, ValueError):
                from pipeline.rgb_spectral_anchor import _radial_band_masks, _ycc_band_shares
            ry = self.r_ycc(device)
            win, b_lm, b_hi, b_nyq = _radial_band_masks(int(ry.shape[3]), int(ry.shape[4]), device)
            self._store["r_ycc_psd_shares"] = _ycc_band_shares(ry, win, b_lm, b_hi, b_nyq)[0].contiguous()
        return self._store["r_ycc_psd_shares"]

    def r_mid21_ratio(self, device: torch.device) -> float:
        """Return cached scalar 21D ``avg3-avg7`` mid-band ratio for spectral_slope_21d."""
        self.ensure_device(device)
        if "r_mid21_ratio" not in self._store:
            try:
                from .spectral_slope_21d import _mid_band_ratio
            except (ImportError, ValueError):
                from pipeline.spectral_slope_21d import _mid_band_ratio
            self._store["r_mid21_ratio"] = float(_mid_band_ratio(self.r21(device))[0])
        return self._store["r_mid21_ratio"]

    def r_hh_ratio(self, device: torch.device) -> float:
        """Return cached scalar 21D Haar ``e_hh / e_HV`` ratio for spectral_slope_21d."""
        self.ensure_device(device)
        if "r_hh_ratio" not in self._store:
            try:
                from .spectral_slope_21d import _hh_to_hv_ratio
            except (ImportError, ValueError):
                from pipeline.spectral_slope_21d import _hh_to_hv_ratio
            self._store["r_hh_ratio"] = float(_hh_to_hv_ratio(self.r21(device)))
        return self._store["r_hh_ratio"]

    def r_hh_ycc_ratios(self, device: torch.device) -> Tuple[float, float, float]:
        """Return cached ``(Y, Cb, Cr)`` Haar ``e_hh / e_HV`` ratios for 3D-RGB checkerboard guard."""
        self.ensure_device(device)
        if "r_hh_ycc_ratios" not in self._store:
            try:
                from .spectral_slope_21d import _hh_to_hv_ratio
            except (ImportError, ValueError):
                from pipeline.spectral_slope_21d import _hh_to_hv_ratio
            ry = self.r_ycc(device)
            self._store["r_hh_ycc_ratios"] = (
                float(_hh_to_hv_ratio(ry[:, 0:1])),
                float(_hh_to_hv_ratio(ry[:, 1:2])),
                float(_hh_to_hv_ratio(ry[:, 2:3])),
            )
        return self._store["r_hh_ycc_ratios"]

    def r_detail_ratios(self, device: torch.device) -> Tuple[float, float, float, float]:
        """Return cached ``(mid21, fine21, midY, fineY)`` normalized detail ratios."""
        self.ensure_device(device)
        if "r_detail_ratios" not in self._store:
            try:
                from .detail_trajectory import _detail_ratios
            except (ImportError, ValueError):
                from pipeline.detail_trajectory import _detail_ratios
            r_m21, r_f21, _, _ = _detail_ratios(self.r21(device))
            r_mY, r_fY, _, _ = _detail_ratios(self.r_ycc(device)[:, 0:1])
            self._store["r_detail_ratios"] = (float(r_m21), float(r_f21), float(r_mY), float(r_fY))
        return self._store["r_detail_ratios"]

    def swot_cache(self, seed: int, n_quantiles: int, center_per_channel: bool) -> Dict[str, Any]:
        """Return mutable per-(seed, n_quantiles, center_per_channel) SW-OT quantile cache dict."""
        key = (int(seed), int(n_quantiles), bool(center_per_channel))
        if key not in self.swot_caches:
            self.swot_caches[key] = {}
        return self.swot_caches[key]
