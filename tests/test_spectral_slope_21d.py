"""Unit & algebraic verification tests for v2.11.0 spectral_slope_21d guard."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.one_take_guard import apply_scene_invariant_onetake_guard
from pipeline.spectral_slope_21d import (
    _hh_to_hv_ratio,
    _mid_band_ratio,
    apply_hh_checkerboard_21d,
    apply_midband_slope_21d,
    apply_rgb_midband_floor,
    apply_spectral_slope_guard,
)
from pipeline.subspace_ops import get_subspace_ops
from pipeline.v7_manifold_closure import apply_v7_manifold_closure


def test_checkerboard_kernel_exact_transfer_function():
    """Verify H(0,0)=0, H(pi,0)=0, H(0,pi)=0, H(pi,pi)=1 exactly on interior."""
    k_chk = torch.tensor([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]]).view(1, 1, 3, 3) / 16.0
    yy, xx = torch.meshgrid(torch.arange(12), torch.arange(12), indexing="ij")
    dc = torch.ones(1, 1, 12, 12)
    vert = (1.0 - 2.0 * (xx % 2)).float().view(1, 1, 12, 12)
    horiz = (1.0 - 2.0 * (yy % 2)).float().view(1, 1, 12, 12)
    diag = (((xx + yy) % 2) * 2.0 - 1.0).float().view(1, 1, 12, 12)

    assert F.conv2d(dc, k_chk).abs().max().item() < 1e-6
    assert F.conv2d(vert, k_chk).abs().max().item() < 1e-6
    assert F.conv2d(horiz, k_chk).abs().max().item() < 1e-6
    assert (F.conv2d(diag, k_chk) - diag[:, :, 1:-1, 1:-1]).abs().max().item() < 1e-6


def test_hh_checkerboard_and_mid21_strictly_orthogonal_to_rgb():
    torch.manual_seed(0)
    _, b21, f_mat, _ = get_subspace_ops(torch.device("cpu"))
    r_clean = torch.randn(1, 24, 10, 16, 16)
    # Inject checkerboard aliasing + mid-band softening
    yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    chk = (((yy + xx) % 2).float() * 2.0 - 1.0).view(1, 1, 1, 16, 16)
    body = F.avg_pool3d(r_clean, (1, 3, 3), 1, (0, 1, 1), count_include_pad=False) * 1.1 + 0.8 * chk

    d_hh, st_hh = apply_hh_checkerboard_21d(body, r_clean, b21, strength=0.65, tol=1.02)
    assert st_hh["hh_chk_applied"] is True
    rgb_leak_hh = torch.einsum("bdthw,dc->bcthw", d_hh, f_mat).abs().max().item()
    assert rgb_leak_hh < 1e-5

    # Build genuine mid-band collapsed signal (keep coarse + tiny HF, attenuate avg3-avg7)
    s3 = F.avg_pool3d(r_clean, (1, 3, 3), 1, (0, 1, 1), count_include_pad=False)
    s7 = F.avg_pool3d(r_clean, (1, 7, 7), 1, (0, 3, 3), count_include_pad=False)
    body_mid = r_clean - 0.8 * (s3 - s7)
    d_m, st_m = apply_midband_slope_21d(body_mid, r_clean, b21, strength=0.50, tol=0.96)
    assert st_m["mid21_applied"] is True
    rgb_leak_m = torch.einsum("bdthw,dc->bcthw", d_m, f_mat).abs().max().item()
    assert rgb_leak_m < 1e-5


def test_rgb_midband_floor_exact_zero_mean_per_frame():
    torch.manual_seed(1)
    _, _, f_mat, p_mat = get_subspace_ops(torch.device("cpu"))
    r_clean = torch.randn(1, 24, 10, 16, 16)
    s3 = F.avg_pool3d(r_clean, (1, 3, 3), 1, (0, 1, 1), count_include_pad=False)
    s7 = F.avg_pool3d(r_clean, (1, 7, 7), 1, (0, 3, 3), count_include_pad=False)
    body_mid = r_clean - 0.8 * (s3 - s7)
    d_r, st_r = apply_rgb_midband_floor(body_mid, r_clean, f_mat, p_mat, strength=0.40, tol=0.94)
    assert st_r["mid_rgb_applied"] is True
    drgb = torch.einsum("bdthw,dc->bcthw", d_r, f_mat)
    assert drgb.mean(dim=(3, 4)).abs().max().item() < 1e-5


def test_spectral_slope_guard_exact_deadzone_identity():
    torch.manual_seed(2)
    r_clean = torch.randn(1, 24, 12, 16, 16)
    delta, st = apply_spectral_slope_guard(r_clean, r_clean, hh_strength=0.65, mid21_strength=0.50, rgb_mid_strength=0.35)
    assert st["slope_guard_applied"] is False
    assert delta.abs().max().item() == 0.0


def test_100shot_checkerboard_and_midband_bounded():
    torch.manual_seed(3)
    _, b21, _, _ = get_subspace_ops(torch.device("cpu"))
    r_clean = torch.randn(1, 24, 8, 16, 16)
    yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    chk = (((yy + xx) % 2).float() * 2.0 - 1.0).view(1, 1, 1, 16, 16)
    r_hh = _hh_to_hv_ratio(torch.einsum("bdthw,dk->bkthw", r_clean, b21))

    x = r_clean.clone()
    for _ in range(100):
        x = x + 0.05 * chk
        d, _ = apply_hh_checkerboard_21d(x, r_clean, b21, strength=0.65, tol=1.02)
        x = x + d
    final_hh = _hh_to_hv_ratio(torch.einsum("bdthw,dk->bkthw", x, b21))
    assert final_hh <= r_hh * 1.12


def test_v7_and_onetake_integration_preserve_prefix_and_finiteness():
    torch.manual_seed(4)
    root = torch.randn(1, 24, 18, 16, 16)
    vid = root.clone()
    # Slight mid-band drop + checkerboard in generated body [8:]
    s3 = F.avg_pool3d(vid[:, :, 8:], (1, 3, 3), 1, (0, 1, 1), count_include_pad=False)
    s7 = F.avg_pool3d(vid[:, :, 8:], (1, 7, 7), 1, (0, 3, 3), count_include_pad=False)
    yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    chk = (((yy + xx) % 2).float() * 2.0 - 1.0).view(1, 1, 1, 16, 16)
    vid[:, :, 8:] = vid[:, :, 8:] - 0.5 * (s3 - s7) + 0.3 * chk
    prefix_orig = vid[:, :, :8].clone()

    out_v7, st_v7 = apply_v7_manifold_closure(vid, root, prefix_steps=8)
    assert st_v7["v7_applied"] is True
    assert torch.equal(out_v7[:, :, :8], prefix_orig)
    assert torch.isfinite(out_v7).all()

    out_ot, st_ot = apply_scene_invariant_onetake_guard(vid, root, prefix_steps=8)
    assert st_ot["ot_inv_applied"] is True
    assert torch.equal(out_ot[:, :, :8], prefix_orig)
    assert torch.isfinite(out_ot).all()

    # Large luma pullback auto-bypasses v7 including slope guard
    vid_pb = vid.clone()
    vid_pb[:, :, 8:] = vid_pb[:, :, 8:] + 5.0
    out_pb, st_pb = apply_v7_manifold_closure(vid_pb, root, prefix_steps=8)
    assert st_pb["v7_applied"] is False
    assert torch.equal(out_pb, vid_pb)


def test_v7_spatial_chroma_field_and_y_std_cap_reduce_bc_gap_with_zero_y_mean_leak():
    from pipeline.subspace_ops import get_ycc_matrices

    torch.manual_seed(5)
    _, _, f_mat, p_mat = get_subspace_ops(torch.device("cpu"))
    m_ycc, m_rgb = get_ycc_matrices(torch.device("cpu"))
    root = torch.randn(1, 24, 18, 18, 18) * 0.5
    vid = root.clone()

    # Construct border oversaturation + center washout + S-curve Y contrast creep in body [8:]
    body_rgb = torch.einsum("bdthw,dc->bcthw", vid[:, :, 8:], f_mat)
    body_ycc = torch.einsum("bcthw,kc->bkthw", body_rgb, m_ycc)
    y_mu = body_ycc[:, 0].mean()
    body_ycc[:, 0] = y_mu + 1.15 * (body_ycc[:, 0] - y_mu)
    cm = torch.zeros((18, 18), dtype=torch.bool)
    cm[3:15, 3:15] = True
    bm = ~cm
    for ch in (1, 2):
        c_mu = body_ycc[:, ch].mean()
        gain_map = torch.where(bm, 1.30, 0.80).view(1, 1, 18, 18)
        body_ycc[:, ch] = c_mu + gain_map * (body_ycc[:, ch] - c_mu)
    new_rgb = torch.einsum("bkthw,ck->bcthw", body_ycc, m_rgb)
    vid[:, :, 8:] = vid[:, :, 8:] + torch.einsum("bcthw,cd->bdthw", new_rgb - body_rgb, p_mat)

    out, st = apply_v7_manifold_closure(
        vid, root, prefix_steps=8,
        eigen_strength=0.0, cross_strength=0.0, p0_p4_strength=0.0,
        rgb_boil_strength=0.0, chroma_strength=0.0, slope_guard_strength=0.0,
        chroma_field_strength=0.65, y_std_cap_strength=0.65, ramp_steps=1,
    )
    assert st["v7_applied"] is True
    assert "v7_y_cap_sc" in st and st["v7_y_cap_sc"] < 1.0

    def _bc_y(t_vid):
        rgb = torch.einsum("bdthw,dc->bcthw", t_vid[:, :, 8:], f_mat)
        ycc = torch.einsum("bcthw,kc->bkthw", rgb, m_ycc)
        sat = (ycc[:, 1].square() + ycc[:, 2].square()).sqrt()
        return float(ycc[:, 0].mean()), float(ycc[:, 0].std()), float(sat[:, :, bm].mean() / sat[:, :, cm].mean().clamp_min(1e-6))

    y0, ys0, bc0 = _bc_y(vid)
    y1, ys1, bc1 = _bc_y(out)
    _, _, bcr = _bc_y(root)
    assert abs(y1 - y0) < 1e-4
    assert ys1 < ys0
    assert abs(bc1 - bcr) < abs(bc0 - bcr)

