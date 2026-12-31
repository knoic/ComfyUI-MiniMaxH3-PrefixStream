"""Unit tests for v2.11.0 Cb/Cr 3x3 cross-covariance alignment and One-Take p0..p4 phase balance."""
from __future__ import annotations

import torch

from pipeline.cbcr_cross_cov import apply_cbcr_cross_cov_alignment
from pipeline.one_take_guard import apply_scene_invariant_onetake_guard
from pipeline.subspace_ops import get_subspace_ops, get_ycc_matrices
from pipeline.v7_manifold_closure import apply_v7_manifold_closure


def _ycc_corr(x: torch.Tensor) -> torch.Tensor:
    _, _, f_mat, _ = get_subspace_ops(x.device)
    m_ycc, _ = get_ycc_matrices(x.device)
    ycc = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", x.float(), f_mat), m_ycc)[0]
    flat = ycc.reshape(3, -1)
    c = torch.cov(flat)
    sd = c.diag().sqrt().clamp_min(1e-6)
    return c / (sd[:, None] * sd[None, :])


def test_cbcr_cross_cov_orthogonality_and_deadzone():
    torch.manual_seed(42)
    _, b21, f_mat, p_mat = get_subspace_ops(torch.device("cpu"))
    m_ycc, m_rgb = get_ycc_matrices(torch.device("cpu"))

    r_lat = torch.randn(1, 24, 15, 16, 12)
    r_rgb = torch.einsum("bdthw,dc->bcthw", r_lat, f_mat)

    # Clean identical copy must stay in deadzone
    d_zero, st_zero = apply_cbcr_cross_cov_alignment(r_lat, r_rgb)
    assert st_zero["cbcr_cross_applied"] is False
    assert torch.equal(d_zero, torch.zeros_like(r_lat))

    # Inject strong Y->Cb slope + Cb/Cr shear strictly in Cb/Cr
    ycc = torch.einsum("bcthw,kc->bkthw", r_rgb, m_ycc)
    ycc_mod = ycc.clone()
    ycc_mod[:, 1] = ycc[:, 1] + 0.25 * (ycc[:, 0] - ycc[:, 0].mean()) + 0.30 * (ycc[:, 2] - ycc[:, 2].mean())
    d_rgb_in = torch.einsum("bkthw,ck->bcthw", ycc_mod - ycc, m_rgb)
    body = r_lat + torch.einsum("bcthw,cd->bdthw", d_rgb_in, p_mat)

    corr_r = _ycc_corr(r_lat)
    corr_0 = _ycc_corr(body)
    d24, st = apply_cbcr_cross_cov_alignment(body, r_rgb, strength=0.80, tol=0.020)
    assert st["cbcr_cross_applied"] is True
    corr_1 = _ycc_corr(body + d24)

    # Both off-diagonal correlation errors strictly reduced
    assert abs(float(corr_1[0, 1] - corr_r[0, 1])) < abs(float(corr_0[0, 1] - corr_r[0, 1]))
    assert abs(float(corr_1[1, 2] - corr_r[1, 2])) < abs(float(corr_0[1, 2] - corr_r[1, 2]))

    # Exact zero Y luma leak, exact zero 21D texture leak, exact zero mean color shift
    d_ycc = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", d24, f_mat), m_ycc)
    assert float(d_ycc[:, 0].abs().max()) < 1e-5
    assert float(d_ycc[:, 1].mean().abs()) < 1e-5
    assert float(d_ycc[:, 2].mean().abs()) < 1e-5
    d_21 = torch.einsum("bdthw,dk->bkthw", d24, b21)
    assert float(d_21.abs().max()) < 1e-5


def test_v7_cbcr_cross_wired_and_respects_disable():
    torch.manual_seed(7)
    _, _, f_mat, p_mat = get_subspace_ops(torch.device("cpu"))
    m_ycc, m_rgb = get_ycc_matrices(torch.device("cpu"))

    root = torch.randn(1, 24, 20, 12, 12)
    r_rgb = torch.einsum("bdthw,dc->bcthw", root, f_mat)
    ycc = torch.einsum("bcthw,kc->bkthw", r_rgb, m_ycc)
    dy = torch.zeros_like(ycc)
    dy[:, 1] = 0.25 * (ycc[:, 0] - ycc[:, 0].mean()) + 0.30 * (ycc[:, 2] - ycc[:, 2].mean())
    body = root + torch.einsum("bcthw,cd->bdthw", torch.einsum("bkthw,ck->bcthw", dy, m_rgb), p_mat)

    _, st_off = apply_v7_manifold_closure(
        body, root, prefix_steps=5,
        eigen_strength=0.0, cross_strength=0.0, p0_p4_strength=0.0,
        rgb_boil_strength=0.0, chroma_strength=0.0, slope_guard_strength=0.0,
        chroma_field_strength=0.0, y_std_cap_strength=0.0, cbcr_cross_strength=0.0,
    )
    assert st_off["v7_applied"] is False

    out_on, st_on = apply_v7_manifold_closure(
        body, root, prefix_steps=5,
        eigen_strength=0.0, cross_strength=0.0, p0_p4_strength=0.0,
        rgb_boil_strength=0.0, chroma_strength=0.0, slope_guard_strength=0.0,
        chroma_field_strength=0.0, y_std_cap_strength=0.0, cbcr_cross_strength=0.70,
    )
    assert st_on["v7_applied"] is True
    assert st_on.get("cbcr_cross_applied") is True
    assert torch.equal(out_on[:, :, :5], body[:, :, :5])


def test_onetake_phase_balance_restores_p1_p4_ratio_and_is_contrast_invariant():
    torch.manual_seed(99)
    _, b21, f_mat, _ = get_subspace_ops(torch.device("cpu"))
    m_ycc, _ = get_ycc_matrices(torch.device("cpu"))

    root = torch.randn(1, 24, 20, 12, 12)
    # Build continuation with global 2x contrast (scene change!) AND 15% inter-frame collapse on p1..p4
    body = root[:, :, :20].clone() * 2.0
    for ph in (1, 2, 3, 4):
        body[:, :, ph::5] = body[:, :, ph::5] * 0.85
    full = torch.cat([root[:, :, :5], body], dim=2)

    out, st = apply_scene_invariant_onetake_guard(
        full, root, prefix_steps=5,
        hf_eigen_strength=0.0, boil21_strength=0.0, rgb_boil_strength=0.0,
        slope_guard_strength=0.0, phase_bal_strength=0.80, ramp_steps=0,
    )
    assert st["ot_inv_applied"] is True
    assert st.get("ot_phase_bal_applied") is True
    assert torch.equal(out[:, :, :5], full[:, :, :5])

    def _p4_p0(x):
        x21 = torch.einsum("bdthw,dk->bkthw", x, b21)
        xy = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", x, f_mat), m_ycc)[:, 0]
        return float(x21[:, :, 4::5].std() / x21[:, :, 0::5].std()), float(xy[:, 4::5].std() / xy[:, 0::5].std())

    r21, ry = _p4_p0(root[:, :, :15])
    b21_0, by_0 = _p4_p0(full[:, :, 5:])
    b21_1, by_1 = _p4_p0(out[:, :, 5:])
    assert abs(b21_1 - r21) < abs(b21_0 - r21)
    assert abs(by_1 - ry) < abs(by_0 - ry)
    # Exact zero Y mean shift on p4
    y_in = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", full[:, :, 5:], f_mat), m_ycc)[:, 0]
    y_out = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", out[:, :, 5:], f_mat), m_ycc)[:, 0]
    assert float((y_out[:, 4::5].mean() - y_in[:, 4::5].mean()).abs()) < 1e-5
