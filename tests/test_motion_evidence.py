"""Controls for movement, screen-fixed flicker, and their superposition."""
import torch

from pipeline.motion_evidence import aligned_neighbors, motion_evidence
from pipeline.one_take_guard import apply_scene_invariant_onetake_guard


def _case():
    rng = torch.Generator().manual_seed(165)
    tile = torch.randn(1, 24, 1, 36, 56, generator=rng)
    ref = tile + 0.1 * torch.randn(1, 24, 25, 36, 56, generator=rng)
    pan = torch.cat([tile.roll(t, -1) for t in range(17)], 2)
    signs = torch.tensor([(-1.) ** t for t in range(17)]).view(1, 1, -1, 1, 1)
    flicker = torch.randn(tile.shape, generator=rng) * signs
    return ref, pan, flicker


def _filter(video, ref, enabled):
    out, _ = apply_scene_invariant_onetake_guard(
        video, ref, 0, hf_eigen_strength=0.0, boil21_strength=0.50,
        rgb_boil_strength=0.45, motion_protection=enabled,
    )
    return out - video


def test_translation_triggers_fixed_grid_but_matches_symmetric_offsets():
    _, pan, _ = _case()
    rgb = pan[:, :3]
    score, offset = motion_evidence(rgb)
    left, right = aligned_neighbors(rgb, offset)
    center = rgb[:, :, 1:-1]
    fixed = center - 0.5 * (rgb[:, :, :-2] + rgb[:, :, 2:])
    assert fixed.square().mean() > 1.0
    interior = (..., slice(6, -6), slice(6, -6))
    assert torch.all(score[interior] == 1)
    assert torch.equal(left[interior], center[interior])
    assert torch.equal(right[interior], center[interior])
    assert not score[..., :2, :].any() and not score[..., -2:].any()


def test_static_flicker_and_cut_are_not_motion():
    ref, pan, flicker = _case()
    video = pan[:, :, :1] + 0.35 * flicker
    old = _filter(video, ref, False)
    assert old.norm() > 0
    assert torch.equal(old, _filter(video, ref, True))
    cut = pan[:, :3, [0, 0, 0, 8, 8, 8]]
    assert not motion_evidence(cut)[0].any()


def test_moving_detail_survives_without_exempting_superimposed_flicker():
    ref, pan, flicker = _case()
    # Exclude the seam ramp, the last two time steps and spatial boundaries.
    region = (slice(None), slice(None), slice(4, -2), slice(6, -6), slice(6, -6))
    clean_old, clean_new = (_filter(pan, ref, m)[region] for m in (False, True))
    assert clean_new.norm() < 0.1 * clean_old.norm()
    noise = 0.2 * flicker
    old, new = (_filter(pan + noise, ref, m)[region] for m in (False, True))
    e = noise[region]
    assert (e + new).norm() < (e + old).norm()
    assert -(new * e).sum() > 0.8 * -(old * e).sum() > 0


def test_guard_preserves_prefix_means_boundaries_and_update_budget():
    ref, pan, flicker = _case()
    x = torch.cat([ref[:, :, :12], pan + 0.2 * flicker], 2)
    guard = apply_scene_invariant_onetake_guard
    base, _ = guard(x, ref, 12, boil21_strength=0, rgb_boil_strength=0)
    old, _ = guard(x, ref, 12)
    new, stats = guard(x, ref, 12, motion_protection=True)
    assert stats["ot_motion_rms"] > 0
    assert torch.equal(new[:, :, :12], x[:, :, :12])
    assert torch.equal(old[:, :, [12, -1]], new[:, :, [12, -1]])
    assert (old - new).mean((-2, -1)).abs().max() < 1e-6
    dims = (1, 3, 4)
    assert torch.all((new - base).square().mean(dims) <= (old - base).square().mean(dims) + 1e-7)
