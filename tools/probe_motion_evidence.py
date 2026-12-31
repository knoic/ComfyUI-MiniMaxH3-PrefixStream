"""CPU replay of temporal damping on archived H3 Clip Bins. Prints CSV."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.h3_grid import steps_for_frames
from pipeline.motion_evidence import aligned_neighbors, motion_evidence
from pipeline.one_take_guard import apply_scene_invariant_onetake_guard
from pipeline.subspace_ops import get_subspace_ops, split_hf_3x3


def load_video(folder):
    with safe_open(folder / "latent.safetensors", framework="pt", device="cpu") as f:
        return f.get_tensor("video").float()


def ratio(num, den):
    return round(float(num / den), 6) if den > 0 else None


@torch.no_grad()
def measure(x, root, prefix, flicker_scale):
    # Isolate the two temporal terms at outer-sample strengths. Use Shot 1
    # throughout, independent of the original gliding anchor and scene routing.
    def correction(video, enabled):
        out, stats = apply_scene_invariant_onetake_guard(
            video, root, prefix, hf_eigen_strength=0.0, boil21_strength=0.50,
            rgb_boil_strength=0.45, motion_protection=enabled,
        )
        if not stats["ot_inv_applied"] or not torch.equal(out[:, :, :prefix], video[:, :, :prefix]):
            raise ValueError("Guard skipped or changed the prefix")
        return (out - video)[:, :, prefix + 1:-1]

    body = x[:, :, prefix:]
    _, basis, rgb, _ = get_subspace_ops()
    confidence, offset = motion_evidence(torch.einsum("bcthw,ck->bkthw", body, rgb))
    mask = confidence > 0
    # Hold out the entire 21D subspace from displacement and region selection.
    texture = split_hf_3x3(torch.einsum("bcthw,ck->bkthw", body, basis))

    def residual(shift):
        left, right = aligned_neighbors(texture, shift)
        error = texture[:, :, 1:-1] - 0.5 * (left + right)
        return (mask * error.square()).sum()

    fixed = residual(torch.zeros_like(offset))
    old, new = correction(x, False), correction(x, True)
    old_energy = old.square().sum()
    selected = (mask * old.square()).sum()
    # Measure incremental response to a known screen-fixed alternating pattern.
    # Paired subtraction removes the correction already present without injection.
    rng = torch.Generator().manual_seed(165)
    pattern = torch.randn(body[:, :, :1].shape, generator=rng) * (flicker_scale * body.std())
    injected = x.clone()
    injected[:, :, prefix::2] += pattern
    injected[:, :, prefix + 1::2] -= pattern
    noise = (injected - x)[:, :, prefix + 1:-1]

    def rejected(before, enabled):
        change = correction(injected, enabled) - before
        response = -change * noise
        return (ratio(response.sum(), noise.square().sum()),
                ratio((mask * response).sum(), (mask * noise.square()).sum()))

    full_old, moving_old = rejected(old, False)
    full_new, moving_new = rejected(new, True)
    return dict(
        flicker_scale=flicker_scale,
        coverage=round(float(mask.float().mean()), 6),
        aligned21=ratio(residual(offset), fixed),
        reversed21=ratio(residual(-offset), fixed),
        selected_share=ratio(selected, old_energy),
        selected_drop=ratio(selected - (mask * new.square()).sum(), selected),
        total_drop=ratio(old_energy - new.square().sum(), old_energy),
        flicker_old=full_old,
        flicker_new=full_new,
        selected_flicker_old=moving_old,
        selected_flicker_new=moving_new,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", nargs="+", type=Path, help="Linear Clip Bin project directories")
    parser.add_argument("--flicker-scale", type=float, default=0.2, help="Fraction of body standard deviation")
    args = parser.parse_args()
    torch.set_num_threads(3)
    writer = None
    for project in args.projects:
        shots = {}
        for path in project.glob("*/meta.json"):
            meta = json.loads(path.read_text(encoding="utf-8"))
            tag = meta.get("shot_tag", "").split()
            if len(tag) != 2 or tag[0] != "Shot" or not tag[1].isdigit():
                continue
            number = int(tag[1])
            if number in shots:
                parser.error(f"{project.name}: ambiguous Shot {number}")
            shots[number] = (path.parent, meta.get("minimax_prefix_frames", 0))
        if 1 not in shots or len(shots) < 2:
            parser.error(f"{project.name}: expected Shot 1 and continuation(s)")
        root = load_video(shots.pop(1)[0])
        for number, (folder, frames) in sorted(shots.items()):
            prefix = steps_for_frames(frames or 0)
            if not prefix:
                parser.error(f"{folder}: missing or off-grid prefix")
            metrics = measure(load_video(folder), root, prefix, args.flicker_scale)
            if writer is None:
                writer = csv.writer(sys.stdout, lineterminator="\n")
                writer.writerow(["project", "shot", *metrics])
            writer.writerow([project.name, number, *metrics.values()])


if __name__ == "__main__":
    main()
