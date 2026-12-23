"""Read-only diagnostic for H3 handovers. Replays only Eq. 8 of arXiv:2612.24571.

Use a linear sequence of full scene windows, starting at the root. Each
child's *actual* prefix establishes the handover length. No generation.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.h3_grid import steps_for_frames


def read_clip(path):
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    with safe_open(path / "latent.safetensors", framework="pt") as f:
        z = f.get_tensor("video").double()
    if (z.ndim != 5 or z.shape[:2] != (1, 24) or z.size(2) % 5 != 2
            or meta.get("minimax_video_start_step") or not torch.isfinite(z).all()):
        raise ValueError(f"Expected a phase-zero H3 video window at {path.name}")
    return meta, z


def centered(z):
    x = z[0].flatten(1)
    return x - x.mean(1, keepdim=True)


def moments(z):
    x = centered(z)
    cov = x @ x.T / x.size(1)
    sd = cov.diagonal().clamp_min(1e-12).sqrt()
    return cov, cov / sd[:, None] / sd[None, :]


def distance(z, ref):
    return [float((a - b).norm() / b.norm().clamp_min(1e-12))
            for a, b in zip(moments(z), moments(ref))]


def limit_minor(z, ref, scene=None):
    # Ascending eigenvalues: exclude the eight largest eigenvectors.
    eig, vec = torch.linalg.eigh(moments(ref)[0])
    basis = vec[:, :16]
    y = basis.T @ centered(z)
    variance = eig[:16].clamp_min(1e-9)
    if scene is not None:
        # New hypothesis: protect energy already seen at other framings in
        # the same scene. Keep a single basis for all position comparisons.
        p = ref.size(2)
        for i in range(0, scene.size(2) - p + 1, 5):
            sample = centered(scene[:, :, i:i+p])
            variance = torch.maximum(variance, (basis.T @ sample).square().mean(1))
    ratio = y.square().mean(1) / variance
    capped = ratio.clamp_max(1.10)
    gains = (1.10 / ratio.clamp_min(1.10)).sqrt() * (16.3 / capped.sum().clamp_min(16.3)).sqrt()
    delta = basis @ ((gains - 1)[:, None] * y)
    return z + delta.reshape_as(z), ratio


def replay(z, reference, keep=2, scene=None):
    # Experimental H3 adaptation: interpolate the paper's ramp and skip the last two steps.
    corrected, ratios = limit_minor(z, reference, scene)
    weights = torch.nn.functional.interpolate(
        z.new_tensor([1, 1, .88, .72, .55, .35, .20]).view(1, 1, 7),
        size=z.size(2), mode="linear", align_corners=True)
    if keep:
        weights[:, :, -keep:] = 0
    return torch.lerp(z, corrected, weights[..., None, None]), ratios


def rows(route):
    parent, prev = read_clip(route[0])
    if parent.get("minimax_prefix_frames"):
        raise ValueError("Begin at the scene root")
    root = prev
    for directory in route[1:]:
        child, cur = read_clip(directory)
        p = steps_for_frames(int(child.get("minimax_prefix_frames") or 0))
        if (child.get("parent_clip_id") != parent["clip_id"] or child.get("link_type") != "continue"
                or child.get("bridge_original_clip_id") or child.get("parent_end_steps") not in (None, prev.size(2))
                or not p or p < 7 or p % 5 != 2 or p > min(prev.size(2), root.size(2))
                or p >= cur.size(2) or not torch.allclose(cur[:, :, :p], prev[:, :, -p:], atol=1e-5, rtol=0)):
            raise ValueError(f"Expected a direct full hard handover at {directory.name}")
        z = prev[:, :, -p:]
        target = root[:, :, -p:]
        for label, ref in (("head", root[:, :, :p]), ("tail", target), ("whole", root), ("range", target)):
            fixed, ratios = replay(z, ref, scene=root if label == "range" else None)
            cov, corr = distance(z, target)
            new_cov, new_corr = distance(fixed, target)
            yield dict(parent=parent["shot_tag"], child=child["shot_tag"], steps=p, reference=label,
                       pc_peak=float(ratios.max()), pc_sum=float(ratios.sum()),
                       pc_over=int((ratios > 1.10).sum()), cov=cov, corr=corr,
                       fixed_cov=new_cov, fixed_corr=new_corr,
                       change_pct=100 * float((fixed - z).norm() / z.norm().clamp_min(1e-12)))
        parent, prev = child, cur


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", type=Path, nargs="+")
    args = parser.parse_args()
    if len(args.route) < 2:
        parser.error("Need root and at least one continuation")
    torch.set_num_threads(4)
    data = list(rows(args.route))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
