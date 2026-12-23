"""Read-only CPU experiment on full, phase-aligned H3 Clip Bin windows.

Pass one linear route in order, starting with its root. Compare only the
spatial part of the existing outer calibration with a local alternative.
This measures recovery from synthetic perturbations, not video quality.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.h3_grid import steps_for_frames
from pipeline.anchor_sink import (
    _split_smooth_fine_and_flat_mask,
    extract_root_spectral_baseline,
    root_anchored_calibrate_video_latent,
)


def read_window(directory):
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    with safe_open(directory / "latent.safetensors", framework="pt", device="cpu") as f:
        video = f.get_tensor("video").float()
    if (video.ndim != 5 or video.shape[:2] != (1, 24) or min(video.shape[-2:]) < 7
            or meta.get("minimax_video_start_step", 0) or not torch.isfinite(video).all()):
        raise ValueError("Expected finite [1,24,T,H,W] phase-zero H3 video, H and W >= 7")
    return meta, video


def pool(x, k):
    return F.avg_pool3d(x, (1, k, k), 1, (0, k // 2, k // 2), count_include_pad=False)


def maps(x, scale):
    _, fine, flat = _split_smooth_fine_and_flat_mask(x)
    energy = pool((fine / scale).square().mean(1, keepdim=True), 5).sqrt()
    return fine, flat, pool(flat, 5), energy


def reference(root):
    _, residual, _ = _split_smooth_fine_and_flat_mask(root)
    scale = residual.square().mean((0, 2, 3, 4), keepdim=True).sqrt().clamp_min(1e-5)
    _, _, flat, energy = maps(root, scale)
    caps = []
    for phase in range(5):
        values = energy[:, :, phase::5][flat[:, :, phase::5] > 0.64]
        if values.numel() < 64:
            raise ValueError("Too few flat samples per phase for this experiment")
        caps.append(values.quantile(0.55))
    return scale, torch.stack(caps).clamp_min(1e-5)


def local(x, reference_stats, start, *, uniform=False):
    scale, caps = reference_stats
    fine, flat, area, energy = maps(x, scale)
    ratio = energy / caps[(torch.arange(x.shape[2]) + start) % 5].view(1, 1, -1, 1, 1)
    gain = 0.012 * ((ratio - 0.88) * 4).clamp(0, 1) + ((ratio - 1.40) * 0.4).clamp(0, 0.07)
    if uniform:
        gain = torch.full_like(gain, 0.082)
    gain *= ((flat - 0.52) / 0.18).clamp(0, 1)
    gain *= ((area - 0.625) / 0.08).clamp(0, 1)
    return x - fine * gain


def rms(x):
    return x.square().mean().sqrt().item()


def bounded(x, raw):
    delta = raw - x
    weight = min(1.0, 0.0005 * rms(x) / max(1e-9, rms(delta)))
    return x + weight * delta


def probe(v, prefix, baseline, reference_stats):
    # Exclude the three seam ramp steps from the corruption and error metrics.
    start = prefix + 3
    x = v[:, :, start:]
    _, fine, flat = _split_smooth_fine_and_flat_mask(x)
    rank = pool(flat, 7)
    mask = (rank > rank.quantile(0.90)).float()
    injected = 0.50 * mask * fine
    if rms(injected) < 1e-7:
        raise ValueError("Degenerate perturbation")
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(42)) * mask
    noise *= rms(injected) / rms(noise)

    def current(body):
        z = torch.cat((v[:, :, :start], body), dim=2)
        out = root_anchored_calibrate_video_latent(
            z, baseline, prefix, strength=0.55, photometric_spring=0.0
        )
        return out[:, :, start:]

    def score(op):
        result = {"untouched_input_change_pct": 100 * rms(op(x) - x) / rms(x)}
        for name, delta in (("gain", injected), ("noise", noise)):
            error = op(x + delta) - x
            result[name + "_recovery_pct"] = 100 * (1 - rms(error) / rms(delta))
            result[name + "_outside_pct"] = 100 * rms(error * (1 - mask)) / rms(x)
        return result

    return {
        "current": score(current),
        "local": score(lambda z: local(z, reference_stats, start)),
        "bounded": score(lambda z: bounded(z, local(z, reference_stats, start))),
        "flat_only": score(lambda z: bounded(z, local(z, reference_stats, start, uniform=True))),
    }


def describe(v, start, baseline):
    stats = extract_root_spectral_baseline(v[:, :, start:], start)
    ratio = stats["hf_rms_p14"] / baseline["hf_rms_p14"]
    return dict(hf_p14_lower_median=ratio.median().item(),
                channels_over_102=int((ratio > 1.02).sum()),
                highlight_distance=(stats["rgb_p95_p14"] - baseline["rgb_p95_p14"]).norm().item())


def png_seam(parent, child):
    paths = parent / "tail_frame.png", child / "first_frame.png"
    if not all(p.is_file() for p in paths):
        return None
    with Image.open(paths[0]) as a, Image.open(paths[1]) as b:
        if a.size != b.size:
            return None
        delta = np.asarray(a.convert("RGB"), dtype=np.float32) - np.asarray(b.convert("RGB"))
        return float(np.abs(delta).mean() / 255)


@torch.inference_mode()
def run(route):
    prev_meta, prev = read_window(route[0])
    if prev_meta.get("minimax_prefix_frames"):
        raise ValueError("Start with the scene root")
    baseline = extract_root_spectral_baseline(prev)
    reference_stats = reference(prev)
    rows = []
    for parent, directory in zip(route, route[1:]):
        meta, v = read_window(directory)
        prefix = steps_for_frames(int(meta.get("minimax_prefix_frames") or 0))
        if (meta.get("parent_clip_id") != prev_meta["clip_id"]
                or meta.get("link_type") != "continue" or meta.get("bridge_original_clip_id")
                or meta.get("parent_end_steps") not in (None, prev.shape[2])
                or not prefix or prefix > prev.shape[2] or (prev.shape[2] - prefix) % 5
                or prefix + 8 > v.shape[2] or prev.shape[-2:] != v.shape[-2:]):
            raise ValueError(f"Expected a direct, uncut continuation at {directory.name}")
        diff = (v[:, :, :prefix] - prev[:, :, -prefix:]).abs().max().item()
        if diff > 1e-5:
            raise ValueError(f"Expected a hard video prefix at {directory.name}")
        # Hypothetical handover if the next window keeps the same overlap.
        tail_start = v.shape[2] - prefix
        rows.append(dict(clip=directory.name, prefix_max_abs=diff,
                         png_seam_mae=png_seam(parent, directory),
                         body=describe(v, prefix, baseline),
                         tail=describe(v, tail_start, baseline) if tail_start % 5 == 0 else None,
                         **probe(v, prefix, baseline, reference_stats)))
        prev_meta, prev = meta, v
    medians = {
        key: {k: statistics.median(r[key][k] for r in rows) for k in rows[0][key]}
        for key in ("current", "local", "bounded", "flat_only")
    }
    return {"clips": rows, "medians": medians}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", nargs="+", type=Path, help="Root and direct continuation directories")
    args = parser.parse_args()
    if len(args.route) < 2:
        parser.error("Provide at least two clip directories")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    print(json.dumps(run(args.route), indent=2))
