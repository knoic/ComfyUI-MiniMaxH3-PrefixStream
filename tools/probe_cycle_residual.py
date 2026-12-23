"""Read-only stock H3 VAE round-trip diagnostic. Does not render output or change Clip Bin."""
import argparse
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]


def rms(z):
    return z.float().square().mean().sqrt()


def score(z, once, twice):
    # Only score the middle complete 5-step cycle. The first cycle lacks
    # left decoder context and the last two steps correspond to a padded end.
    body = slice(5, 10)
    a = z[:, :, body]
    d1 = (z - once)[:, :, body]
    d2 = (once - twice)[:, :, body]
    scale = rms(a).clamp_min(1e-8)
    return dict(first=float(rms(d1) / scale), second=float(rms(d2) / scale),
                difference=float(rms(d1 - d2) / scale),
                cosine=float(torch.nn.functional.cosine_similarity(d1.flatten(), d2.flatten(), dim=0)))


def decode(model, z):
    rgb = model.decode(z.half()).to(z.device)
    if rgb.size(2) != 39:
        raise ValueError("Expected 39 frames from the stock video decoder")
    return rgb


def encode(model, rgb):
    return model.encode((2 * rgb - 1).half()).float()


def detail(x):
    b, c, t, h, w = x.shape
    seq = x.transpose(1, 2).reshape(b*t, c, h, w)
    return seq - torch.nn.functional.avg_pool2d(seq, 3, 1, 1, count_include_pad=False)


def shift_mean(z, once, amount):
    """Change only the spatial mean of older rows, preserve the last two exactly."""
    out = z.clone()
    out[:, :, :-2] += amount * (once - z)[:, :, :-2].mean((-1, -2), keepdim=True)
    return out


def compare(model, z, test_shift=False):
    pixels = decode(model, z)
    once = encode(model, pixels)
    next_pixels = decode(model, once)
    twice = encode(model, next_pixels)
    result = score(z, once, twice)
    a, b = [im[:, :, 17:34, 16:-16, 16:-16] for im in (pixels, next_pixels)]
    result["mae_rgb"] = float((a - b).abs().mean())
    result["detail_ratio"] = float(rms(detail(b)) / rms(detail(a)).clamp_min(1e-8))
    err = (z - once)[:, :, 5:10]
    result["spatial_mean_share"] = float(err.mean((-1, -2)).square().mean() / err.square().mean().clamp_min(1e-8))
    result["center_phase"] = [float(rms(err[:, :, j])) for j in range(5)]
    result["phase_relative"] = [float(rms(err[:, :, j]) / rms(z[:, :, 5+j]).clamp_min(1e-8)) for j in range(5)]
    if test_shift:
        alt = shift_mean(z, once, 0.25)
        im = decode(model, alt)
        c = im[:, :, 17:34, 16:-16, 16:-16]
        result["shift_mae"] = float((a - c).abs().mean())
        result["shift_detail"] = float(rms(detail(c)) / rms(detail(a)).clamp_min(1e-8))
        err2 = (alt - encode(model, im))[:, :, 5:10]
        result["shift_err_ratio"] = float(rms(err2) / rms(err).clamp_min(1e-8))
    return result


def load_vae(path):
    sys.path.insert(0, str(ROOT.parents[1]))
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    with safe_open(path, framework="pt") as f:
        model = MiniMaxH3VideoVAE()
        model.load_state_dict({key: f.get_tensor(key) for key in f.keys()}, assign=True)
        return model.eval().requires_grad_(False).half().cuda()


@torch.inference_mode()
def run(args):
    model = load_vae(args.vae)
    for d in sorted(args.project.glob("clip_*")):
        name = d.name.split("_")[-1]
        if args.shots and name not in args.shots:
            continue
        with safe_open(d / "latent.safetensors", framework="pt") as f:
            v = f.get_tensor("video")
        if v.shape[2] < 12 or v.shape[2] % 5 != 2 or min(v.shape[-2:]) < 16:
            raise ValueError("Expected full H3 windows with phase-aligned tails")
        y, x = [n // 2 - 8 for n in v.shape[-2:]]
        z = v[:, :, -12:] if args.full else v[:, :, -12:, y:y+16, x:x+16]
        print(json.dumps(dict(shot=name, **compare(model, z.float().cuda(), args.shift)), allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--vae", type=Path, default=ROOT.parents[1] / "models/vae/minimax_h3_video_vae_fp16.safetensors")
    parser.add_argument("--shots", nargs="+")
    parser.add_argument("--full", action="store_true", help="Decode and encode the complete spatial frame")
    parser.add_argument("--shift", action="store_true", help="Test a 25 percent shift of per-channel spatial means")
    torch.set_num_threads(4)
    run(parser.parse_args())
