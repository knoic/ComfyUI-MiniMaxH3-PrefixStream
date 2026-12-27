"""CPU diagnostic for H3 temporal phase and screen-fixed spatial structure.
Reads only the supplied Clip Bin windows. No generation or changes to the clips.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def flat_residual(y):
    low = cv2.GaussianBlur(y, (7, 7), 1.4)
    grad = np.maximum(abs(cv2.Sobel(low, -1, 1, 0)), abs(cv2.Sobel(low, -1, 0, 1)))
    return y - cv2.GaussianBlur(y, (3, 3), .8), grad < 12


def grid_stats(residual, mask, gap):
    h, w = residual.shape
    h, w = h // gap * gap, w // gap * gap
    shape = (h // gap, gap, w // gap, gap)
    counts = mask[:h, :w].reshape(shape).sum((0, 2))
    sums = (residual[:h, :w] * mask[:h, :w]).reshape(shape).sum((0, 2), dtype=np.float64)
    return sums, counts


def template_energy(sums, counts):
    v = sums / counts.clip(min=1)
    return float(np.std(v))


def unique_period(v):
    """Discard all patterns repeating every eight pixels on both axes."""
    return v - sum(np.roll(v, (y, x), axis=(0, 1)) for y in (0, 8) for x in (0, 8)) / 4


def screen_test(paths):
    """Estimate fixed phase from the previous clip only, test on a later lossless PNG."""
    history = {}
    results = []
    for d in paths:
        meta = json.loads((d / "meta.json").read_text(encoding="utf8"))
        image = np.array(Image.open(d / "tail_frame.png").convert("L"), dtype="f")
        high, mask = flat_residual(image)
        sums, counts = grid_stats(high, mask, 16)
        field = sums / counts.clip(min=1)
        template = unique_period(field)
        history[meta["clip_id"]] = template
        if meta.get("link_type") != "continue" or meta.get("parent_clip_id") not in history:
            continue
        prev = history[meta["parent_clip_id"]]
        norm = max(1e-12, np.linalg.norm(template) * np.linalg.norm(prev))
        matches = np.array([(template * np.roll(prev, (i, j), axis=(0, 1))).sum() / norm
                            for i in range(16) for j in range(16)])
        after = template - prev
        results.append(dict(shot=d.name.split("_")[-1], amplitude=float(template.std()),
                            unique_share=float(template.var() / max(1e-12, field.var())),
                            cosine=float(matches[0]), rank=int((matches > matches[0]).sum()+1),
                            half_remaining=float((template - .5 * prev).std() / max(1e-12, template.std())),
                            remaining=float(after.std() / max(1e-12, template.std()))))
    return results


def motion_residual(prev, gray, xy):
    # Backward flow for remapping the previous frame onto the current one.
    flow = cv2.calcOpticalFlowFarneback(gray, prev, None, .5, 3, 15, 3, 5, 1.1, 0)
    warped = cv2.remap(prev.astype('f'), xy + flow, None, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)
    current = gray.astype('f')
    high, flat = flat_residual(current)
    last_high, old_flat = flat_residual(warped)
    valid = flat & old_flat
    valid[:5] = valid[-5:] = False
    valid[:, :5] = valid[:, -5:] = False
    if valid.sum() < 256:
        raise ValueError("Not enough flat area")
    diff = np.abs(current - warped)
    return [float(np.abs(high - last_high)[valid].mean()), float(diff[valid].mean()),
            float(np.abs(high)[valid].mean()), float(np.linalg.norm(flow, axis=2).mean())]


def analyze(d):
    meta = json.loads((d / "meta.json").read_text(encoding="utf8"))
    p = int(meta.get("minimax_prefix_frames") or 0)
    cap = cv2.VideoCapture(str(d / "video.mp4"))
    if not cap.isOpened():
        raise ValueError(d)
    data, phases, prev, totals = [], [], None, {}
    for i in range(meta["frames"]):
        ok, im = cap.read()
        if not ok:
            raise ValueError(f"Short video at {d.name} frame {i}")
        y = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(y, (y.shape[1] // 2, y.shape[0] // 2), interpolation=cv2.INTER_AREA)
        if prev is None:
            xy = np.indices(gray.shape, dtype='f')[::-1].transpose(1, 2, 0).copy()
        # Drop the first and last 17 frames to avoid seam/crop and padding effects.
        if 17 <= i < meta["frames"] - 17:
            data.append(motion_residual(prev, gray, xy))
            phases.append((i + p) % 17)
            if i % 4 == 0:
                res, flat = flat_residual(y.astype("f"))
                for gap in (15, 16, 17):
                    s, c = grid_stats(res, flat, gap)
                    if gap not in totals:
                        totals[gap] = [s, c]
                    else:
                        totals[gap][0] += s
                        totals[gap][1] += c
        prev = gray
    cap.release()
    x = np.array(data)
    phases = np.array(phases)
    if set(phases) != set(range(17)):
        raise ValueError("Need at least three 17-frame cycles")
    phase_curve = np.stack([x[phases == j].mean(0) for j in range(17)])
    ref = np.array(Image.open(d / "tail_frame.png").convert("L"), dtype="f")
    res, flat = flat_residual(ref)
    png = {g: template_energy(*grid_stats(res, flat, g)) for g in totals}
    return dict(shot=d.name.split("_")[-1], frames=len(data), mean=x.mean(0).tolist(),
                phase=(phase_curve / phase_curve.mean(0).clip(min=1e-9)).tolist(),
                grid={g: template_energy(*v) for g, v in totals.items()}, png=png)


def phase_test(curves, samples=9999):
    # Randomize the phase origin per clip, preserving all within-clip dependence.
    rng = np.random.default_rng(124)
    avg = curves.mean(0)
    stat = np.std(avg, axis=0)
    null = np.zeros((samples, *avg.shape))
    for c in curves:
        bank = np.stack([np.roll(c, k, axis=0) for k in range(len(c))])
        null += bank[rng.integers(len(c), size=samples)] / len(curves)
    return dict(peak=avg.argmax(0).tolist(), trough=avg.argmin(0).tolist(),
                spread_pct=(100 * np.ptp(avg, axis=0)).tolist(),
                p=((1 + (np.std(null, axis=1) >= stat - 1e-12).sum(0)) / (samples + 1)).tolist(),
                normalized=avg.tolist())


def decode_test(paths, weights):
    from safetensors import safe_open
    import torch
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.parents[1]))
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    with torch.inference_mode(), safe_open(weights, framework="pt") as f:
        model = MiniMaxH3VideoVAE()
        model.load_state_dict({k: f.get_tensor(k) for k in f.keys()}, assign=True)
        model.eval().requires_grad_(False).half().cuda()
        xy = np.indices((128, 128), dtype='f')[::-1].transpose(1, 2, 0).copy()

        def analyze_rgb(rgb, start, stop):
            gray = (rgb[0].float() * rgb.new_tensor([.299, .587, .114], dtype=torch.float32)
                    .view(3, 1, 1, 1)).sum(0).cpu().numpy() * 255
            small = [cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA) for x in gray]
            data = np.array([motion_residual(small[i-1], small[i], xy) for i in range(start, stop)])
            periods = np.arange(start, stop) % 17
            profile = np.array([data[periods == i].mean(0) for i in range(17)])
            return dict(mean=data.mean(0).tolist(), phase=(profile / profile.mean(0).clip(min=1e-9)).tolist())

        results = []
        for d in paths:
            meta = json.loads((d / "meta.json").read_text(encoding="utf8"))
            with safe_open(d / "latent.safetensors", framework="pt") as src:
                z = src.get_tensor("video")
            y, x = [n // 2 - 8 for n in z.shape[-2:]]
            rgb = model.decode(z[..., y:y+16, x:x+16].half().cuda())
            p = int(meta.get("minimax_prefix_frames") or 0)
            assert rgb.size(2) == meta["frames"] + p
            live = analyze_rgb(rgb, p + 17, rgb.size(2) - 17)
            # A constant input repeated through encode/decode, no DiT, no codec.
            still = (rgb[:, :, p+17:p+18].cuda() * 2 - 1).half().repeat(1, 1, 39, 1, 1)
            encoded = model.encode(still)
            repeated = analyze_rgb(model.decode(encoded.half()), 17, 34)
            results.append(dict(shot=d.name.split("_")[-1], live=live, repeated=repeated))
        return dict(clips=results, **{key: phase_test(np.array([row[key]["phase"] for row in results]))
                                     for key in ("live", "repeated")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--screen-only", action="store_true", help="Test parent prediction on tail PNGs in order")
    parser.add_argument("--vae", type=Path, help="Compare raw stock VAE center tiles and still controls on CUDA")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.vae:
        print(json.dumps(decode_test(args.clips, args.vae), allow_nan=False))
        sys.exit(0)
    if args.screen_only:
        print(json.dumps(screen_test(args.clips), allow_nan=False))
        sys.exit(0)
    rows = [analyze(d) for d in args.clips]
    print(json.dumps(dict(columns=["warped_high", "warped_luma", "texture", "flow"], clips=rows,
                          test=phase_test(np.array([r["phase"] for r in rows]))), allow_nan=False))
