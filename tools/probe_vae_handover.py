"""Compare independent previews against stock H3 joint decoding, without resampling."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.h3_grid import steps_for_frames


def video(path):
    with safe_open(path / "latent.safetensors", framework="pt") as f:
        return f.get_tensor("video")


def png(path):
    with Image.open(path) as im:
        return torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1).float() / 255


def measure(left, joint):
    """Compare [C,22,H,W] to [C,39,H,W] for the same seven left tokens."""
    if left.shape[1] != 22 or joint.shape[1] != 39:
        raise ValueError("Expected the standard 17+5 / 34+5 frame decoder")
    change = (joint[:, :22] - left).abs().mean((0, 2, 3))
    values = {}
    for name, seq in (("preview", torch.cat([left, joint[:, 22:]], 1)), ("joint", joint)):
        diffs = seq.diff(dim=1).abs().mean((0, 2, 3))
        values[name] = dict(seam=float(diffs[21]), peak=float(diffs[16:23].max()),
                            travel=float(diffs[16:23].sum()),
                            acceleration=float(seq[:, 16:24].diff(n=2, dim=1).abs().mean()))
    values["first17_max_mae"] = float(change[:17].max())
    values["last5_mae"] = change[17:].tolist()
    return values


@torch.inference_mode()
def run(args):
    sys.path.insert(0, str(ROOT.parents[1]))
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

    with safe_open(args.vae, framework="pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()
                 if k.startswith(("decoder.", "post_quant_conv.", "latents_"))}
        model = MiniMaxH3VideoVAE(encoder=False)
        model.load_state_dict(state, assign=True)
        model.eval().requires_grad_(False).half().cuda()
        del state
    directories = {d.name: d for d in args.project.iterdir() if d.is_dir() and (d / "meta.json").is_file()}
    for d in sorted(directories.values()):
        meta = json.loads((d / "meta.json").read_text(encoding="utf8"))
        parent = directories.get(meta.get("parent_clip_id"))
        if parent is None or meta.get("link_type") != "continue" or meta.get("bridge_original_clip_id"):
            continue
        p = steps_for_frames(int(meta.get("minimax_prefix_frames") or 0))
        if not p or (args.shots and d.name.split("_")[-1] not in args.shots):
            continue
        a, b = video(parent), video(d)
        if (meta.get("parent_end_steps") not in (None, a.size(2)) or a.size(2) < max(p, 7)
                or a.size(2) % 5 != 2 or p % 5 != 2 or b.size(2) < p + 5
                or meta.get("minimax_video_start_step") or (a[:, :, -p:] - b[:, :, :p]).abs().max() > 1e-5):
            raise ValueError(f"Expected phase-zero direct hard continuation at {d.name}")
        z = torch.cat((a[:, :, -7:], b[:, :, p:p+5]), 2).half().cuda()
        left = model.decode(z[:, :, :7])[0].cpu()
        joint = model.decode(z)[0].cpu()
        result = measure(left, joint)
        last, first = png(parent / "tail_frame.png"), png(d / "first_frame.png")
        result["png"] = float((first - last).abs().mean())
        result["left_check"] = float((left[:, -1] - last).abs().mean())
        result["right_check"] = float((joint[:, 22] - first).abs().mean())
        print(json.dumps(dict(parent=parent.name.split("_")[-1], child=d.name.split("_")[-1],
                              **result), allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--vae", type=Path, default=ROOT.parents[1] / "models/vae/minimax_h3_video_vae_fp16.safetensors")
    parser.add_argument("--shots", nargs="+", help="Child directory suffixes, e.g. Shot2 Shot7")
    torch.set_num_threads(4)
    run(parser.parse_args())
