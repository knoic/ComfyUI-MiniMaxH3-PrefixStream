"""Centered finite differences for triplets A (base), B (+delta), C (-delta).
No assumption of linearity. Compare identical seeds, prompt and model.
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def video(path):
    with safe_open(path, framework="pt") as f:
        return f.get_tensor("video").double()


def rms(x):
    return float(x.square().mean().sqrt())


def response(a, b, c, input_rms):
    if not (a.shape == b.shape == c.shape and input_rms > 0):
        raise ValueError("Need a matched triplet with nonzero input")
    plus, minus = b - a, c - a
    odd, even = (plus - minus) / 2, (plus + minus) / 2
    energy = rms(odd)**2 + rms(even)**2
    return dict(plus=rms(plus), minus=rms(minus), odd=rms(odd), even=rms(even),
                odd_gain=rms(odd) / input_rms, odd_share=rms(odd)**2 / max(1e-18, energy),
                cosine=float(torch.nn.functional.cosine_similarity(plus.flatten(), minus.flatten(), dim=0)))


def measure(folder):
    result = {}
    tails = None
    for j in (18, 19):
        videos = [video(folder / f"{key}{j}_00001.safetensors") for key in "ABC"]
        if any(z.size(2) != 47 for z in videos):
            raise ValueError("Expected 158-frame windows")
        pre = [z[:, :, :17] for z in videos]
        if tails is None:
            mag = rms(pre[1] - pre[0])
            if rms((pre[1] + pre[2]) / 2 - pre[0]) > 1e-6:
                raise ValueError("Mismatched signed inputs")
            result["input"] = dict(rms=mag, relative=mag / rms(pre[0]))
        elif any(not torch.allclose(z, t, atol=1e-6, rtol=0) for z, t in zip(pre, tails)):
            raise ValueError("Second step must directly inherit its own parent")
        tails = [z[:, :, -17:] for z in videos]
        result[j] = dict(body=response(*(z[:, :, 17:] for z in videos), mag),
                         tail=response(*tails, mag),
                         cycles=[response(*(z[:, :, i:i+5] for z in videos), mag)
                                 for i in range(17, 47, 5)])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    print(json.dumps(measure(args.folder), allow_nan=False, indent=2))
