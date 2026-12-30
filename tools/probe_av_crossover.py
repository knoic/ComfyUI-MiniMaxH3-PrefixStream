"""Read-only H3 history crossover analysis. Inputs are four child clip folders.

Use the same prompt, seed, model, sampler and child-side corrections for all
four runs. V changes only the inherited video, A changes only the audio, and
VA changes both. Verify the actual frozen inputs before comparing outputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.h3_grid import steps_for_frames


def relative(x, reference):
    norm = np.linalg.norm(reference.ravel())
    if norm == 0:
        return None
    return float(np.linalg.norm(x.ravel()) / norm)


def effects(base, video, audio, both):
    """Contrasts with one common baseline norm. These are not variance shares."""
    dv = video - base
    da = audio - base
    joint = both - base
    return {
        "video_only": relative(dv, base),
        "audio_only": relative(da, base),
        "both": relative(joint, base),
        "interaction": relative(joint - dv - da, base),
        "video_given_audio": relative(both - audio, base),
        "audio_given_video": relative(both - video, base),
    }


def split_stream(streams, prefix, changed):
    """Expect time on axis 2 in both streams. Check the crossed pairs."""
    x, v, a, va = streams
    if changed == "audio":
        v, a = a, v
    if not 0 < prefix < x.shape[2] or any(t.shape != x.shape for t in streams):
        raise ValueError(f"Incompatible {changed} shapes or prefix")
    if not all(np.isfinite(t).all() for t in streams):
        raise ValueError(f"Nonfinite {changed} stream")
    before = np.s_[:, :, :prefix]
    for left, right in ((x, a), (v, va)):
        if not np.allclose(left[before], right[before], atol=1e-6, rtol=0):
            raise ValueError(f"Uncontrolled change to the {changed} prefix")
    if np.allclose(x[before], v[before], atol=1e-6, rtol=0):
        raise ValueError(f"Missing {changed} perturbation")
    return {
        "input": relative(v[before] - x[before], x[before]),
        "body": effects(*(t[:, :, prefix:] for t in streams)),
        "outgoing_tail": effects(*(t[:, :, -prefix:] for t in streams)),
    }


def analyze(paths):
    metadata = [json.loads((p / "meta.json").read_text(encoding="utf-8")) for p in paths]
    for key in ("prompt", "minimax_prefix_frames", "minimax_prefix_audio_ticks",
                "minimax_global_origin_frame", "minimax_global_audio_start_tick"):
        if len({m[key] for m in metadata}) != 1:
            raise ValueError(f"Unmatched child metadata: {key}")
    steps = steps_for_frames(metadata[0]["minimax_prefix_frames"])
    ticks = metadata[0]["minimax_prefix_audio_ticks"]
    if not steps or not ticks:
        raise ValueError("Expected a grid-aligned AV handover")
    clips = [load_file(str(p / "latent.safetensors")) for p in paths]
    video = [c["video"].astype(np.float32) for c in clips]
    audio = [c["audio"].astype(np.float32).swapaxes(-1, 2) for c in clips]
    result = {
        "video": split_stream(video, steps, "video"),
        "audio": split_stream(audio, ticks, "audio"),
    }
    result["video_cycles"] = [
        effects(*(x[:, :, start:start + 5] for x in video))
        for start in range(steps, video[0].shape[2], 5)
    ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "video", "audio", "both"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(list(vars(args).values())), indent=2, allow_nan=False))
