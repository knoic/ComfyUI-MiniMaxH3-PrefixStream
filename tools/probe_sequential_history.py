"""Strictly sequential H3 replay experiment. No model, node or Clip Bin writes.

Reconstruct one parent tail, retain its last x0 predictions, finish the parent,
then compare child predictions. Uses the same small spatial crop as probe_h3_propagation.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

if __package__:
    from . import probe_h3_propagation as probe
else:
    import probe_h3_propagation as probe

guard = probe.guard
rms = probe.rms


class History:
    """Retain two pre-final forecasts for the tail of one Euler solve."""
    def __init__(self, count):
        self.count = count
        self.frames = []

    def record(self, x, velocity, sigma):
        if self.frames and sigma >= self.frames[-1][0]:
            raise ValueError("Expected strictly decreasing Euler noise levels")
        if not 0 < sigma <= 1 or x.shape != velocity.shape or not 0 < self.count <= x.size(2):
            raise ValueError("Invalid forecast geometry or sigma")
        tail = x[:, :, -self.count:].detach().float() - sigma * velocity[:, :, -self.count:].detach().float()
        self.frames = (self.frames + [(sigma, tail.cpu())])[-2:]

    def read(self, x, strength, keep=2, threshold=0.):
        """Only attenuate unexpected growth parallel to the preceding high-frequency estimate."""
        if len(self.frames) < 2 or not 0 <= keep < self.count or strength == 0:
            return x
        if not 0 < strength <= 1 or x.size(2) < self.count:
            raise ValueError("Invalid strength or length")
        prefix = x[:, :, :self.count].float()
        if any(z.shape != prefix.shape for _, z in self.frames):
            raise ValueError("History does not match prefix")
        h0, h1 = [guard._split_latent_smooth_fine(z.to(x.device))[1] for _, z in self.frames]
        _, h2, flat = guard._split_smooth_fine_and_flat_mask(prefix)

        def dot(a, b):
            return F.avg_pool3d((a * b).mean(1, keepdim=True), (1, 3, 3), stride=1,
                                padding=(0, 1, 1), count_include_pad=False)

        power = dot(h1, h1).clamp_min(1e-6)
        previous = dot(h1 - h0, h1).abs() / power
        growth = dot(h2 - h1, h1) / power
        excess = (growth - previous - 0.035).clamp(0, 0.30)
        confidence = (dot(h1, h2) / (power * dot(h2, h2)).clamp_min(1e-12).sqrt())
        gain = excess * ((confidence - .75) / .20).clamp(0, 1) * ((flat - .35) / .35).clamp(0, 1)
        n = self.count - keep
        delta = (gain * h1)[:, :, :n]
        if threshold > 0 and rms(delta) < threshold * rms(prefix[:, :, :n]):
            return x
        out = x.clone()
        out[:, :, :n] = prefix[:, :, :n] - strength * delta
        return out


def predict(f, net, h3, cases, audio, payload, vm, am, sigma, p):
    """Stream one shared set of weights per layer. Cases have separate hidden states."""
    layout = payload["layout"]
    dtype = torch.bfloat16
    text = torch.empty(1, 0, 5376, device="cuda", dtype=dtype)
    rope = h3.rope_rotation_table(net.rope_freqs(layout.position_ids, text.device), dtype)
    va = next(a for a, _, kind in layout.segments if kind == "video")
    ra, rb = next((a, b) for a, b, kind in layout.segments if kind == "ref_img")
    rows = layout.signature[2] * layout.signature[3] // 4
    span = ra, rb, va, va + p * rows, va + (p + 1) * rows

    def call(z):
        return net._forward([z, audio], torch.tensor([sigma * 1000], device="cuda"), text,
                            transformer_options={}, minimax_payload=payload, denoise_mask=vm,
                            audio_denoise_mask=am)[0]

    states = {}
    net.result = None
    for name, z in cases.items():
        try:
            call(z)
        except probe._Packed:
            states[name] = net.packed
    for i in range(50):
        block = h3.DiTBlock(5376, 56, 128, 14336, 8, 1e-5, 1e-5, apply_silu=False,
                            adaln_dtype=torch.float32, dtype=dtype, device="meta", operations=torch.nn)
        probe.load_weights(block, f, f"blocks.{i}.")
        balance = 1.6 if i in guard.LIGHTING_BLOCK_INDICES else None

        def attn(x, rope_freqs, transformer_options):
            return probe.attention(block.attn, x, rope_freqs, h3, span, {}, "", balance, 0)

        for name, h in states.items():
            if i in guard.CONTEXT_HF_DAMP_BLOCK_INDICES:
                guard._damp_context_tokens_hf(h, layout, p, .55)
            states[name] = block(h, *net.context, rope, attention=attn)
        del block
    result = {}
    for name, h in states.items():
        net.result = h
        result[name] = call(cases[name])
    return result


@torch.inference_mode()
def run(args, h3):
    class Network(h3.MiniMaxH3Model):
        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            if self.result is None:
                self.packed = h
                self.context = t_emb, mod_segments
                raise probe._Packed
            return self.result

    meta = json.loads((args.clip / "meta.json").read_text(encoding="utf8"))
    parent_id = meta["parent_clip_id"]
    if not parent_id or Path(parent_id).name != parent_id or parent_id in (".", ".."):
        raise ValueError("Need a direct parent")
    with safe_open(args.clip.parent / parent_id / "latent.safetensors", framework="pt") as sf:
        src = sf.get_tensor("video").float()
        a = sf.get_tensor("audio").float()
        ref = sf.get_tensor("minimax_image_ref_0").float()
    if src.shape != (1, 24, 47, 64, 48) or meta["minimax_prefix_frames"] != 39:
        raise ValueError("Expected the 158/39-frame portrait study geometry")
    # Last 22 steps cover 73 frames. Freeze the first 7 (22 frames).
    parent = src[:, :, -22:, 24:40, 16:32].cuda()
    audio = a[..., -122:].cuda()
    am = torch.zeros_like(audio[:, :1])
    vm = torch.ones_like(parent[:, :1])
    vm[:, :, :7] = 0
    layout = h3.PackedLayout(0, 22, 16, 16, 122,
                             refs=[dict(kind="image", latent_h=ref.size(-2), latent_w=ref.size(-1))])
    payload = dict(layout=layout, cond_video_latents=[ref], seed=args.seed)
    hist = History(12)
    noise = torch.randn(parent.shape, generator=torch.Generator().manual_seed(args.seed + 1000)).cuda()
    levels = [12 * t / (1 + 11 * t) for t in (.15, .10, .05, 0)]
    z = torch.lerp(parent, noise, vm * levels[0])
    with safe_open(args.model, framework="pt") as f:
        net = Network(num_layers=0, token_refiner_num_layers=0, adaln_curve_grid=1025,
                      time_embed_dim=8, dtype=torch.bfloat16, device="meta", operations=torch.nn)
        probe.load_weights(net, f)
        for i, (s, next_s) in enumerate(zip(levels, levels[1:])):
            v = predict(f, net, h3, {"parent": z}, audio, payload, vm, am, s, 7)["parent"]
            if next_s > 0:
                hist.record(z, v, s)
            z = z + (next_s - s) * v * vm
            print(f"Parent Euler {i+1} complete", file=sys.stderr, flush=True)
        fixed = z[:, :, -12:].clone()
        # Only after the parent has finished do we construct the child.
        p, target, videos, audio, payload, vm, am, _ = probe.inputs(args, h3)
        if not torch.allclose(target[:, :, :p], parent[:, :, -p:], atol=1e-5, rtol=0):
            raise ValueError("Parent/child mismatch")
        base = videos[0].clone()
        base[:, :, :p] = fixed
        _, fine, flat = guard._split_smooth_fine_and_flat_mask(fixed)
        dirty = base.clone()
        dirty[:, :, :p] += .30 * fine * ((flat - .45) / .25).clamp(0, 1)
        motion = base.clone()
        tail = motion[:, :, p-2:p]
        tail.lerp_(torch.cat((tail[..., :1], tail[..., :-1]), -1),
                   tail.new_tensor([.25, .5]).view(1, 1, 2, 1, 1))
        sources = {"clean": base, "dirty": dirty, "motion": motion}
        if args.controls:
            sources["weak"] = torch.lerp(base, dirty, 1/3)
            random = torch.randn(fixed.shape, generator=torch.Generator().manual_seed(args.seed + 11)).cuda()
            sources["random"] = base.clone()
            sources["random"][:, :, :p] += random * (rms(dirty[:, :, :p] - fixed) / rms(random))
        groups = {"base": (0, 0), "half": (.5, 0), "full": (1, 0), "gated": (1, .003)}
        cases = {(g, k): hist.read(value, strength, threshold=threshold)
                 for g, (strength, threshold) in groups.items() for k, value in sources.items()}
        # Identical bypass and full-strength inputs need only one forward.
        keys = {}
        for g, k in cases:
            key = (g, k)
            if g == "gated":
                key = ("base" if cases[g, k] is sources[k] else "full", k)
                assert torch.equal(cases[key], cases[g, k])
            keys[g, k] = key
        raw = predict(f, net, h3, {k: cases[k] for k in dict.fromkeys(keys.values())},
                      audio, payload, vm, am, args.sigma, p)
        pred = {k: raw[key] for k, key in keys.items()}
        x0 = {key: base[:, :, p:] - args.sigma * vel[:, :, p:] for key, vel in pred.items()}
    assert torch.equal(fixed, z[:, :, -12:])
    metrics = {}
    ref_motion = x0["base", "motion"] - x0["base", "clean"]
    for g in groups:
        clean = x0[g, "clean"]
        delta = x0[g, "dirty"] - clean
        response = x0[g, "motion"] - clean
        metrics[g] = dict(sensitivity=float(rms(delta)), seam=float(rms(delta[:, :, :1])),
                          projection=float((response * ref_motion).sum() / ref_motion.square().sum()),
                          cosine=float(F.cosine_similarity(response.flatten(), ref_motion.flatten(), dim=0)),
                          target_error=float(rms(clean - target[:, :, p:])),
                          clean_shift=float(rms(clean - x0["base", "clean"])),
                          input_shift=float(rms(cases[g, "clean"][:, :, :p] - fixed)),
                          residual=float(rms(cases[g, "dirty"][:, :, :p] - fixed)))
        for k in ("weak", "random"):
            if k in sources:
                metrics[g][k] = float(rms(x0[g, k] - clean))
        if g == "gated":
            metrics[g]["active"] = [k for k in sources if keys[g, k][0] == "full"]
    return dict(clip=args.clip.name, seed=args.seed, sigma=args.sigma, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma", type=float, default=.75)
    parser.add_argument("--controls", action="store_true", help="Also test 10% gain and matched RMS random noise")
    args = parser.parse_args()
    args.side = 16
    sys.path.insert(0, str(probe.ROOT.parents[1]))
    import comfy.ldm.minimax.model as h3

    torch.set_num_threads(4)
    print(json.dumps(run(args, h3), indent=2, allow_nan=False))
