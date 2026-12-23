"""Single-step CUDA diagnostic for a curve-based MiniMax H3 INT8 ConvRot model.

Runs a cropped, text-free AV reconstruction with the archived image reference.
No model downloads, sampling loop, VAE or Clip Bin writes. Pass --help for usage.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.h3_grid import steps_for_frames, latent_steps_to_pixel_frames
from pipeline import anchor_sink as guard

DUAL = {"dual10": .10, "dual35": .35, "dual70": .70,
        "late0": 0., "late10": .10, "late35": .35, "late70": .70}
REPLAY = {"chord2": 2, "chord7": 7, "random2": 2, "chord0": 0}
CYCLE = ("dc25", "dcneg", "cycle25")
GROUPS = ("flat", "off", "aug3", "aug6", "boost", "neutral", "early", *DUAL, *REPLAY, *CYCLE)


def parent_noise(args, p, randomized):
    """Reproduce a standard Comfy video-first CPU noise draw. No prior trajectory is stored."""
    info = json.loads((args.clip / "meta.json").read_text(encoding="utf8"))
    parent = info["parent_clip_id"]
    if not parent or Path(parent).name != parent or parent in (".", ".."):
        raise ValueError("Expected a direct continuation")
    with safe_open(args.clip.parent / parent / "latent.safetensors", framework="pt") as f:
        source = f.get_tensor("video").float()
    with safe_open(args.clip / "latent.safetensors", framework="pt") as f:
        prefix = f.get_tensor("video")[:, :, :p].float()
    if not torch.allclose(source[:, :, -p:], prefix, atol=1e-5, rtol=0):
        raise ValueError("Source must end in the actual hard prefix")
    seed = args.seed + 12345 if randomized else args.parent_seed
    if seed is None:
        raise ValueError("Pass --parent-seed from the previous RandomNoise node")
    noise = torch.randn(source.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
    y, x = [(n - args.side) // 2 for n in source.shape[-2:]]
    return noise[:, :, -p:, y:y+args.side, x:x+args.side].contiguous().cuda()


def replay_prefix(video, mask, noise, sigma, keep):
    """Use a shared flow-time chord on older rows and leave recent rows frozen."""
    count = noise.size(2) - keep
    if count <= 0:
        return video, mask
    z, m = video.clone(), mask.clone()
    z[:, :, :count].lerp_(noise[:, :, :count], sigma)
    m[:, :, :count] = 1
    return z, m


class _Packed(Exception):
    """Stop before the final head so a single streamed block can serve all variants."""


def load_weights(module, f, prefix=""):
    """Keep at most one DiT block's weights on CUDA. No activation quantization."""
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

    state = {}
    for name, dst in module.state_dict().items():
        key = prefix + name
        value = f.get_tensor(key)
        if value.dtype == torch.int8:
            config = json.loads(bytes(f.get_tensor(key.removesuffix("weight") + "comfy_quant").tolist()))
            if config["format"] != "int8_tensorwise" or not config["convrot"]:
                raise ValueError("Only ConvRot int8_tensorwise weights supported")
            params = TensorWiseINT8Layout.Params(
                scale=f.get_tensor(key + "_scale").cuda(), orig_dtype=dst.dtype,
                orig_shape=dst.shape, convrot=True, convrot_groupsize=config["convrot_groupsize"])
            value = TensorWiseINT8Layout.dequantize(value.cuda(), params)
        state[name] = value.to("cuda", dst.dtype)
    module.load_state_dict(state, assign=True)
    module.requires_grad_(False)


def rms(x):
    return x.float().square().mean().sqrt()


def inputs(args, h3):
    meta = json.loads((args.clip / "meta.json").read_text(encoding="utf8"))
    p = steps_for_frames(int(meta.get("minimax_prefix_frames") or 0))
    if not p or p < 5 or meta.get("minimax_video_start_step") or meta.get("bridge_original_clip_id"):
        raise ValueError("Select a full phase-zero continuation with a video prefix >= 5 steps")
    with safe_open(args.clip / "latent.safetensors", framework="pt") as f:
        if "minimax_image_ref_1" in f.keys():
            raise ValueError("This diagnostic expects exactly one image reference")
        v, a, ref = [f.get_tensor(k).float() for k in ("video", "audio", "minimax_image_ref_0")]
    if v.shape[:2] != (1, 24) or a.shape[:3] != (1, 32, 2) or ref.shape[:3] != (1, 24, 1):
        raise ValueError("Expected one H3 AV sample and one image reference")
    t, side = p + 10, args.side
    if t > v.shape[2] or not 8 <= side <= min(v.shape[-2:]) or side % 2:
        raise ValueError("Need ten new video steps and an even crop fitting the source")
    y, x = (v.shape[-2] - side) // 2, (v.shape[-1] - side) // 2
    clean = v[:, :, :t, y:y+side, x:x+side].contiguous()
    audio = a[..., :round(latent_steps_to_pixel_frames(t) * 5 / 3)].contiguous()
    ref_info = dict(kind="image", latent_h=ref.shape[-2], latent_w=ref.shape[-1])
    layout = h3.PackedLayout(0, t, side, side, audio.shape[-1], refs=[ref_info])
    payload = dict(layout=layout, cond_video_latents=[ref], seed=args.seed)
    g = torch.Generator().manual_seed(args.seed)
    video = clean.clone()
    video[:, :, p:] = torch.lerp(clean[:, :, p:], torch.randn(clean[:, :, p:].shape, generator=g), args.sigma)
    _, fine, flat = guard._split_smooth_fine_and_flat_mask(clean[:, :, :p])
    mask = ((flat - 0.45) / 0.25).clamp(0, 1)
    delta = 0.30 * fine * mask
    corrupted = video.clone()
    corrupted[:, :, :p] += delta
    audio_sigma = h3.time_shift_sigma(args.sigma, 12, 3)
    ap = round(meta["minimax_prefix_frames"] * 5 / 3)
    am = torch.ones_like(audio[:, :1])
    am[..., :ap] = 0
    audio = torch.lerp(audio, torch.randn(audio.shape, generator=g), am * audio_sigma)
    vm = torch.ones_like(video[:, :1])
    vm[:, :, :p] = 0
    return p, clean.cuda(), [video.cuda(), corrupted.cuda()], audio.cuda(), payload, vm.cuda(), am.cuda(), rms(delta).item()


def flat_copy(video, p):
    x = video[:, :, :p]
    _, fine, w = guard._split_smooth_fine_and_flat_mask(x)
    area = F.avg_pool3d(w, (1, 5, 5), 1, (0, 2, 2), count_include_pad=False)
    gain = 0.082 * ((w - 0.52) / 0.18).clamp(0, 1) * ((area - 0.625) / 0.08).clamp(0, 1)
    gain[:, :, -4:] *= x.new_tensor([0.67, 0.33, 0, 0]).view(1, 1, 4, 1, 1)
    delta = -fine * gain
    out = video.clone()
    out[:, :, :p] += delta * (0.0005 * rms(x) / rms(delta).clamp_min(1e-9)).clamp_max(1)
    return out


def replace_prefix(k, v, span, cache, mode):
    """Counterfactual replacement is limited to inherited video rows."""
    _, _, start, end, first_end = span
    for key, tensor in (("K", k), ("V", v)):
        rows = tensor[:, :, start:end]
        if mode == "save":
            cache[key] = rows.clone()
        elif mode in ("old", "recent"):
            cut = -2 * (first_end - end)
            section = slice(None, cut) if mode == "old" else slice(cut, None)
            rows[:, :, section].copy_(cache[key][:, :, section])
        elif key in mode:
            rows.copy_(cache[key])


def dual_path(out, q, k, v, span, strength):
    """Transfer older history mass to appearance and motion independently per head/query."""
    ra, rb, start, end, first_end = span
    frame = first_end - end
    split = end - 2 * frame
    if not (0 < strength <= 1 and frame > 0 and 0 <= ra < rb <= start < split and first_end < q.size(2)):
        return out
    out = out.clone()
    for lo in range(first_end, q.size(2), 64):
        sl = slice(lo, lo + 64)
        scores = q[:, :, sl].float() @ k.float().transpose(-1, -2) * q.size(-1)**-0.5
        prob = scores.softmax(-1)

        def read(a, b):
            w = prob[..., a:b]
            mass = w.sum(-1, keepdim=True)
            return mass, (w @ v[:, :, a:b].float()) / mass.clamp_min(1e-12)

        old, history = read(start, split)
        ref, appearance = read(ra, rb)
        recent, motion = read(split, end)
        # Preserve the first new step, then ramp up appearance over three steps.
        steps = (torch.arange(lo, lo + prob.size(2), device=q.device) - end) // frame
        mix = (steps.float() / 3).clamp_max(1).view(1, 1, -1, 1)
        da = torch.minimum(old * strength * mix, ref * .5)
        dm = torch.minimum(old * strength * (1 - mix), recent * .5)
        out[:, :, sl] = out[:, :, sl].float() + da * (appearance - history) + dm * (motion - history)
    return out


def attention(attn, x, rope, h3, span, cache, mode, balance, dual):
    n = x.shape[0]
    q, k, v = attn.qkv_proj(x).view(1, n, 3, 56, 128).unbind(2)
    h3.comfy.quant_ops.ck.rms_rope_split_half_(
        q, k, rope, attn.q_norm.weight, attn.k_norm.weight,
        epsilon=attn.q_norm.eps, rot_dim=rope.shape[-3] * 2)
    q, k, v = [z.transpose(1, 2) for z in (q, k, v)]
    ref_start, ref_end, start, end, first_end = span
    replace_prefix(k, v, span, cache, mode)
    if balance is not None:
        ki = torch.arange(ref_start, ref_end, device=x.device)
        ci = torch.arange(start, end, device=x.device)
        out = guard._balanced_attention_group(q, k, v, ki, ci, balance, (first_end, n))
        if out is None:
            raise RuntimeError("LSE is unavailable, refusing to mix backends in this probe")
    else:
        out = F.scaled_dot_product_attention(q, k, v)
    if dual:
        out = dual_path(out, q, k, v, span, dual)
    return attn.out_proj(out.transpose(1, 2).reshape(n, -1))


def intervention(name, i):
    if name == "clean":
        return "save"
    if name in ("K", "V", "KV", "old", "recent"):
        return name
    if name.startswith("before"):
        return "KV" if i < int(name[6:]) else ""
    if name.startswith("after"):
        return "KV" if i >= int(name[5:]) else ""
    if name.startswith("band"):
        start = int(name[4:])
        return "KV" if start <= i < start + 10 else ""
    return ""


@torch.inference_mode()
def run(args, h3):
    p, target, video, audio, payload, vm, am, mag = inputs(args, h3)
    layout = payload["layout"]
    rows = (args.side // 2) ** 2
    va = next(a for a, _, k in layout.segments if k == "video")
    ra, rb = next((a, b) for a, b, k in layout.segments if k == "ref_img")
    span = (ra, rb, va, va + p * rows, va + (p + 1) * rows)
    names = ["clean", "dirty"] + args.variants
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    text = torch.empty(1, 0, 5376, device="cuda", dtype=dtype)
    timestep = torch.tensor([1000 * args.sigma], device="cuda")
    cycled = {}
    for name in names:
        group, _, source = name.partition("_")
        if group in CYCLE and source not in cycled:
            if p != 12 or source not in {"dirty", "clean"}:
                raise ValueError("Cycle diagnostic expects 39 frames and clean / dirty pairs")
            if __package__:
                from . import probe_cycle_residual as cycle
            else:
                import probe_cycle_residual as cycle
            if not cycled:
                vae = cycle.load_vae(args.vae)
            history = video[int(source == "dirty")][:, :, :p]
            cycled[source] = cycle.encode(vae, cycle.decode(vae, history))
    if cycled:
        del vae

    class PackedProbe(h3.MiniMaxH3Model):
        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            self.context = (t_emb, mod_segments)
            if self.result is None:
                self.packed = h
                raise _Packed
            return self.result

    with safe_open(args.model, framework="pt") as f:
        net = PackedProbe(num_layers=0, token_refiner_num_layers=0, adaln_curve_grid=1025,
                          time_embed_dim=8, dtype=text.dtype, device="meta", operations=torch.nn)
        load_weights(net, f)
        rope = h3.rope_rotation_table(net.rope_freqs(layout.position_ids, text.device), text.dtype)

        def forward(z, mask):
            return net._forward([z, audio], timestep, text, transformer_options={},
                                minimax_payload=payload, denoise_mask=mask, audio_denoise_mask=am)

        states = {}
        contexts = {}
        noise_cache = {}
        replay_noise = {}
        net.result = None
        for name in names:
            z = video[0 if name == "clean" or name.endswith("_clean") else 1]
            if name.endswith("tiny"):
                z = torch.lerp(video[0], video[1], 1 / 128)
            if name.endswith("motion"):
                z = video[0].clone()
                x = z[:, :, p-2:p]
                shifted = torch.cat((x[..., :1], x[..., :-1]), -1)
                x.lerp_(shifted, x.new_tensor([.25, .5]).view(1, 1, 2, 1, 1))
            mask = vm
            group = name.split("_")[0]
            if group in CYCLE:
                once = cycled[name.split("_")[1]]
                z = z.clone()
                if group == "cycle25":
                    z[:, :, :p-2].lerp_(once[:, :, :-2], .25)
                else:
                    z[:, :, :p] = cycle.shift_mean(z[:, :, :p], once, .25 if group == "dc25" else -.25)
            if group in REPLAY:
                randomized = group == "random2"
                if randomized not in replay_noise:
                    replay_noise[randomized] = parent_noise(args, p, randomized)
                z, mask = replay_prefix(z, vm, replay_noise[randomized], args.sigma, REPLAY[group])
            if name.startswith("aug"):
                strength = int(name.split("_")[0][3:]) / 100
                z, mask = guard._apply_tail_noise_augmentation(
                    z, vm, z[:, :, :p].cpu(), p, args.sigma, strength, args.seed, noise_cache)
            if name.startswith("flat"):
                z = flat_copy(z, p)
            try:
                forward(z, mask)
            except _Packed:
                states[name] = net.packed.float() if args.fp32_residual else net.packed
                contexts[name] = net.context
        trace = {}
        for i in range(50):
            block = h3.DiTBlock(5376, 56, 128, 14336, 8, 1e-5, 1e-5, apply_silu=False,
                                adaln_dtype=torch.float32, dtype=text.dtype, device="meta", operations=torch.nn)
            load_weights(block, f, f"blocks.{i}.")
            if args.fp32_residual:
                # Keep the running sum and gates in FP32, both sublayers in BF16.
                def cast_input(module, inputs):
                    return (inputs[0].to(dtype),)
                for norm in (block.norm1, block.norm2):
                    norm.register_forward_pre_hook(cast_input)
            cache = {}
            for name, h in states.items():
                # Late variants share the first 40 blocks with the corresponding
                # baseline. The blocks update h in-place, so clone at the fork.
                if name.startswith("late") and i < 40:
                    continue
                if i in guard.CONTEXT_HF_DAMP_BLOCK_INDICES and not name.startswith(("flat", "off")):
                    guard._damp_context_tokens_hf(h, layout, p, 0.55)
                mode = intervention(name, i)
                balance = None
                if i in guard.LIGHTING_BLOCK_INDICES:
                    balance = 2.2 if name.startswith("boost") else 1.0 if name.startswith("neutral") else 1.6
                if i < 10 and name.startswith("early"):
                    balance = 1.6
                group = name.split("_")[0]
                dual = 0.
                if group.startswith("dual") and i < 10:
                    dual = DUAL[group]
                if group.startswith("late") and i >= 40:
                    # Replace the legacy tilt in these blocks, keeping its dense backend.
                    if balance is not None:
                        balance = 1.0
                    dual = DUAL[group]

                def attn(x, rope_freqs, transformer_options):
                    return attention(block.attn, x, rope_freqs, h3, span, cache, mode, balance, dual)
                states[name] = block(h, *contexts[name], rope, attention=attn)
            if i == 39:
                for name in states:
                    if name.startswith("late"):
                        states[name] = states[name.split("_")[1]].clone()
            if i % 10 == 9 or i == 0:
                new = slice(span[3], None)
                trace[i] = float(rms(states["dirty"][new] - states["clean"][new]) / rms(states["clean"][new]))
                if not torch.isfinite(states["dirty"]).all():
                    raise ValueError(f"Nonfinite hidden activations at {i}")
                print(f"Block {i} of 49 complete", file=sys.stderr, flush=True)
            del block
    pred, sound = {}, {}
    for name, h in states.items():
        net.result = h.to(dtype)
        # New rows use the same timestep in every group, including augmentation.
        v, a = forward(video[0], vm)
        pred[name] = video[0][:, :, p:] - args.sigma * v[:, :, p:]
        sound[name] = a[..., round(latent_steps_to_pixel_frames(p) * 5 / 3):]
    metrics = {}
    for name, x0 in pred.items():
        base = name.split("_")[0] + "_clean" if "_" in name else "clean"
        diff = x0 - pred[base]
        metrics[name] = dict(sensitivity=float(rms(diff)), seam=float(rms(diff[:, :, :1])),
                             rest=float(rms(diff[:, :, 1:])), target_error=float(rms(x0 - target[:, :, p:])),
                             vs_clean=float(rms(x0 - pred["clean"])),
                             audio_delta=float(rms(sound[name] - sound[base])))
        if name.endswith("motion") and "motion" in pred:
            baseline = pred["motion"] - pred["clean"]
            metrics[name]["cosine"] = float(F.cosine_similarity(diff.flatten(), baseline.flatten(), dim=0))
            metrics[name]["projection"] = float((diff * baseline).sum() / baseline.square().sum().clamp_min(1e-12))
    return dict(clip=args.clip.name, model=args.model.name, sigma=args.sigma, seed=args.seed, parent_seed=args.parent_seed,
                side=args.side, dtype=str(dtype), fp32_residual=args.fp32_residual,
                prefix=p, perturbation=mag, trace=trace, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--sigma", type=float, default=0.75)
    parser.add_argument("--side", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--parent-seed", type=int, help="Previous window's video-first RandomNoise seed")
    parser.add_argument("--vae", type=Path, default=ROOT.parents[1] / "models/vae/minimax_h3_video_vae_fp16.safetensors")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--fp32", action="store_true", help="Use FP32 projections and residuals for a precision check")
    precision.add_argument("--fp32-residual", action="store_true", help="Only accumulate block residuals in FP32")
    parser.add_argument("--variants", nargs="*", default=["tiny", "K", "V", "KV", "old", "recent",
                                                          "before20", "after20", "before30", "after30",
                                                          "off_clean", "off_dirty", "flat_clean", "flat_dirty"])
    args = parser.parse_args()
    valid = {"K", "V", "KV", "tiny", "old", "recent", "motion"}
    valid.update(f"{mode}{n}" for mode in ("band", "before", "after") for n in range(0, 50, 10))
    valid.update(f"{group}_{source}" for group in GROUPS for source in ("clean", "dirty", "tiny", "motion"))
    if not set(args.variants) <= valid or not 0 < args.sigma < 1:
        parser.error("Expected 0 < sigma < 1 and variants from " + ", ".join(sorted(valid)))
    for group in GROUPS:
        if any(group + "_" + v in args.variants for v in ("dirty", "tiny", "motion")) and group + "_clean" not in args.variants:
            parser.error(f"Include {group}_clean alongside {group}_dirty")
    for name in args.variants:
        if name.startswith("late") and name.split("_")[1] not in {"clean", "dirty", *args.variants}:
            parser.error("Include the matching motion or tiny baseline for late variants")
    sys.path.insert(0, str(ROOT.parents[1]))
    import comfy.ldm.minimax.model as h3

    torch.set_num_threads(4)
    print(json.dumps(run(args, h3), indent=2, allow_nan=False))
