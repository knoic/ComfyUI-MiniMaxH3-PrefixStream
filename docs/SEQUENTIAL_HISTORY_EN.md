# Sequential Continuation Study · Using Parent Denoising Trajectories to Judge Inherited Texture

[简体中文](SEQUENTIAL_HISTORY_CN.md)

2026-12-18 · Research prototype; production workflows unchanged. **Strictly sequential: complete A → complete B → complete C.** Previous clips, seam locations, and history lengths remain fixed — no future frames, standalone anchors, or bidirectional write-backs. The next clip reads only information left behind when the parent ran.

## Ruling Out One Confounder First

Using the [native H3 VAE handover probe](../tools/probe_vae_handover.py) on both Huang Rong main chains (15 seams), with local ComfyUI 0.49.0 `MiniMaxH3VideoVAE` and `minimax_h3_video_vae_fp16.safetensors` at full 768×1024 resolution: we decoded the parent's final 7 latent steps alone, then decoded them merged with the child's first 5 new steps (22 and 39 frames). Aligned to the 17-frame cycle, we measured normalized RGB MAE across the last overlap frame and the following frame. This inspects already-generated footage only — **no child data feeds back into parent generation**.

Local standard H3 uses causal convolutions in the encoder and windowed ViT3D decoding in the decoder (reading 7 steps, advancing 5, blending 5 overlap frames into the right tile with weights `0, 0.2, 0.4, 0.6, 0.8`). Earlier descriptions calling the decoder a cross-clip carried convolutional cache were imprecise; the real gain comes from unified chunking and overlap blending. Across 15 seams, median relative frame-diff change was `−0.80%`, and Shot `1→2` shifted from `0.09266` to `0.09267` — still a large jump. Export tweaks alone cannot fix that sample; frame diffs also include real motion. [Full decode data](vae_handover_results.csv)

## Track 1 · Approximating Equal-Noise-Level History

[HiAR](https://arxiv.org/abs/2603.08703) studies passing context at matching noise levels; [FlowLong](https://arxiv.org/abs/2605.20910) coordinates denoising estimates across overlapping windows. Inspired by these works, we tested an order-preserving approximation without reproducing their full algorithms.

Old archives omit intermediate states. Regenerating full-window noise from the parent's `RandomNoise` seed and slicing the tail gives `(1−σ)z_final + σ ε_parent` (inner mask `1`, outer hard freeze) — a straight chord between endpoints, though real solver paths curve. Tested at child `σ=0.75`, preserving the last 2 steps left horizontal-shift response projection on `6→7` and `8→9` at just `0.141` and `0.232`; preserving 7 steps yielded `0.146` and `0.229`. **This chord approximation is abandoned.** In [grouped records](history_chord_results.csv), the digit after `chord` denotes untouched recent steps, and `random2` is an independent-noise control.

## Track 2 · Targeting Only Late-Denoising Texture Spikes

Intuition: if a blotch is already stable at the parent's third-to-last and second-to-last predictions, leave it alone; reduce its influence on the next clip only if it suddenly spikes on the final step. Even when triggered, the parent clip itself is never modified.

1. Generate the parent normally and keep its final two clean predictions `x̂₀ = xσ − σvσ` only for the tail window that future clips might inherit. The child reads them only after the parent finishes.
2. Compare HF residuals `h0, h1, h2` of both predictions and the parent's final latent at identical positions and phases (each minus its 3×3 spatial mean). All three share the same timestamp, avoiding optical-flow alignment.
3. Measure whether texture grows abnormally along the existing direction (`dot` = channel mean inner product followed by 3×3 spatial average; `clip` clamps to `[0, 1]`; `w` = existing flatness, with numerical floor):

```text
P = max(dot(h1,h1), 1e−6)
u = abs(dot(h1−h0,h1)) / P
g = dot(h2−h1,h1) / P
e = clamp(g−u−0.035, 0, 0.30)
D = e × clip((cos(h1,h2)−0.75)/0.20) × clip((w−0.35)/0.35) × h1
```

4. Excluding the last 2 steps at the seam, pass through untouched if `RMS(D) / RMS(prefix) < 0.003`; otherwise subtract `D` only from the prefix copy fed to the child (threshold tuned after observing the first two samples). Video/audio masks and saved files remain untouched.
5. Tested only in an [isolated CUDA prototype](../tools/probe_sequential_history.py). Inside production Euler sampling, both estimates come free from existing forwards. At 768×1024, 12 steps, 24 channels, two FP32 buffers take ~6.75 MiB. Production use must validate parent ID, cut point, and time span, bypassing on mismatch; multi-stage solvers need dedicated handling rather than blindly treating the last two model calls as valid steps.

## Results

All three seams share the same threshold (Shot 11 was added after threshold selection). Entries show sensitivity change vs. unmodified baseline (negative is better); the final column contrasts un-gated full strength vs. gated full strength.

| Continuation | Strong Texture Perturb | First-Step Strong Perturb | Weak Texture Perturb | Random Noise | Isolated Shift Response Projection |
|---|---:|---:|---:|---:|---:|
| Shot7 | -7.62% | -15.46% | -3.56% | 0.00% | 0.879 → 1.000 |
| Shot9 | -15.60% | -19.91% | -3.45% | 0.00% | 0.761 → 1.000 |
| Shot11 | -15.17% | -6.87% | 2.10% | 0.00% | 0.877 → 1.000 |

**Results support testing the "late texture spike" failure mode specifically.** With gating enabled, neither unperturbed inputs nor pure horizontal shifts triggered, keeping projection at `1.000` (the shift touched only the protected last 2 steps, so real camera motion mixed with blotches remains unproven). Random noise also stayed untriggered (`0.00%`). Weak perturbation worsened slightly on Shot 11 (`+2.10%`).

**Limits**: Synthetic perturbation was injected *after* recording predictions along a direction favorable to the estimator. If blotches already existed in both predictions — or stem from identity, geometry, or color drift — the method may miss them completely. None of the three unperturbed samples triggered naturally, so zero real-world degradation removal is proven yet. Parent reconstruction + single-step child probes cannot substitute for live long-chain runs.

**Next validation gate**: Run strictly sequential full-resolution parents in recording mode first to check whether natural triggers align with visible artifacts. Then continue identical parents, prompts, seeds, and schedules with base vs. corrected copies for ≥ 2 more clips while inspecting moving skin, eyelashes, embroidery, and lip sync. Stop upgrading defaults if it never triggers or fires mainly on fabric/hair.

## Reproduction and Constraints

- In [experiment results](sequential_history_results.csv), `base`, `half`, `full`, and `gated` represent unmodified, half-strength, full-strength, and threshold-gated full strength. Identical inputs reuse cached forwards after tensor equality checks; `active` flags triggered cases.
- PRISM INT8 ConvRot dequantized per layer, BF16, 50 layers, archived audio and image refs. Parent reconstructs the last 3 Euler steps on the center `16×16` latent of the final 22 steps (fixing first 7 steps + parent audio, video shift 12) from re-noised archive data — reflecting this *reconstructed trajectory*, not original intermediate predictions.
- After parent completion, the child runs single-step diagnosis at `σ=0.75` with fixed noise and 12 inherited video steps (new region noised from archived target). Keeps legacy ref tilt and hidden guard; omits text, SLA, final spectral processing, and export. Absolute numbers cannot be compared across different parent states.
- `sensitivity`: new `x0` RMS diff under 30% HF amplification vs. clean (`seam`: first new step only); `weak`: 10% amplification; `random`: equal-RMS random noise. `projection`/`cosine`: last-2-step horizontal-shift response vs. baseline. `residual` is measured on input prefix; `target_error` measures clean prediction vs. archived target.
- Local `comfy-mcp` `validate_workflow` on Shot 7 and 9 raw API workflows reported 0 errors (1 unconnected `LoadImage 387` warning each). MCP only validated original graphs; experiments ran standalone without queuing server jobs.

Run from plugin root against read-only archives (adjust paths as needed):

```powershell
$py = '../../../venv312/Scripts/python.exe'
$model = 'E:/模型/models/unet/Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors'
$bin = '../../output/minimax_h3_bins/黄蓉'
& $py -B tools/probe_vae_handover.py $bin
foreach ($sample in @(@(7,42,862705616552915),@(9,115,166093389180901),@(11,813,806384146100397))) {
    $id,$seed,$parent = $sample
    $clip = (Get-ChildItem -LiteralPath $bin -Directory -Filter "*_Shot$id").FullName
    & $py -B tools/probe_sequential_history.py $model $clip --seed $seed --controls
    if ($id -ne 11) {
        $variants = 'chord2','chord7','random2','chord0' | ForEach-Object { "${_}_clean"; "${_}_dirty"; "${_}_motion" }
        & $py -B tools/probe_h3_propagation.py $model $clip --seed $seed --parent-seed $parent --variants motion @variants
    }
}
```
