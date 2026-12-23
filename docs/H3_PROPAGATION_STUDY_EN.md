# Huang Rong Continuation Study · How Historical Texture Affects New H3 Frames

[简体中文](H3_PROPAGATION_STUDY_CN.md)

Follow-up study: [Motion & Appearance Dual-Path Prototype](DUAL_PATH_EN.md), including motion-response and texture-sensitivity comparisons at two denoising timesteps.

2026-12-18 · Round-2 research based on PrefixStream v2.3.1. Production sampling logic was not modified.

**Conclusion: Keep current defaults and pause promoting weak smoothing as the preferred upgrade.** The previous [local perturbation experiment](ADAPTIVE_CONTINUATION_EN.md) compared latents directly before and after filtering. Here we push the perturbation through all 50 real DiT blocks and measure its impact on newly generated video predictions. On both shots, replacing the old guard with weak smoothing did not reduce this impact. Restoring historical `V` alone produced an especially large deviation. The next iteration prioritizes limiting how early layers read anomalous history and auditing numerical precision separately.

## What the Experiment Can Answer

Two distinct handover states were selected from Huang Rong Route A: Shot 6's tail has `22/24` channels exceeding `1.02×` the root spectral baseline, whereas Shot 8 (tight close-up) has `0/24`. Archived Shots 7 and 9 were used to reconstruct the next window inputs using true prefixes, reference images, and audio, with fixed seeds `42` and `115` (not the original generation seeds).

- **Weights and scope**: RTX 4080, original workflow `PRISM INT8 ConvRot` weights dequantized per layer, BF16 main path. Reuses local ComfyUI H3 layout, embeddings, time modulation, `DiTBlock`, and output head with the original 4,015 image-reference tokens. Video uses the center `16×16` latent (`12` prefix steps + `10` new steps, covering 73 frames). Center cropping alters global framing and sequence ratios.
- **Controlled variables**: Uses archived new regions as targets with fixed flow-matching noise at `σ_video=0.75` (audio mapped via `12/3` shift, hard audio prefix fixed). Feeds both the unmodified history and history with flat-region 3×3 residuals amplified by `0.30 × residual × clip((flat−0.45)/0.25, 0, 1)` into the same model. Prefix perturbation RMS was `0.08457` and `0.04934`.
- **Simplifications**: Zero text length, retaining original image condition. No LoRA, no SLA, no activation quantization, and no Auto audio feathering. Retains the 8-layer prefix hidden guard and 13-layer reference weighting on a fixed dense attention path. Stops after reading `x0` — no spectral clamp, `OUTER_SAMPLE`, multi-step sampling, or decoding. Archived logs did not record per-layer backends, so original kernel hits remain unknown.
- **Primary metric**: Within each method, compare paired runs via `S = RMS(x0_dirty − x0_clean)` over newly generated positions only (smaller means less sensitivity to this perturbation). Seam column checks the first new latent step; audio column measures new audio velocity diff — neither directly scores perceptual quality. Also records `target_error` (vs. archived target) and `vs_clean` (vs. unperturbed default). Because preserving motion requires reading history, minimizing `S` alone is not the goal.

## 1. Localizing the Propagation Path

For each layer, prefix `K` and `V` from the unperturbed branch were cached and written back into identical tokens of the perturbed branch (`K` controls matching; `V` carries read content). This affected all queries at that layer while replacing only video-prefix rows. Live inference has no clean copy; this group serves purely to expose mechanism.

| Write-Back Condition | 6→7 `S` | 8→9 `S` |
|---|---:|---:|
| None (default) | 0.09628 | 0.06928 |
| All layers `K` only | 0.09477 | 0.07174 |
| All layers `V` only | 0.20581 | 0.17503 |
| All layers `K` and `V` | 0 | 0 |
| Layers 0–9 `K+V` | 0.08459 | 0.06292 |
| Layers 10–19 `K+V` | 0.10875 | 0.06957 |
| Layers 20–29 `K+V` | 0.11379 | 0.08053 |
| Layers 30–39 `K+V` | 0.14100 | 0.10158 |
| Layers 40–49 `K+V` | 0.08838 | 0.06685 |

**Do not repair `K` and `V` independently.** Restoring `V` alone inflated `S` to `2.14×` and `2.53×` of default, likely because perturbed matching disagreed with clean values or altered prefix self-evolution. Full `K+V` restoration returning `0` is a sanity check, not proof that real drift can be eliminated.

**Early and mid/late layers behave differently.** Paired `K+V` restoration at layers `0–9` lowered `S` by `12.1%` and `9.2%`, whereas layers `30–39` *raised* `S` by `46.4%` and `46.6%`, suggesting abrupt mid-network history swaps conflict with formed hidden states. This does not justify removing existing layer 30–39 patches, since history replacement and attention re-weighting are distinct interventions.

## 2. Which Practical Adjustments Actually Help

Delta relative to default `S` (negative reduces sensitivity). Reference weight `1.0` keeps the exact same dense compute path as `1.6`. Weak smoothing replaces the legacy hidden guard; all other rows retain default guards. The weak-smoothing row runs unconditionally to measure post-trigger effect without simulating trigger gating.

| Change | 6→7 | 8→9 | Observation |
|---|---:|---:|---|
| Disable prefix hidden guard only | +1.6% | +1.2% | No stable benefit observed |
| Flat-region weak smoothing copy, 0.05% budget | +3.4% | +5.4% | Pause replacing default |
| Tail noise aug `0.03` | +12.1% | +4.9% | Seam sensitivity also increased |
| Tail noise aug `0.06` | +3.3% | +19.6% | Not recommended as a general preset |
| Ref weight `1.0` | +7.2% | −1.5% | Inconsistent direction |
| Ref weight `2.2` | −0.1% | −0.8% | Seam sensitivity rose +5.7%, +6.6% |
| Additional 1.6× ref tilt at layers 0–9 | +2.1% | +5.1% | Ideal write-back gains ≠ boosting ref weight |

Shifts relative to archived targets were tiny (e.g., `6→7` dirty `target_error`: default `0.38567` vs. weak smooth `0.38631`; `8→9`: `0.32296` vs. `0.32335`). Sample and seed counts cannot prove weak smoothing always hurts, yet offer no basis to change defaults.

## 3. Precision Must Be Controlled Independently

Scaling the same perturbation down by `1/128` gave input RMS ~`0.000661` and `0.000385`. Three dequantization/compute paths were compared on the identical INT8 checkpoint. `FP32` uses 32-bit float tensors without recovering pre-quantization weights. The hybrid row keeps BF16 sublayers, converts residual streams to BF16 at sublayer entries, accumulates gated residuals in FP32, and converts back before final projection.

| Compute Path | 6→7 Tiny `S` | 8→9 Tiny `S` | 6→7 Full `S` | 8→9 Full `S` |
|---|---:|---:|---:|---:|
| BF16 | 0.04758 | 0.04190 | 0.09628 | 0.06928 |
| BF16 + FP32 residual accum | 0.04187 | 0.03241 | 0.10328 | 0.06432 |
| FP32 | 0.00462 | 0.00374 | 0.09721 | 0.06332 |

FP32 dropped tiny-perturbation deviation by ~`90%` and `91%`, while full-amplitude sensitivity shifted `+1.0%` and `−8.6%`. Upgrading residual accumulation alone reduced tiny deviation by ~`12%` and `23%` with mixed full-amplitude signs. A separate FP16 test hit non-finite activations at layer 19 and was aborted/excluded (this does not imply production workflows overflow).

**This is NOT a 90% perceptual quality gain.** It shows tiny input perturbations trigger very different numerical responses across compute paths: under BF16, the tiny-perturbation response already equals `49%` and `60%` of the full-amplitude response. That is neither a random error bar nor proof that historical residuals amplify at that rate per clip; dequantization, projection, and attention kernels all change between paths. Full FP32 cost/VRAM is impractical as a default.

Under FP32 recheck, restoring `V` alone still yielded `S` = `0.20421` and `0.17187`; `6→7` weak smoothing gave `0.09956` (still above `0.09721`). Full paired `K+V` write-back yielded `0` in all four main precision tests and both hybrid tests.

## 4. Next Steps

1. **Current workflow**: Retain hard prefix freeze, `tail_noise_aug=0`, `spectral_clamp_strength=0.55`, `dit_feature_guard=0.55`, `ref_lighting_balance=1.6` as comparison baselines (not proven optimal). Test 4-step LoRA chains separately rather than extrapolating from 20-step results.
2. **Audit real precision paths first**: Log weight format, activation/residual dtypes, SLA and LSE layer hits, per-step sigmas, and runtime during live sampling. Check repeated identical forwards, then test ± micro-perturbations, structural shifts, and exposure shifts across early/mid/late precision upgrades. Adopt mixed precision only when micro-noise drops while structural response and visual quality hold.
3. **Next attention test changes only how new video reads**: Sample a small subset of new queries in layers `0–9`, logging attention shares on old prefix, last 2 steps, and original ref, plus anomalous area ratio. Compute outputs using unmodified layer `K, V`. Only under matching framing, persistent old-prefix excess, and sufficient ref attention, test shifting `2%` or `5%` of old-prefix share to original ref (`δ = min(r × p_old, 0.1 × p_ref)`, output delta `δ × (o_ref − o_old)`, both normalized within group). Skip first new step, last 2 steps, text, audio, and ref queries. Bypass on low confidence, no ref image, or unavailable kernels. Measure perf cost first.
4. **Decide on rendered output**: Compare `6→7`, `8→9`, and `1→2` from shared parents with 3 seed sets each, original prompts, and full resolution. Reject if motion-compensated skin luma/chroma anomalies do not drop, seams worsen, or lip sync degrades. Only then run 60/120s closed loops per the [adaptive continuation protocol](ADAPTIVE_CONTINUATION_EN.md). Single-step results on two crops with one seed each cannot promise long-term gains.

### Related Work

[Reference Forcing](https://arxiv.org/abs/2611.21559) combines region matching, distillation, and value correction; testing isolated `V` write-back alone cannot refute that joint method. [Head Forcing](https://arxiv.org/abs/2605.14487) motivates measuring attention head roles per layer and head. [What to Cache](https://arxiv.org/abs/2612.04959) notes history itself can carry error. All three target autoregressive video models, whereas PrefixStream recomputes joint A/V attention per window without an isomorphic cross-clip KV cache.

## 5. Reproduction and Raw Data

[Experiment script](../tools/probe_h3_propagation.py) · [84 deduplicated measurement rows](h3_propagation_results.csv). Requires compatible ComfyUI, `comfy_kitchen`, CUDA, PRISM INT8 ConvRot model, and single-image-ref Clip Bin directory (read-only; prints JSON to stdout). Run from plugin root pointing `$model` to your local checkpoint. Duplicate baselines were merged when matching to 8 decimal places.

```powershell
$py = '../../../venv312/Scripts/python.exe'
$model = 'E:/模型/models/unet/Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors'
$bin = '../../output/minimax_h3_bins/黄蓉'
$tool = 'tools/probe_h3_propagation.py'
$main = 'K V KV band0 band10 band20 band30 band40 off_clean off_dirty flat_clean flat_dirty'.Split(' ')
$compare = 'tiny aug3_clean aug3_dirty aug6_clean aug6_dirty neutral_clean neutral_dirty boost_clean boost_dirty early_clean early_dirty'.Split(' ')
foreach ($id in 7,9) {
    $clip = (Get-ChildItem -LiteralPath $bin -Directory -Filter "*_Shot$id").FullName
    $seed = if ($id -eq 7) { 42 } else { 115 }
    & $py -B $tool $model $clip --seed $seed --variants @main
    & $py -B $tool $model $clip --seed $seed --variants @compare old recent before20 after20
    & $py -B $tool $model $clip --seed $seed --fp32-residual --variants tiny KV
    if ($id -eq 7) {
        & $py -B $tool $model $clip --seed $seed --fp32 --variants tiny V KV flat_clean flat_dirty
        & $py -B $tool $model $clip --seed $seed --variants before10 after10 before30 after30 before40 after40
    } else {
        & $py -B $tool $model $clip --seed $seed --fp32 --variants tiny V KV
    }
}
```

`old/recent` write back prefix excluding the last 2 steps vs. last 2 steps only. `beforeN/afterN` target layers `< N` vs. `>= N`; `bandN` targets the 10 layers starting at `N`. `off` disables the legacy guard; `flat` replaces it; `aug3/aug6` add `0.03/0.06` noise; `neutral/boost/early` correspond to `1.0`, `2.2`, and early extra ref tilt. `tiny` scales perturbation down by `128`; `clean` means unperturbed; `dirty` means full perturbation. CSV `perturbation_rms` records each group's full perturbation scale (`tiny` divides by 128). Every `clean` row has `sensitivity=0` by definition; use `vs_clean` to compare shifts on untouched inputs.
