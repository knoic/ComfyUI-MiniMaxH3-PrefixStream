# Sequential Continuation Candidate · Testing Whether Corrections Help Using Past Clips

[简体中文](H3_CYCLE_STUDY_CN.md)

**Recommendation: keep the denoising-trajectory candidate and add a rejection-capable selection step first.** This round tested a new candidate operator — using H3 Video VAE round-trip error to correct the spatial mean of historical latents. Results show that shrinking VAE round-trip error does not guarantee a more stable next clip. The historical backtest protocol below is a new design not yet validated on long chains.

## 1. What Two VAE Round-Trips Tell Us

Using Huang Rong Shots `1–11` and `14–19`, we read only the last 39 frames (12 latent steps) of each clip. Let `F(z)=EncoderMean(Decoder(z))`, mapping pixels from `[0,1]` to `[−1,1]` before encoding, and compute `D₁=z−F(z)` and `D₂=F(z)−F(F(z))`. Only the middle 5 complete latent steps and corresponding 17 pixel frames (cropping 16 px borders) are evaluated, since the first cycle lacks left context and the last 2 steps include tail padding.

- Across 17 center `256×256` crops, median `RMS(D₁)/RMS(z)` was `0.399` and the second trip was `0.158`. Median decoded RGB MAE between original and round-tripped frames was `0.00795` (~2/255), and median pixel 3×3 HF RMS ratio was `0.934`. Passing full re-encoded latents straight into the next clip risks texture loss.
- Taking the spatial mean of `D₁` (keeping one constant per timestep/channel) accounted for a median `60.9%` of energy. Step 5 absolute residual exceeded step 1 on all 17 crops, yet after normalizing by each step's own RMS, only Shot 8 held that ordering among 3 full-res tests — do not assume cycle ends are inherently worse.
- Framing heavily shifts numbers: Shot 8's relative residual dropped from `0.489` (center crop) to `0.220` (full frame). Without a real-footage training-distribution baseline, round-trip error neither proves latent OOD drift nor monotonic growth with clip count.

## 2. Mean-Correction Test Results

Modifying only the copy passed to the next clip: `z' = z + 0.25 × mean_HW(F(z)−z)`, leaving the last 2 steps untouched. Spatial differences remain intact inside latent space, though nonlinear decoding still requires pixel checks.

| Full-Res 768×1024 | Constant Energy Share | Round-Trip Error Drop | Pre/Post RGB MAE | HF RMS Ratio |
|---|---:|---:|---:|---:|
| Shot 6 | 76.6% | 15.13% | 0.00106 | 1.003 |
| Shot 8 | 60.9% | 12.76% | 0.00117 | 0.993 |
| Shot 19 | 75.1% | 15.60% | 0.00128 | 1.013 |

Error drop is `1−RMS(z'−F(z'))/RMS(z−F(z))`, measuring internal round-trip consistency only. See [20-row VAE dataset](h3_cycle_residual.csv) and [probe script](../tools/probe_cycle_residual.py). `center_phase` maps to phases `0–4` in absolute RMS; `relative` logs per-step relative values only on full-res rechecks. `mae_rgb` measures full round-trip delta; `shift_mae` measures mean-only shift delta.

### Next-Clip Prediction

Reusing the [H3 propagation probe](../tools/probe_h3_propagation.py) setup (PRISM INT8 dequantized per layer, BF16, 50 layers, no text, original image ref + audio, center `16×16` latent, `σ=0.75`, single step, one seed per shot; mean recomputed on crop, **no full-frame DiT recheck here**): `target_error` is clean prediction RMS diff vs. archived child latent (which contains fixed sampling noise). Propagation delta measures relative change in new-region prediction deviation after amplifying flat-region HF history by 30% (negative is better; neither metric directly scores visual quality).

| Child | Candidate | Target Error | Perturb Sensitivity | Propagation Δ |
|---|---|---:|---:|---:|
| Shot7 | Original | 0.38302 | 0.09628 | 0.00% |
| Shot7 | Mean `+25%` | 0.38062 | 0.10519 | 9.25% |
| Shot7 | Mean `−25%` | 0.38296 | 0.10356 | 7.56% |
| Shot7 | Full delta `+25%` | 0.38243 | 0.10231 | 6.26% |
| Shot9 | Original | 0.32344 | 0.06928 | 0.00% |
| Shot9 | Mean `+25%` | 0.32251 | 0.07088 | 2.31% |
| Shot9 | Mean `−25%` | 0.32105 | 0.06819 | -1.57% |
| Shot9 | Full delta `+25%` | 0.32551 | 0.07688 | 10.96% |

[Raw prediction CSV](h3_cycle_prediction.csv). Mean `+25%` trimmed `target_error` slightly on both shots while *increasing* texture-perturbation propagation. Negating the sign showed no consistent cross-shot gain either. **Do not enable fixed mean correction or trigger re-encoding based on large round-trip residuals.**

## 3. Better Candidate · Run One Past-Segment Backtest Inside the Current Shot

When generating B, A is already finalized. Run a cheap backtest over a short motion that already happened inside A to verify a candidate does not disturb normal motion. Candidates are Original and the [denoising-trajectory method](SEQUENTIAL_HISTORY_EN.md) (Original can always win). Backtesting rejects harmful edits; matching already-degraded history does not prove quality recovery.

1. **Use only existing history**: For 158/39f workflows, A adds 35 steps; the last 22 steps form a 73-frame mini-window. Zero-indexed, take A's `[25,37)` as simulated prefix and `[37,47)` as the 34 known target frames. A's true tail handed to B (`[35,47)`) is used only after decision. Requires retaining two denoising predictions over A's final 22 steps in memory (previous 12-step buffers were insufficient). Source assets stay untouched.
2. **Fix sampling conditions**: First check whether the real tail shows anomaly signals; if not, pick Original immediately. Otherwise, run one `x0` recovery on the simulated prefix using A's prompt, image ref, identical sub-window noise, and noised known target. Compare Original vs. trajectory under identical sigma and backend (optionally forcing the candidate during diagnosis to record magnitude). Skip borrowing the result if framing, motion, or anomaly type mismatch between simulated prefix and real tail.
3. **Separate recovery from side effects**: Clean input checks seam initial motion and color/exposure; inject mild texture gain plus horizontal shift to test joint recovery. Estimate repeatability on held-out clips, accepting the candidate only when propagation drops beyond noise without hurting clean motion or detail. Requiring clean + dirty runs for both arms adds ≥ 4 mini-window forwards (potentially costly on 4-step runs); keep research-only first, then crystallize offline rules to eliminate online backtesting.
4. **True out-of-sample check required**: Select strictly from A's data, lock the choice, then generate B alongside a matched-seed control B and continue both to C and D. Confirm backtest predictions actually correlate with real visual gains before shipping; drop the selector if not. Always fall back to Original on opening clips, scene cuts, insufficient history, missing legacy predictions, or model switches.

Background: [Robust Dreamer](https://arxiv.org/abs/2605.30855) discusses repeated RGB round-trips degrading history; [Cycle-World](https://arxiv.org/abs/2607.11836) constrains drift with backward prediction. This backtest predicts strictly forward in time — no backward model and no future frames from B. Neither paper validated this exact protocol.

## 4. Reproduction Commands

```powershell
$py = '../../../venv312/Scripts/python.exe'
$model = 'E:/模型/models/unet/Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors'
$bin = '../../output/minimax_h3_bins/黄蓉'
$shots = (1..11 + 14..19) | ForEach-Object { "Shot$_" }
& $py -B tools/probe_cycle_residual.py $bin --shots @shots
& $py -B tools/probe_cycle_residual.py $bin --full --shift --shots Shot6 Shot8 Shot19
foreach ($id in 7,9) {
    $clip = (Get-ChildItem -LiteralPath $bin -Directory -Filter "*_Shot$id").FullName
    $seed = if ($id -eq 7) { 42 } else { 115 }
    & $py -B tools/probe_h3_propagation.py $model $clip --seed $seed --variants dc25_clean dc25_dirty dcneg_clean dcneg_dirty cycle25_clean cycle25_dirty
}
```
