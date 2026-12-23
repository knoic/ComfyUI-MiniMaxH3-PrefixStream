# Strictly Sequential Continuation · Review of H3 Long-Video Papers & Huang Rong Replay

[简体中文](H3_PAPERS_TAIL_PC_CN.md)

**Prioritize testing methods that edit only the history copy and cap a few anomalous directions, keeping the denoising-trajectory method as control.** Both satisfy strict A → B finality without rewriting old clips or needing future frames. Current evidence only ranks experimental priorities; it cannot claim any single method eliminates long-chain degradation.

## 1. Research Directly Targeting H3

[RH-H3 Infinite, arXiv:2612.24571v2, 2026-12-16](https://arxiv.org/abs/2612.24571) is the closest preprint this round. The authors train a custom 4-step self-generated-history distilled MiniMax H3 33B model: 37 video latent steps per window (7 inherited, 30 new) — equivalent in this plugin to 124f window / 22f overlap / 102f new. Huang Rong's `158/39` and `158/56` setups must be validated separately.

### Distinguish where correction occurs

[Section 7, Tables 12–15](https://arxiv.org/html/2612.24571v2#S7) label input-history correction `C` and pre-writeback correction of newly generated output `G`. `C` affects only the copy seen by the model, whereas `G` affects both the output clip and future inheritance. Table 12 (141 windows; lower = closer to corresponding opening-window location, not direct sharpness):

| Setting | New-Region Covariance Dist | Handover Covariance Dist | Handover Correlation Dist |
|---|---:|---:|---:|
| No C, no G | 0.10536 | 0.10738 | 0.08696 |
| C only | 0.09330 | **0.10126** | 0.08132 |
| G only | 0.08769 | 0.10832 | 0.08090 |
| C and G | **0.08778** | 0.10762 | **0.08018** |

- `C` only cut tail covariance distance by ~5.7%. Combining `C` and `G` cut new-region covariance distance by 16.7% while slightly raising tail covariance distance; different metrics pick different winners. The authors also note Laplacian variance fell under combined `C+G`, so softening cannot be excluded.
- Switching `G`'s reference to the opening window's last 7 steps reduced tail covariance distance in all 4 short chains while identity similarity rose in 2 and fell in 2. That experiment altered `G`'s reference, not `C`'s. Each 10-minute ablation ran a single trajectory, as the [authors note](https://arxiv.org/html/2612.24571v2).
- Fixed-camera `Y3` added the first-scene ref only on calls 2–4. All 11 Table 16 seams stayed under their jump threshold (`0.968` corner SSIM), using a different adapter suited as a fixed-camera option — do not copy directly to Huang Rong push/pull/turns.
- The [author repo](https://github.com/RH-RunningHub/RH-H3-Infinite)'s single-GPU 768p example takes ~20.5–21.6 GiB. Do not extrapolate 8×5090 real-time speeds to one 4080; statistical operations can be ported independently without changing weights.

### Verified source-code discrepancies

Inspecting public commit `cb4f6e3` — [physics.py](https://github.com/RH-RunningHub/RH-H3-Infinite/blob/cb4f6e3d01d327bd8443e7eb4dc94bedb7ae3c35/rh_infinite/common/physics.py#L43-L91), [live/topologies.py](https://github.com/RH-RunningHub/RH-H3-Infinite/blob/cb4f6e3d01d327bd8443e7eb4dc94bedb7ae3c35/rh_infinite/h3_infinite/live/topologies.py#L553), and [serve/adapters/h3_adapter.py](https://github.com/RH-RunningHub/RH-H3-Infinite/blob/cb4f6e3d01d327bd8443e7eb4dc94bedb7ae3c35/rh_infinite/h3_infinite/serve/adapters/h3_adapter.py#L759): both initializations slice the **head** of the opening window (position matching is a separate ablation in the paper). The low-level function defaults to total cap `16.5`, while the higher-level correction entry defaults to `16.3`, matching paper Eq. 8.

## 2. Why Test This Separately in PrefixStream

Existing [anchor_sink.py](../pipeline/anchor_sink.py) already has per-channel spectral clamping, exposure correction, and hidden smoothing. The new variable here is **cross-channel covariance**: even when per-channel energies look normal, coupled channel combinations can amplify jointly.

The [read-only probe](../tools/probe_tail_pc.py) implements the core operation from [Eq. 8](https://arxiv.org/html/2612.24571v2#S5) independently: eigendecompose the root reference's 24×24 covariance, keep the top 8 variance directions untouched, cap each of the remaining 16 directions to `1.10×` reference variance, and cap normalized total energy to `16.3` (attenuating only excess). Keeping top-variance directions does not guarantee protecting motion or identity.

**Local adaptation**: Simulates only the copy handed to the child, interpolating the authors' 7-point weights to the actual overlap length with the last 2 steps forced to `0` (caps hold prior to interpolation). Does not reproduce the paper's mean, std, FFT, noise schedule, training, or `G`. `range` is an extra design: fixing the root-tail eigenbasis, it slides same-length windows across the root in 5-step phase-aligned increments and records per-direction max observed variance as the allowable envelope, aiming to preserve existing camera motion.

### Huang Rong Replay

Read 15 verified handovers across both real lineages, excluding the two self-comparisons directly off Shot 1 (leaving 13 handovers: 9 from the 20-step chain, 4 from the 4-step chain). All arms evaluate against the same-length tail of each chain's root clip using Eq. 14 relative Frobenius distance for covariance and correlation matrices; edit size is `‖Δprefix‖ / ‖prefix‖`.

| Reference Source | Mean Cov Dist | Mean Corr Dist | Corr Dist Improved | Median Edit | Edits > 5% |
|---|---:|---:|---:|---:|---:|
| Unmodified | 0.62325 | 0.52391 | — | 0 | 0 |
| Root `head` | 0.61571 | 0.52821 | 2/13 | 4.13% | 5 |
| Root `tail` | 0.59240 | 0.51458 | 13/13 | 6.01% | 8 |
| Root `whole` | 0.61487 | 0.52027 | 9/13 | 0.77% | 1 |
| Root multi-window `range` | 0.61931 | 0.52282 | 7/13 (6 unchanged) | 0.45% | 0 |

[All 60 grouped records](rh_tail_pc_replay.csv). `tail` shares the evaluation target and naturally scores best, yet edits reach up to `9.66%` — a motion-preservation risk. `range` peaks at `2.55%` edit with only ~`0.21%` mean correlation drop, possibly too conservative (`5%` is illustrative, not a validated safety ceiling). Corrected histories were not fed into live sampling, so these numbers measure input change only, not generated video gains.

## 3. Other Papers Ranked by Applicability

| Paper | Takeaway and Limits |
|---|---|
| [Pathwise Test-Time Correction, Table 4](https://arxiv.org/html/2602.05871v2) | Adds one ref-guided prediction at a chosen step before returning to matching noise level. In Wan 1.3B 30s tests (4→5 forwards), early correction cut boundary t-LPIPS `0.178 → 0.161` while dynamic score dipped `62.5 → 60.2`. Useful cost-value reference, though timestep label `750` does not transfer directly to H3. |
| [Clean Forcing](https://arxiv.org/html/2610.25634v1) | Holds noisy state fixed, swaps only history, and trains a small LoRA to predict the velocity delta. On causal Wan 1.3B 50s tests without real-video training, drift fell `+11.3 → +1.65` (training requires ≥ 48 GB VRAM). First verify cross-seed velocity-delta stability on H3 before considering training. |
| [Rolling Sink](https://arxiv.org/abs/2602.07775) | Evaluates 1- and 5-minute cache policies on Self Forcing and Causal Forcing. PrefixStream recomputes H3 per window without a matching cross-window KV cache; borrow short/long history separation concepts only. |
| [Reference Forcing](https://arxiv.org/abs/2611.21559) | Combines region-matching teacher, dedicated distilled attention branch, and value correction. Prior simple dual-path and isolated `V` write-back tests did not replicate those training conditions. |

## 4. Minimal Decisive Trial

Strictly sequential A → B → C. From identical parents, compare: current default, disabling only post-sample `OUTER_SAMPLE` correction, disabling it plus `range`, and the independent [denoising-trajectory candidate](SEQUENTIAL_HISTORY_EN.md). When disabling only `OUTER_SAMPLE`, retain in-loop clamp, hidden guard, image refs, audio, and SLA (setting `spectral_clamp_strength=0` directly disables both in-loop and outer clamps and fails to isolate the variable). Omit global mean pullback and fixed scene anchors in Round 1.

Test `6→7`, `8→9`, and turn `15→16→17` first with fixed seeds, prompts, and model (each arm consumes only its own parent thereafter; ≥ 3 seed sets per arm). Inspect full-res skin blotches, embroidery, hair, shifts, and lip sync alongside identity consistency and seams. Only after passing should you run 60/120s one-take chains reporting speaking vs. silent windows separately. Reject any policy whose metric gains come with stiffer motion, altered features, or softer detail.

### Reproducing This Read-Only Replay

Run from plugin root. Trailing Shot numbers select paths in this project only; the tool re-verifies real parent-child links (pass explicit parent chains for other projects).

```powershell
$py = '../../../venv312/Scripts/python.exe'
$clips = Get-ChildItem -Directory -LiteralPath '../../output/minimax_h3_bins/黄蓉'
$byShot = @{}
foreach ($clip in $clips) {
    if ($clip.Name -match '_Shot(\d+)$') { $byShot[[int]$Matches[1]] = $clip.FullName }
}
$a = 1..11 | ForEach-Object { $byShot[$_] }
$b = 14..19 | ForEach-Object { $byShot[$_] }
& $py -B tools/probe_tail_pc.py @a
& $py -B tools/probe_tail_pc.py @b
```
