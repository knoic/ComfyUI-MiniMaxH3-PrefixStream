# Fixed-Camera Talking Head Continuation: 10+2 History Replacement (Root Appearance + Recent Motion)

[简体中文](ROOT_HISTORY_REFRESH_CN.md)

2026-12-22 · Huang Rong single-speaker talking head · Research prototype `refresh` · Not mounted in production nodes

For newer versions see [Refresh V2 Step-Wise Replacement & Benchmarks](REFRESH_V2_EN.md) and [Ref2V-Latent Root Latent Reference](REF2V_LATENT_REFRESH_EN.md). The prefix-contamination note below applies only to the v1 prototype.

**Recommended for further verification on same-camera, same-subject, same-lighting talking heads.** Following an already-blotchy Shot 5, replacing the earlier 10 video latent steps with phase-matched frames from the scene root while keeping the parent's final 2 steps reduced cheek bright spots, sharpened eye contours, and dropped face texture exceedance from `43.44%` to `25.17%` — at the cost of pulling head pose back toward front faster.

This tested **Shot 5 → 6, one seed, and a single replacement only**. Multi-clip repeated replacement, moving cameras, and multi-person shots were not tested. An earlier Shot 7 test used `Fixed Shot Keystone` and cannot prove sustainability for this prototype.

## 1. Constructing the History

The workflow uses 158-frame windows (47 video latent steps): 39f overlap = 12 steps, 119f new = 35 steps. H3 packs 17 frames per 5-step cycle. Because root and parent share identical window length and starting phase, two complete cycles align at matching temporal indices.

| Child Prefix Slot (0-based) | Original Source | 10+2 Source | Purpose |
|---|---|---|---|
| `0–9` | Parent `35–44` | Root `35–44` | Cleaner appearance context |
| `10–11` | Parent `45–46` | Parent `45–46` | Preserve pre-join expression and pose cues |
| Audio history | Parent | Parent | Retain existing audio handover |

"Root" means the first clip of the continuous shot. We take 10 steps near the root's tail, skipping the final 2 steps. **10+2 counts video latent steps**, not 12 video frames. Whole-block substitution carries root pose, background, and lighting along with appearance.

Fixed-shape pseudocode (time is axis 2, 0-based):

```python
# video shape: [B, 24, T, H, W]
history = parent_video[:, :, -12:].clone()
history[:, :, :10] = root_video[:, :, -12:-2]
assert torch.equal(history[:, :, -2:], parent_video[:, :, -2:])
# Build sampling conditioning with `history`; read audio from `parent_audio` per original plan.
# Keep the original parent for stitching, decoding, and lineage tracking.
```

The [experiment script](../tools/hr_ab.py) clones the parent in a separate Clip Bin and overwrites `video[:, :, -12:-2]`. A second Picker supplies sampling context only to the Applier, while Decoder and Saver `clip_context` still point to the original parent. Verified bit-identical replacement against the root and bit-identical last-2 steps and audio against the parent; saved child prefix differed from the experiment copy by max ~`1.19e-7`.

**Archive note**: This prototype saved the substituted overlap inside the child's full latent. Direct export must join via the lineage and drop duplicated prefixes; decoding the saved child solo can flash root frames. Production integration restores the true prefix and verifies continuous decoding. Sequence length and DiT forwards remain unchanged; the prototype adds file-copy/read overhead (unbenchmarked).

## 2. Shot 6 Comparison Results

All four arms share the same degraded Shot 5, prompt, and seed, evaluated across the first 119 new frames. Lower face exceedance and seam diff warrant closer look, though final judgement depends on identity, expression, lip sync, and motion.

| Method | Exceeded / Valid Positions | Face Exceedance | Seam Grayscale Diff | Median Next-8-Frame Diff |
|---|---:|---:|---:|---:|
| Base · raw 39f history | 331 / 762 | 43.44% | 5.80 | 3.61 |
| `key` · Fixed Shot Keystone | 285 / 754 | 37.80% | 5.51 | 3.20 |
| `short` · 5f inherited only | 348 / 728 | 47.80% | 5.81 | 2.82 |
| **`refresh` · root 10 steps + parent 2 steps** | **145 / 576** | **25.17%** | **5.08** | **3.06** |

Base vs. `refresh` differs by **18.27 percentage points** (~42.1% relative drop on this ratio only). Spot checks at `+0.33s`, `+2.50s`, and `+4.58s` show fewer cheek bright spots and cleaner eyeliner in `refresh`, with visible head-angle difference already at `+0.33s`. Spoken words remain intelligible by ear; A/V sync offset was not measured.

### How to Read the Metrics

1. The [stats script](../tools/hr_short.py) runs QR decomposition on the linear RGB approximation matrix to obtain orthonormal basis `U`, projecting video latent `x` into `xUUᵀ` and residual `z = x − xUUᵀ`. Residuals also hold geometry and motion, not pure defects. This projection is evaluation-only; generation swaps all 24 channels directly.
2. On the root's `-12:-2` slice, projected spatial gradients are split into 8 quantile bins, saving each bin's 90th-percentile `||z||`. All arms share identical root thresholds. Inside fixed face box `y=10:22, x=15:24`, we report exceedance across the lowest 4 bins ("positions" = time × row × col).
3. Valid position counts varied across arms. Checking the **451 shared low-gradient spatiotemporal positions**: Base `197/451` (`43.68%`), `key` `163/451` (`36.14%`), `short` `224/451` (`49.67%`), `refresh` `106/451` (`23.50%`) — same ranking, though fixed coordinates cannot track head motion.
4. The [review script](../tools/hr_review.py) computes full-frame grayscale MAE (`0–255`) between the parent's final PNG and the child's first new video frame (smaller seam diff can also reflect reduced motion). `short` produced 153 new frames, so comparison sliced at latent step 37 (vs. step 47 for others) before taking `-12:-2`; reading the end of `short` directly yields `36.63%` at a different timestamp.

## 3. Reproduction

| Item | Verified Setting |
|---|---|
| Resolution & FPS | 608 × 832, 24 fps, single-speaker bust, fixed camera |
| Model | `Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors` |
| LoRA | `dmad_minimax_h3_4step_full_critic_comfyui.safetensors`, strength `0.8` |
| Sampling | Euler / simple 6 steps + `ExtendIntermediateSigmas` cosine 1 step in `0–0.8` (7 total), video/audio shift `12 / 3` |
| Ref & Seed | `huangrong_sheet.jpg`, Shot 6 seed `624105` |
| Continuation | Native Masked AV, 39f, Anchor Off, `tail_noise_aug=0`, `spectral_clamp_strength=0`, `dit_feature_guard=0.55`, `ref_lighting_balance=1.6` |
| Attention & Audio | SLA sparsity `0.8`, Heavy Enforcement, Auto audio, Match Video Handover |
| Dialogue | “挂在窗前，海风一吹，就能听见清脆的声音。” |

Local paths are relative to the ComfyUI root. Full API graph saved at `output/minimax_h3_bins/HR_AB_refresh_6/trial.json` (contains local copy paths). Output artifacts:

| File | Purpose |
|---|---|
| `output/HR_AB_refresh_6/before_after.mp4` | Left Base / right `refresh`, includes last 1s of Shot 5; audio = parent + `refresh` |
| `output/HR_AB_refresh_6/part06_00001-audio.mp4` | 119 new frames with native speech |
| Plugin dir `output/HR_Snap7/ab6_refresh.mp4` | 4-arm time-aligned silent face crop, same order as results table |

**Review existing outputs only** (from plugin root; reads local Clip Bin and previews without queuing jobs):

```powershell
$py = '../../../venv312/Scripts/python.exe'
& $py -X utf8 -B tools/hr_review.py 6 key short refresh
```

**Re-sample** (only with local dependencies ready and non-existent target project; requires running ComfyUI on `8188`, `output/h3_00856.png` read by [hr_minute.py](../tools/hr_minute.py), ref image, checkpoints, custom nodes, and `HR_Minute_6plus1_control` lineage + original Shot 6; refuses to overwrite existing project):

```powershell
& $py -X utf8 -B tools/hr_ab.py refresh 6
```

## 4. Validation & Fallback Before Production Integration

- **Scope**: Start with fixed-camera same-scene shots, 39f overlap, matching resolution and phase. Prototype picked the root by sorting local clip IDs; production must trace `parent_clip_id`, stop at scene cuts, and expose only pre-cut history to branches.
- **Skip conditions**: Root clip itself, direct child of root, insufficient history, missing root, or phase mismatch — all keep original history. Turn off substitution on large head turns, push/pull, occlusion, subject entry/exit, or outfit/lighting shifts. Bridges and Mask Edit remain unverified.
- **Next minimal trial**: Continue Shot 7 solely off this `refresh` Shot 6 and compare matched-seed against Base Shot 7, plus a one-shot control (replace on Shot 6 only) to check whether every clip needs intervention. Inspect ±0.5s around seams, head orientation, blinks, lip sync, audio, and background stability.
- **Stop criteria**: Stop the branch if visible front-snap, identity jumps, lip dropouts, or blotch recurrence appear. After short chains pass, test new seeds/scenes, then 60s continuous speech.
