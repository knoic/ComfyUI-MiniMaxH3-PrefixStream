# Talking Head Mode · Auto Scheduling & Refresh Benchmarks

[简体中文](REFRESH_V2_CN.md)

## Recommended Usage

Select **Talking Head** in `MiniMax H3 Continuation Config`, pick the true parent clip in the Clip Bin Picker, and wire Continuation Applier and your sampler as usual. The Applier traces back along the active branch to the opening clip after the most recent scene cut. If the root clip's tail is trimmed, only alignable history before the cut point is used. If the root clip's head is trimmed (`minimax_video_start_step != 0`), refresh is skipped. No extra Refresh node or accelerator LoRA name is required. Existing `Fixed Shot Keystone` workflows retain legacy behavior until you manually switch presets.

The preset uses Native Masked AV, tail noise `0`, context denoise `0`, spectral clamp `0`, hidden guard `0.55`, reference weight `1.6`, and defaults to the V3-C adaptive policy. Valid user-selected overlaps of 22 frames or more are preserved; selecting the preset switches 5 frames to 39 frames automatically. If manually reverted to 5 frames later, only the 2 seam steps remain and refresh auto-skips. Refresh never forces replacement on opening clips, non-Clip-Bin lineages, unreadable roots, mismatched resolutions, incompatible masks, or unexpected schedules. Mask Edit and two-sided bridges keep their own paths.

### How Auto Adapts

- Computes history step count from the actual overlap, keeps the latest two video latent steps, and fills earlier steps only with complete 5-step cycles that fit inside the scene root. Remaining history stays from the parent if the root is shorter.
- Reads the actual decreasing sigma sequence. Replacement is permitted only after noise drops by 1.5% of the current range. Prediction correction checks low-resolution changes across adjacent predictions and per-phase drift direction. The final prediction is never corrected; longer schedules allocate gain proportionally to relative noise drop, capped at two full-strength corrections total. Zero extra DiT forwards are added.
- Prediction correction activates only when the solver is recognized as single-stage `sample_euler`. Other solvers keep history replacement only; repeated or off-schedule calls disable subsequent prediction correction. Fewer than 4 steps lack enough consecutive predictions for correction. Image quality has not been verified across all LoRAs, solvers, or custom sigma schedules.
- Advanced workflows can use the standalone Refresh node. The Talking Head preset explicitly passes `C`, and a newly added standalone node also defaults to `C + Auto` in the UI. For legacy API graph compatibility, omitting the optional `phase_drift` parameter directly defaults to `Off`. When reproducing experiments, pass `Off` (history refresh only) or `C` (history refresh + prediction correction) explicitly, and select `Auto` or `Legacy 7`. The 7-step notes in the experiment sections below apply only to the original benchmark.
- Local ComfyUI's MiniMax H3 model requires video `batch=1`. Drift statistics are computed per sample, which does not imply batch-generation support. When CFG executes positive and negative passes separately, Auto detects repeated steps and disables subsequent prediction correction while retaining history replacement.

### Auto Preset Benchmarks

Huang Rong Shot 5 → 6, 608×832, seed `624105`, Euler / simple; all three runs generated 119 new frames with `0.0` max error on the archived video prefix.

| Accelerator Setup | Window / Overlap | Refresh Starts | Drift Corrections | Tail Exc |
|---|---|---|---|---:|
| DMAD 4 steps | 141 / 22 | Step 2 | Step 3 | 19.75% |
| DMAD 6+1 steps | 158 / 39 | Step 2 | Steps 5, 6 | 13.71% |
| Ref2V Turbo 8 steps | 175 / 56 | Step 3 | Step 7 | 17.63% |

The 6+1 video and audio latents match the original V3-C archive bit-for-bit. Because window and LoRA setups differ across rows, this table verifies adaptation rather than ranking LoRAs. Schedules of 20, 30, and 50 steps were checked via scheduling unit tests only.

### How to Read the Measurements

The tests below use single-speaker Huang Rong close-ups at 608×832, 24 fps. V1 replaces old history on every step, V2 replaces by denoising phase, and V3-C adds persistent drift correction on top of V2. [Node code](../pipeline/refresh_v2.py) · [Auto scheduling](../pipeline/refresh_auto.py)

Face exceedance takes the 24 video latent channels, subtracts the orthogonal projection onto the linear RGB approximation, and measures the residual vector magnitude. Using the root tail `-12:-2`, projected gradients are binned into 8 quantiles, each given a 90th-percentile threshold. We measure what fraction of positions inside the face box `y=10:22, x=15:24` falling into the lowest 4 gradient bins exceed their bin threshold. Tail statistics use the same 10 steps. Because subject motion and the algorithm itself affect this metric, do not treat it directly as a perceptual quality score.

## Wiring

After restarting ComfyUI to load the plugin, add **MiniMax H3 Refresh V2** under `MiniMaxH3 / Experimental`. Existing workflows do not enable it automatically.

1. Select the true parent clip with the original Picker and wire Continuation Applier normally: Native Masked AV, 39 frames, Anchor Sink Off, tail noise `0`, video context denoise `0`, spectral clamp `0`. Keep the existing hidden guard `0.55` and reference weight `1.6`.
2. Connect Applier `MODEL` and target `LATENT` to V2's `model` and `target`. Use a second Picker explicitly set to the untrimmed same-scene opening clip and connect its latent to `scene_root`. Do not choose "auto latest" or an empty initial clip. Root and parent should match in size, phase, and framing; re-select manually after scene cuts.
3. Connect V2's output `MODEL` to BasicGuider. Keep the scheduler on the Applier model and the sampler on the Applier target latent. Saver and Decoder `clip_context` must always come from the true parent clip. Save using `SamplerCustomAdvanced`'s first `output`; V2 does not restore `denoised_output` archives.
4. `first_step` is 1-based and `last_step` is inclusive (`0` means through the final step). In Auto mode, `first_step` sets the earliest step eligible for replacement.

## Implementation Scope

- In the standard 39-frame overlap configuration with a long-enough root, the wrapper replaces the first 10 steps while preserving the last 2 video steps and original audio input. Other overlaps follow the full-cycle rule above. After sampling finishes, the true target's entire history prefix is written back into the sampler result. Opening clips are untouched.
- With `match_window` off, the root tail `-12:-2` is used. When on, all phase-aligned 10-step contiguous windows are scored by comparing the 2 steps immediately after them against the parent's final 2 steps: global framing (0.25), upper-center region (0.60), and temporal difference in that region (0.15). No face recognition or automatic scene-cut detection is performed, so true pose matches are not guaranteed.
- `gap_frames` shifts RoPE coordinates only on replaced steps: the first 10 step coordinates remain fixed while subsequent video and the entire target audio shift later. 51 frames correspond to 85 time units without lengthening the clip. Verified only for standard single-speaker reference generation; do not combine with bridges, Mask Edit, windowed sampling, or other positional offsets.

## Huang Rong Shot 5 → 6, seed `624105`

| Condition | Face Exceedance | Median Eye-Region Rotation Drift vs. Base |
|---|---:|---:|
| Base | 43.44% | Reference |
| v1 | 25.17% | 3.37° |
| Steps 2–7 | 25.30% | 0.91° |
| Steps 3–7 | 32.97% | 0.10° |
| Steps 3–7, matched 30:40 | 35.89% | 0.43° |
| Steps 3–7, 51-frame gap | 37.33% | 0.21° |

Recommended defaults: `first_step=2`, `last_step=0`, `match_window` off, `gap_frames=0`. All four V2 runs archived with `0.0` max prefix error. Rotation drift is fitted from optical flow around the eyes over the first 24 frames and reflects in-plane tilt only. Single-run numbers do not establish long-chain stability.

## Follow-up Experiments: Dynamic 12 Steps & Root Window Selection

Using the same Shot 5 and seed `624105`, rerunning original V2 produced video and audio latents identical bit-for-bit to the previous run.

- **A**: Enables `full_middle` (restricted to 7-step schedule, `first_step=2`, `last_step=0`, `gap_frames=0`). Root steps fed per denoising forward are `0, 10, 10, 10, 12, 12, 10`, with remaining positions from the true parent. The last 2 history steps are swapped temporarily to the root only on forwards 5 and 6; audio input is unchanged.
- **C**: Turns `match_window` off and sets `root_start` (0-based multiple of 5; default `-1` keeps the original rule). Offline scoring across 8 contiguous windows selected start `10`. Because scoring relied on a fixed Huang Rong face box and decoded previews, the node only accepts a manually specified start and never auto-reads project video.
- **A+C**: Enables both `full_middle` and `root_start=10`, taking root indices `10–21` during full replacement steps.

Offline scoring standardized candidates and weighted texture exceedance (35%), eye Laplacian std (15%), local grayscale similarity to root median template (15%), similarity of the 5 frames following the window to the parent's final frame (25%), and temporal stability (10%). These are proxy metrics: the fixed box is pose/lighting-sensitive and temporal stability favors smaller motion, so they cannot replace visual identity/quality checks.

| Branch | Face Exceedance | Common 485 Locations | Eye Rotation Drift | Seam Frame Diff |
|---|---:|---:|---:|---:|
| V1 | 25.17% | 25.57% | 3.37° | 5.08 |
| V2 Step 2 | 25.30% | 26.19% | 0.91° | 5.30 |
| A | 24.14% | 25.15% | 0.85° | 5.95 |
| C | 27.59% | 27.01% | 1.51° | 4.44 |
| A+C | 27.47% | 27.42% | 1.57° | 7.04 |

Common locations are the intersection of low-gradient masks across all five rows. All three new runs had `0.0` max prefix error. A trimmed texture exceedance slightly at the cost of higher seam difference (missing the 20% target). C reduced seam difference but increased pose drift. V2 defaults were retained; these findings cover only one continuation.

## V3 Experiments: Canceling Shared Drift by Temporal Phase

Control is V2 with `phase_drift=Off` explicitly set, using 158f window / 39f history, Euler 6+1 steps, `first_step=2`, `last_step=0`, `root_start=-1`, with `match_window`, `full_middle`, and gap disabled. Note that V3's A/B/C are distinct from the dynamic-schedule / window-selection experiments above.

- **A** adjusts only the first 10 steps of true parent history, keeping the latest 2 steps without substituting root content.
- **B** keeps true parent history and adjusts video predictions at steps 5 and 6. **C** layers B onto V2 starting at step 2.
- The [estimator](../pipeline/refresh_drift.py) aggregates full-frame channel means across the 5 temporal phases. When more than two cycles exist, cycles deviating far from the component median are down-weighted. It projects out the RGB approximation subspace and compares against the root's first 45 steps. Both root and child contain the face; this is not an isolated background predictor.
- In B/C, newly generated prediction `x0 = x − σv` is computed from step 3 onward. Adjustment requires consecutive prediction drift cosine ≥ 0.75 per phase. Correction RMS equals 60% of the excess over `0.015`, capped at `0.14` per phase. The first 2 new steps are skipped, followed by a 5-step ramp-in. Only video velocity is modified, though audio can still be affected indirectly through joint attention.

| Shot 6 | All 35 New Steps Exc | Handover First 10 Steps Exc | Eye HF Std | Seam Frame Diff |
|---|---:|---:|---:|---:|
| Base | 47.55% | 43.44% | 3.11 | 5.80 |
| V2 | 33.03% | 25.30% | 4.01 | 5.30 |
| V3-A | 44.37% | 40.55% | 3.08 | 5.63 |
| V3-B | 31.13% | 25.88% | 3.06 | 5.96 |
| V3-C | 22.73% | 13.71% | 4.08 | 5.37 |

Shot 7 used seed `624106` and the next spoken line; both branches continued from their own Shot 6 without borrowing intermediate frames from Base.

| Shot 7 | All New Steps Exc | Handover First 10 Steps Exc | Eye HF Std | Seam Frame Diff |
|---|---:|---:|---:|---:|
| Base | 51.42% | 55.20% | 3.06 | 5.22 |
| V2 | 31.18% | 28.31% | 4.14 | 7.02 |
| V3-C | 19.48% | 16.55% | 4.20 | 7.27 |

All five new samples kept archived prefixes bit-exact. Across both continuations, V3-C beat V2 on exceedance. V3-C's full-clip exceedance fell from `22.73%` to `19.48%`, while tail exceedance rose from `13.71%` to `16.55%`. This alone does not prove ultra-long-chain stability. C is the active Talking Head preset, though universal superiority over Off across all scenes is unestablished.

Across the intersection of low-gradient positions in Shot 6 (1,842 spatiotemporal locations including V1), V2 and V3-C recorded `33.44%` and `22.80%` exceedance. Eye HF uses the root eye template across 119 preview frames and takes the median local grayscale high-pass std; it is sensitive to blinking, sharpening, and compression. B lowered latent exceedance yet still showed visible blotches, so metric shifts must not be read as perceptual improvement percentages.

## Pixel-Domain Review & Seam Risk

The short chain and the [50-second demo export](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/download/v2.7.0/HuangRong_50s.mp4) come from separate experiments. The demo regenerated from the opening shot and ran nine consecutive continuations in Talking Head mode.

**Short chain**: Uses the parent's final PNG and the child's preview video. Normalized seam ratio divides the full-frame grayscale MAE at the handover by the median of the next eight adjacent-frame differences. Values near `1` match surrounding motion; avoid reading ratios when the denominator approaches zero.

| Branch | Shot 6 Seam Ratio | Shot 7 Seam Ratio | Shot 7 Blurred | Shot 7 Flow-Warped | Cheek Band Energy Shot 6 / 7 |
|---|---:|---:|---:|---:|---:|
| Base | 1.61 | 2.45 | 2.98 | 3.16 | 37.28 / 44.45 |
| V2 | 1.76 | 2.82 | 3.24 | 3.13 | 15.65 / 14.32 |
| V3-C | 1.81 | 2.90 | 3.35 | 3.22 | 15.24 / 13.74 |

Even after σ=3 px Gaussian blur on both frames, group differences on Shot 7 remained. Aligning the next frame to the previous frame via Farnebäck optical flow brought group ratios closer together. Motion likely contributed, though flow errors, occlusion, and PNG-vs-MP4 encoding differences also play roles, so ratios alone cannot prove zero micro-jumps.

Using the root eye template to locate left and right 32×32 grayscale cheek patches, we kept frames where all three branches matched at ≥ 0.60 (110 frames on Shot 6, 104 on Shot 7), subtracted the weighted mean, applied a Hann window, computed radial band energy at 8–32 px wavelengths, and took the temporal median of the two-cheek mean. V3-C measured ~2.7% and ~4.0% lower than V2. Real texture, shadows, and pose affect energy, so lower is not universally better; the largest gap occurs between Base and V2.

**50-second talking-head export**: Measured directly on continuously decoded `HR_TalkingHead_50s/HuangRong_50s.mp4`. Seam ratios for Shots 2–10 were `1.19, 1.71, 0.60, 1.86, 1.69, **2.33**, 1.02, 1.63, 0.90`. The peak occurred at 31.375s (Shot 7 entry), `1.88` after flow warping. The final three seams did not climb further. Because later segments include head shakes, palm-on-cheek gestures, and turns, motion-driven pixel deltas should not all be labeled degradation. No paired full-length `Off` chain exists for this run.

**Mathematical boundary**: Subtracting a constant vector `d` from a sample group changes mean-squared energy by `−2〈mean(z), d〉 + ‖d‖²`. Only subtracting the group's own mean guarantees the `−‖mean(z)‖²` identity. This implementation applies root-relative per-phase drift, clamping, and temporal ramp-in followed by further denoising, so local threshold exceedance is not mathematically guaranteed to decrease.

## Ref2V-Latent Root Reference (2026-12-22)

Building on v2.7.0, [pipeline/ref2v_latent_inject.py](../pipeline/ref2v_latent_inject.py) slices a phase-0-aligned clean video latent from the current scene root inside `Continuation Applier` (`12` steps when `target_t <= 42`, else `7` steps) and appends it to `minimax_refs` as a non-timeline reference. No prompt edits or VAE round-trips occur; `nodes.py` enables it for all modes except `Off (Default)` and auto-skips when an external `ref_video` is detected.

- **Single-clip Shot 5→6**: Without `PhaseDrift`, cheek 8–32 px energy was `13.94` (Base `37.04` / V2 `15.51` / V3-C `15.05` / frontend `Ref2V` `15.39`), 21D tail exceedance `24.16%` (still above V3-C), eye HF `4.49`, eye rotation `0.73°`, seam ratio `1.41`, time `125s`; the `move` sample showed no visible framing snap-back (`112s`).
- **50-second 10-shot same-root comparison** (`HR_TalkingHead_50s_ref2v` vs. `v2.7.0`): On Shots 2–7 and 9–10, cheek 8–32 px energy beat `v2.7.0` on every shot (mean `13.60 → 11.55`, ~-15.1%); eye HF beat `v2.7.0` on Shots 2–9 (lower on Shot 10: `5.19 → 4.50`); peak seam ratio dropped `2.328 → 1.932` (mean `1.436 → 1.371`); `prefix_max_err = 0.0`. All figures come from the single-scene Huang Rong sample; see [REF2V_LATENT_REFRESH_EN.md](REF2V_LATENT_REFRESH_EN.md) for details and limits.

## v2.8.0 Quiet-Window Selection & Closed-Loop 21D Integration

1. **Quiet root window selection (`select_quiet_window`)**: [`pipeline/refresh_v2.py`](../pipeline/refresh_v2.py) adds `select_quiet_window(root_video, root_audio, span=10, energy_ratio_threshold=1.35, min_delta=0.02)`. When `root_start` is unset and `match_window` is off, it compares audio RMS between the default root-tail window and all phase-0 candidate windows; if the default tail is noticeably louder (`last_rms > 1.35 * best_rms` and delta `>= 0.02`), it selects the quietest window as the video prefix source to reduce lip-vs-audio prefix conflicts.
2. **`Auto` audio mode respects `audio_feather_ticks = 0`**: Without an external `ref_audio`, `Talking Head` and `One-Take` are no longer silently overridden to a 4-tick (100 ms) boundary redraw, reducing garbled or muffled starts; `Off` and other modes retain legacy compatibility.
3. **Full Talking Head pipeline**: The v2.8.0 Talking Head preset chains `RefreshV2` (quiet window) + `PhaseDrift C` + `Ref2V-MultiKey` + in-loop `Uni21D` ([`pipeline/uni21d_spectral_anchor.py`](../pipeline/uni21d_spectral_anchor.py)) + zero-cost Closed-Loop 21D ([`pipeline/closed_loop_21d_anchor.py`](../pipeline/closed_loop_21d_anchor.py)) + `root_photo_anchor(1.0, ramp=4)`, achieving stable 50-second convergence at `+0.0s` overhead (`mean_L2=0.0407`, `full_exc=17.21%`, `seam_warp=1.058`). Full 5-way table: [REF2V_LATENT_REFRESH_EN.md](REF2V_LATENT_REFRESH_EN.md#35-v273--v280-closed-loop-21d-anchor-and-50-second-5-way-comparison).
