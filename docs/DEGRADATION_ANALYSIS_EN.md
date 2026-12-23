# Long-Video Continuation Degradation Analysis: From Continuous VAE Decoding to Closed-Loop 21D Anchoring (v2.0 – v2.8.0)

[简体中文](DEGRADATION_ANALYSIS_CN.md)

Visual and audio degradation in MiniMax H3 long-video continuation falls into two categories:
1. **Decoding Boundary Degradation (largely resolved in v2.0)**: Soft clip openings, luminance/color-temperature jumps, background breathing, and audio seam pops.
2. **Generative Feedback Drift (DiT sampling side)**: Skin blotches, banding on flat backgrounds, or gradually coarsening detail after multiple continuation rounds.

This document records the root causes of both issues, the core v2.0 solution, and the diagnostic path for DiT-side texture drift.

---

## 1. Core v2.0 Breakthrough: Combined Latent Continuous Decoding Eliminates Most Degradation

> Special thanks to [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) for pinpointing segmented VAE seam issues in [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3), and to [sfumato-ai/tela](https://github.com/sfumato-ai/tela) as reference for continuous multi-window decoding and chunked BigVGAN Halo audio decoding.

### Why does per-clip independent decoding degrade severely?

- **Video side (causal 3D VAE cold start)**: MiniMax H3's video VAE relies on causal convolutional feature states from preceding timesteps. Decoding each clip independently from a zero state starves opening frames of temporal context, producing softer detail and luminance/tone drift that become visible periodic breaks once concatenated.
- **Audio side (BigVGAN slice discontinuities)**: Decoding audio per clip and concatenating in the waveform domain easily introduces phase jumps, loudness steps, or light pops at joins.

### The two-tier combined decoding design in v2.0

1. **Full-chain / range continuous export (`MiniMax H3 Clip Bin Lineage Decode`)**:
   - Automatically detects each clip's actual overlap steps along the storyline (compatible with mixed `5 / 22 / 39f` chains) and losslessly stitches them in **AV latent space** into one continuous long latent.
   - Runs a **single continuous Video VAE decode** pass so temporal context runs unbroken, eliminating cold-start boundaries between clips.
   - Uses **chunked BigVGAN Halo decoding** for audio (`256 core + 32 halo` ticks, cropping edges before exact splicing, followed by global peak normalization) to keep VRAM bounded with zero seam pops.
   - Even when exporting a single clip, automatically pulls adjacent clips as context Halo before decoding and cropping.
2. **Real-time single-clip context preview (`MiniMax H3 Context AV VAE Decode`)**:
   - Automatically prepends the **full previous clip latent** before decoding each newly sampled clip, then crops strictly by `session` to output only the new frames and audio, freeing live previews from cold-start boundaries.

---

## 2. DiT Sampling-Side Texture Drift: How Error Propagates

Once VAE decoding boundary artifacts are gone, if skin blotches or flat-background banding still appear over very long chains (5+ clips), focus on **spatial texture error feedback accumulation on the DiT sampling side**.

This can be approximated locally as `next_error ≈ A × history_error + new_error`:
- Copying the previous clip's tail directly in latent space avoids repeated VAE round-trips, yet the copied latent itself may already carry slight high-frequency texture deviations from the previous sampling pass.
- Native hard masking guarantees prefix values are not overwritten, but does not teach the model to recognize and remove minor blotches already inside the prefix.
- Fixed original-image references (`minimax_refs` / `identity_latent`) primarily maintain long-term identity and appearance consistency; they cannot guarantee pixel-level cancellation of generative feedback accumulation.

Related research: Both [Self Forcing](https://arxiv.org/abs/2506.08009) and [Stable Video Infinity](https://arxiv.org/abs/2510.09212) identify the distribution gap between "clean training history" and "erroneous generated history" as the primary cause of autoregressive long-video drift.

---

## 3. Diagnostic Checklist Matrix

| Candidate Cause | How to Check and Isolate |
| :--- | :--- |
| **Per-clip independent VAE decoding (solved by v2.0)** | Confirm the workflow uses `Context AV VAE Decode` (preview) and `Clip Bin Lineage Decode` (export) instead of legacy `VAEDecode + TrimPrefix`. |
| **Historical texture error feedback** | Branch from the same clean opening clip and inspect whether flat solid backgrounds or the same skin patch coarsen over 5+ rounds. |
| **Few-step distilled / Turbo LoRA texture bias** | Fix source clip, reference image, and seed, then compare base standard-step model vs. accelerated LoRA; avoid mismatched step counts/CFG. |
| **Motion / depth reference misalignment** | For a 124-frame clip with 22-frame overlap, the next reference window should start at frame 102 rather than 124 so RGB / Depth / Audio share the same window. |
| **Video recompression or display scaling** | Compare uncompressed PNGs against the final MP4; if blotches already exist in the PNG, the video encoder is not responsible. |
| **Quantization precision** | Compare different quantization builds under identical settings; note this plugin does not use DiT KV cache, so KV quantization is unrelated. |

---

## 4. Built-in Controlled Experiments & Diagnostic Tools

### 1. Soft Prefix Mask Experiment (`video_context_denoise`)

`MiniMax H3 Continuation Config` exposes an optional experimental parameter `video_context_denoise` (default `0.0`, native hard freeze):
- `0.0`: Video prefix mask is 0 (completely frozen).
- Greater than `0.0` (e.g., `0.03 / 0.06`): Applies a light soft mask to the video prefix so the model can subtly refine inherited history (audio mask stays independent; H3 quantizes masks internally at `1/256` granularity).

> Treat this strictly as a single-variable A/B knob; values set too high can weaken join continuity.

### 2. Dedicated Continuation Refinement Model (`continuation_model`)

`MiniMax H3 Continuation Applier` accepts an optional `continuation_model` input: the opening clip uses the primary `model`, and continuations (whenever `context_latent` is present) automatically switch to `continuation_model`. Use ComfyUI's native `LoraLoaderModelOnly` to mount community anti-burn/refinement LoRAs (such as [H3 Anti-Burn LoRA](https://huggingface.co/Imagineer13/H3-Anti-Burn-LoRA)) for controlled comparisons.

### 3. Local Spatial-Band Drift Measurement (`tools/analyze_texture_drift.py`)

Reads raw exported PNGs and measures luma and chroma spatial-band energy across identical ROIs (`2–8`, `8–32`, and `32–128` pixel wavelengths):

```powershell
python tools/analyze_texture_drift.py clip1.png clip3.png clip5.png --roi 20 20 180 180
```

Coordinate order is `LEFT TOP RIGHT BOTTOM`. Pick static, solid backgrounds or skin regions with comparable pose and lighting, and combine numbers with visual inspection.

---

## 5. Removed & Rejected Approaches

- **Removed `reference_noise` (cleaned up in v2.0)**: Early versions tried injecting ramped pixel-space noise into the prefix before re-encoding, but it added extra VAE round-trip overhead, yielded unstable image gains, and risked hurting audio via joint A/V attention; removed in v2.0.
- **No forced matching to frame-1 statistics**: Latent channels mix semantic features rather than raw RGB; framing and lighting changes naturally alter statistics, and forced normalization easily causes severe color shifts.
- **No default blur/beauty re-encoding on the prefix**: Introduces additional VAE round-trip distortion and loses authentic detail.
- **No ungrounded implicit frame-1-to-`ref_img` promotion**: The plugin preserves all user-supplied native `minimax_refs` image groups strictly without disguising generated frames as external image references.

---

## 6. Audio Distortion Troubleshooting

1. Keep the default `audio_feather_ticks = 0` and `Match Video Handover` to prevent feathering from redrawing boundary audio.
2. Always export with `Clip Bin Lineage Decode`'s chunked BigVGAN Halo decoding to avoid loudness steps and pops from legacy pixel/waveform hard cuts.
3. If even a single directly decoded clip (bypassing stitching) sounds muddy, compare `Masked Prefix` vs. `Native Audio Guide` and base model vs. Turbo LoRA to isolate the sampling side.
4. **Root causes and v2.8.0 fix for talking-head opening/tail gibberish**:
   - **Root causes**: (1) When `RefreshV2` replaced the root video prefix, a loudly speaking default tail easily clashed with the parent's audio prefix; (2) legacy `Auto` audio mode silently overwrote `audio_feather_ticks = 0` with `4` (~100 ms boundary redraw), muddying clip starts; (3) when prompted speech ended early, the model filled trailing silent frames with invented speech.
   - **Fix and guidance**: In v2.8.0, `Auto` audio mode (without external `ref_audio`) respects `audio_feather_ticks = 0` for `Talking Head` and `One-Take`; [`pipeline/refresh_v2.py`](../pipeline/refresh_v2.py) adds `select_quiet_window` to prefer a quieter phase-0 root window whenever the default tail is loud. Match dialogue length to new duration (~5 s for 119 new frames), and explicitly prompt a natural closed-mouth pause/silence if a line finishes early.

---

## 7. Evolution: From Passive Filtering to Root-Latent Anchoring

Subsequent controlled experiments (detailed in [REFRESH_V2_EN.md](REFRESH_V2_EN.md) and [REF2V_LATENT_REFRESH_EN.md](REF2V_LATENT_REFRESH_EN.md)) established five findings:

1. **Passive history filtering rebounded on the test sample**: In the 4-shot `HR_Snap7` comparison, static texture fallback and mid-range denoise fallback produced *higher* Shot 4 texture exceedance than the control (`33.6% → 37.3% / 35.5%`), showing that editing already-generated history alone struggles to stop generative texture drift.
2. **In-timeline `Refresh V2 + PhaseDrift C`**: Keeps step 1 and the last 2 parent steps, replaces earlier history with full root cycles, and applies phase-wise drift correction, cutting Shot 5→6 cheek 8–32 px energy from `37.04` to `15.05`.
3. **Non-timeline `Ref2V-Latent` (v2.7.1) & Pure 3D-RGB Photometric Root Anchor (v2.7.2)**: Reuses Clip Bin root latents directly in `Continuation Applier` (`12` steps when `target_t <= 42`, else `7` steps), appending them to the tail of `minimax_refs` with no prompt changes, prefix edits, or VAE round-trips. In the 50s 10-shot same-root benchmark, mean cheek energy across 8 unoccluded shots fell ~15.1% vs. v2.7.0 (`13.60 → 11.55`), and peak seam ratio dropped from `2.328` to `1.932`. Adding [`pipeline/root_photo_anchor.py`](../pipeline/root_photo_anchor.py) in `v2.7.2` stabilized Shots 2–10 mean global `Y` from `132.39` back to `138.86`.
4. **Multi-keyframe `Ref2V-MultiKey` & in-loop `Uni21D` spectral anchoring (v2.7.3)**: Introduced multi-keyframe root latent references for Talking Head and mounted [`pipeline/uni21d_spectral_anchor.py`](../pipeline/uni21d_spectral_anchor.py) to suppress 21D texture subspace spectral inflation during sampling. On the 50s benchmark, `full_exc` fell from `22.17%` to `19.82%`, cheek 8–32 px energy dropped to `10.49`, and `mean_L2` fell from `0.3158` to `0.2285`.
5. **Zero-cost Closed-Loop 21D anchoring across all modes (v2.8.0)**: Added [`pipeline/closed_loop_21d_anchor.py`](../pipeline/closed_loop_21d_anchor.py) (`OUTER_SAMPLE` wrapper, `+0.0s`, zero extra VRAM/tokens/NFE), running phase-aligned mean contraction + one-sided minor-eigenvector covariance cap + 3-band spatial spectral anchoring strictly inside the orthogonal 21D subspace (`P21 = I - U_rgb @ U_rgb.T`), paired with `root_photo_anchor(strength=1.0, ramp_steps=4)` and dual framing-change guards (auto-bypassing wide pullbacks). New nodes default to `One-Take`, and every mode except legacy `Fixed Shot Keystone` (including `Off (Default)`) enables this by default. On the 50s 10-shot 5-way benchmark, `v2.8.0` drove `mean_L2` to `0.0407` (-89.6% vs. `v2.7.0`), `ch16` to `+0.0061`, `full_exc` to `17.21%` (below Shot 1's `20.88%`), global `Y=140.22`, and mean flow-warped seam ratio to `1.058` (peak `1.286`). See [REF2V_LATENT_REFRESH_EN.md](REF2V_LATENT_REFRESH_EN.md#35-v273--v280-closed-loop-21d-anchor-and-50-second-5-way-comparison).
