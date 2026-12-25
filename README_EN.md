<div align="center">

# ComfyUI-MiniMaxH3-PrefixStream

**Long-video continuation, anti-degradation, and storyboard studio for MiniMax H3**

Extend video and audio clip by clip with Native Masked AV. Continuous AV latent decoding and zero-overhead closed-loop root anchoring substantially reduce texture drift, progressive darkening, and seam jumps, paired with a 2D Canvas storyboard for branching, retakes, loops, and mask editing.

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.9.0-blue.svg)](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/tag/v2.9.0)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-green.svg)]()
[![Model](https://img.shields.io/badge/model-MiniMax--H3-orange.svg)]()

[简体中文](README.md) · [Node Guide](docs/USER_GUIDE_EN.md) · [Prompt Guide](docs/PROMPT_GUIDE_EN.md) · [Benchmarks](docs/REF2V_LATENT_REFRESH_EN.md)

[Anti-Degradation](#anti-degradation) · [Demo](#demo) · [Architecture & Presets](#architecture) · [Storyboard & Editing](#storyboard) · [Install & Workflows](#installation) · [Docs](#docs) · [Changelog](#changelog)

</div>

---

<a id="anti-degradation"></a>

## Long-Chain Anti-Degradation

Multi-clip MiniMax H3 continuations tend to darken progressively, develop mid-band skin mottling, drift in latent mean, and jump at clip boundaries. Below is a controlled 50-second 10-shot talking-head comparison sharing the same Shot 1, prompts, and seeds (608 × 832, 24 fps, DMAD 0.8, Euler / simple 6+1 steps, `158f/39f`; averages across Shots 2–10; cheek and eye metrics across the 8 unoccluded shots: Shots 2–7, 9–10; peak of 9 seams in parentheses).

![50-second 10-shot face timeline 5-way comparison (v2.7.0 – v2.8.0)](assets/ref2v/talk50-5way-faces.jpg)

| Version | Key Addition | 21D Exc ↓ | Cheek 8–32 px ↓ | Eye HF ↑ | Luma `Y` | `mean_L2` ↓ | `ch16` | Seam Flow (max) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shot 1 Baseline | Shared opening clip | 20.88% | 10.37 | 4.75 | 140.72 | — | — | — |
| `v2.7.0` | `RefreshV2` + `PhaseDrift C` | 22.03% | 13.60 | 4.38 | 132.90 | 0.3922 | +0.2017 | 1.388 (1.962) |
| `v2.7.1` | `+ Ref2V-Latent` | 21.92% | 11.55 | 4.44 | 132.39 | 0.3694 | +0.1806 | 1.386 (2.030) |
| `v2.7.2` | `+ 3D-RGB (0.75, ramp=10)` | 22.17% | 11.51 | 4.93 | 138.86 | 0.3158 | +0.1784 | 1.251 (1.697) |
| `v2.7.3` | `+ Ref2V-MultiKey` + `Uni21D` | 19.82% | 10.49 | 5.01 | 138.61 | 0.2285 | +0.1179 | 1.105 (1.573) |
| **`v2.8.0`** | **`+ ClosedLoop21D + 3D-RGB (1.0, ramp=4)`** | **17.21%** | **10.24** | 4.94 | **140.22** | **0.0407** | **+0.0061** | **1.058 (1.286)** |

Metric guide: `21D Exc` tracks non-RGB latent texture anomalies, `Cheek 8–32 px` measures pixel-domain skin mottling, `Eye HF` verifies fine detail is retained rather than blurred away, `mean_L2` / `ch16` capture latent mean drift relative to Shot 1, and `Seam Flow` is the motion-compensated frame-difference ratio across boundaries (closer to `1` is smoother).

#### `v2.9.0` Joint A/V Anti-Degradation Benchmarks (Same Shot 1 / Prompts / Seeds)

Building on `v2.8.0` with in-loop `InLoop CORAL-v4 / SW-OT / ST-HF-CORAL-21D`, one-sided excess-only bokeh damping, FastStream `MidBlock-AttnSink` (`Talking Head` only), and native on-manifold `Ref2A` + studio broadband downward expansion:

| 50s 10-Shot Talking Head (Shots 2–10) | `21D Exc` ↓ | `corrD` ↓ | `evMin` →1 | `tdR` ↓ | `ch16` →0 | Luma `Y` | `f/bg` ↑ | Vocal `HNR` ↑ | Floor `nf10` ↓ | Clip `c99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.8.0` | 17.21% | 0.1041 | 1.058 | 1.070 | +0.0061 | 140.22 | 1.548 | 6.36 dB | 0.00183 | 0 |
| **`v2.9.0`** | **15.91%** | **0.0731** | **1.037** | **1.032** | **+0.0003** | **139.91** | **1.648** | **7.04 dB** | **0.00096** | **0** |

| 3-Minute Tail Causal A/B (`S33 → S36`) | `S35–S36` Vocal `HNR` ↑ | `SF1-5k` Flatness ↓ | `Buz3-8k` 3–8kHz Ratio ↓ | `S36 f/bg` ↑ | MFCC `simCtrl` (Echo Check) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v2.9.0` visual stack (no `Ref2A`) | 7.23 dB | 0.0456 | 0.0144 | 2.981 | Baseline |
| **`v2.9.0` + Native `Ref2A` (Default)** | **7.74 dB** (`S36: 8.46`) | **0.0388** (`-14.8%`) | **0.0069** (`-52.4%`) | 2.644 | **0.86–0.96** (no word echo observed) |

Scope: `v2.9.0` post-sample anchoring adds `+0.0s`, fused CUDA-LSE `MidBlock-AttnSink` takes `~2ms`/call, `Ref2A` adds `160 tokens` (~`0.54%` sequence length), and `prefix_max_err = 0.0`. On the Pullback safety check (`S5`), `stdR = 0.996` and `lap_center = 141.9` with no observed color shift or foliage softening. Results are measured on these fixed benchmarks; dramatic relighting, multi-subject scenes, or other LoRA/sampler setups should be verified separately.

<details>
<summary>More benchmarks: single-clip drift ablation, pullback framing guard, large-motion seams</summary>

#### 1. Severe Single-Clip Drift Ablation (Shot 5 → 6, seed `624105`, 119 new frames)

| Variant | Tail / Full 21D Exc | Cheek 8–32 px | Eye HF | Global `Y` | `mean_L2` | `ch16` | Seam Flow Ratio | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` (39f) | 43.44% / 47.55% | 37.04 | 3.11 | — | — | — | 2.20 | — |
| `V2` (39f) | 25.30% / 33.03% | 15.51 | 4.01 | — | — | — | 2.34 | — |
| `V3-C` (39f) | 13.71% / 22.73% | 15.05 | 4.08 | — | — | — | 2.34 | — |
| `Ref2V-Latent` (22f) | 24.16% / 29.29% | 13.94 | 4.49 | — | — | — | 2.36 | 125s |
| `R0_v273` (v2.7.3) | 13.08% / 21.08% | 11.83 | 4.67 | 137.77 | 0.2540 | +0.1595 | 1.857 | 120.6s |
| **`R10_R7_Ramp4` (v2.8.0)** | **10.77% / 18.40%** | **11.44** | **4.67** | **140.01** | **0.0790** | **+0.0293** | **1.618** | **80.4s** |

![Shot 5→6 fixed-camera comparison](assets/ref2v/ref2v-latent-fixed-compare.jpg)

#### 2. Wide Pullback, Turn & Dual Framing-Change Guards (`move`, 22f overlap + 7-step root ref)

Dual framing-change guards linearly taper corrections to zero as mean shift `mean_d_rms` rises over `0.18 → 0.38` and minor-eigenvalue max ratio `cov_max_ratio` rises over `1.60 → 2.20`. Wide pullbacks such as `MOVE` (`mean_d_rms=0.478`, `cov_max_ratio=3.332`) automatically bypass to preserve camera motion.

![Pullback and turn comparison](assets/ref2v/ref2v-latent-move-compare.jpg)

#### 3. Four Large-Motion Seam Handovers (31s shake / 36s hand raise / 41s palm on cheek / 46s turn back)

![50-second 4 large-motion seam handovers 3-way comparison (31s / 36s / 41s / 46s)](assets/ref2v/talk50-3way-seams.jpg)

</details>

Full metrics and implementation notes: [3-Minute 36-Shot Report](docs/TALK3MIN_V28_EN.md) · [Ref2V-Latent & Closed-Loop 21D Benchmarks](docs/REF2V_LATENT_REFRESH_EN.md) · [Degradation Analysis](docs/DEGRADATION_ANALYSIS_EN.md) · [Talking Head & Refresh V2](docs/REFRESH_V2_EN.md)

---

<a id="demo"></a>

## Demo Video

### Huang Rong tells a story about Peach Blossom Island · 3-minute 36-shot talking head (v2.8.0 original)

![Huang Rong 3-minute 36-shot keyframe timeline (Shots 01–36)](assets/ref2v/talk3min-v28-timeline.jpg)

[Download original MP4 (90.5 MiB / 94.9 MB, v2.8.0 Release)](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/download/v2.8.0/HuangRong_3min.mp4) · [Full 36-shot benchmark & prompt archive](docs/TALK3MIN_V28_EN.md)

**36 consecutive shots (4,320 frames / 180.00s)** from the same opening clip with `prefix_max_err = 0.0` throughout:

| Metric | Shot 1 Baseline | Min 1 (2–12) | Min 2 (13–24) | Min 3 (25–36) | All 2–36 Mean | Slope / Shot |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 21D Full Exc ↓ | 20.88% | 17.10% | 15.34% | 15.97% | **16.11%** | `-0.0442%` |
| Cheek 8–32 px ↓ | 10.37 | 10.22 | 9.39 | 9.81 | **9.78** | `-0.0169` |
| Eye HF ↑ | 4.75 | 4.90 | 4.85 | 4.92 | **4.89** | `+0.0039` |
| Global Luma `Y` | 140.72 | 140.26 | 139.70 | 139.47 | **139.79** | `-0.0382` |
| `mean_L2` ↓ | 0.0298 | 0.0405 | 0.0559 | 0.0750 | **0.0576** | `+0.0017` |

**Settings**: 608 × 832 at 24 fps, DMAD LoRA 0.8, Euler / simple 6+1 steps, 158 frames per window and 39 frames of overlap, `Talking Head` preset (`dit_feature_guard=0.55`, `ref_lighting_balance=1.6`), exported in a single continuous lineage decode. Across all 35 joins, `raw` averages `1.221` and `warp` averages `1.159` (the showcase keeps the original uncut take including the prompt-induced Shot 18 gesture jump at `f2105`; see [the 3-minute report](docs/TALK3MIN_V28_EN.md)).

<details>
<summary>50-second demo (v2.7.0), workflow preview and earlier one-take demo</summary>

#### Huang Rong tells a story about Peach Blossom Island · 50 seconds (v2.7.0)

https://github.com/user-attachments/assets/52a7095d-1d66-4232-9cb3-2bd0e4bc36d7

[Download the original MP4 (24.8 MB)](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/download/v2.7.0/HuangRong_50s.mp4) · [View sample frames](assets/readme/talking-head-50s.jpg)

Ten consecutive clips from the same opening shot. Watch the head shake at **31s**, the hand rising at **36s**, the cheek resting in the palm across the **41s** join, and the turn back to camera at **46s**. [Talking Head setup and limits](docs/USER_GUIDE_EN.md#talking-head)

![Generate clips, branch mid-shot and export a selected route](assets/readme/overview-en.gif)

The GIF shows the plugin interface with simulated sailboat generation and export. The following video is an earlier export.

https://github.com/user-attachments/assets/6366a7d1-8607-4f9c-bf29-95c7ac4cd92b

![MiniMax H3 2D Canvas Storyboard Tree](assets/readme/storyboard-tree-en.jpg)

</details>

---

<a id="architecture"></a>

## Anti-Degradation Pipeline & Presets

### Four-Layer Pipeline (v2.9.0)

| Layer | Module | Mechanism | Overhead |
| :--- | :--- | :--- | :---: |
| **1. Decode & Audio Base** | `Clip Bin Lineage Decode` / `Context AV VAE Decode` · [`pipeline/audio_stabilizer.py`](pipeline/audio_stabilizer.py) | Stitching in AV latent space followed by a single continuous Video VAE pass + chunked BigVGAN Halo audio decoding (`256 core + 32 halo` + `2ms` raised-cosine Halo micro-crossfade + smooth studio broadband downward pause expander and soft-knee limiter), plus a global integer Audio Tick grid & sub-tick RoPE phase compensation (`-1/3 / 0 / +1/3`) | Reduces cold-start seams, chunk-edge steps & cumulative A/V drift |
| **2. In-Loop Stability & Attention Anchoring** | [`pipeline/refresh_v2.py`](pipeline/refresh_v2.py) · [`pipeline/uni21d_spectral_anchor.py`](pipeline/uni21d_spectral_anchor.py) · [`pipeline/midblock_attn_sink.py`](pipeline/midblock_attn_sink.py) · [`pipeline/anchor_sink.py`](pipeline/anchor_sink.py) | Keeps the last 2 video steps and parent audio while overwriting the first `10` video latent steps with root history (`select_quiet_window` reduces lip/audio clashes); combines `Uni21D`, sigma-annealed `InLoop CORAL-v4` (`0.68 → 0.32`), `SW-OT`, excess-only bokeh damping, and `ST-HF-CORAL-21D` / zero-mean `RGB3D` HF boil damping; `blocks 18–30` `MidBlock-AttnSink` (`Talking Head` only) and `blocks 31–47` FastStream `Anchor Sink` (`head_forcing`) stabilize appearance and lighting | `0` extra tokens / NFE (~`2ms`/call fused LSE) |
| **3. Post-Sample Orthogonal Loop & Guards** | [`pipeline/closed_loop_21d_anchor.py`](pipeline/closed_loop_21d_anchor.py) · [`pipeline/root_photo_anchor.py`](pipeline/root_photo_anchor.py) · [`pipeline/rolling_scene_anchor.py`](pipeline/rolling_scene_anchor.py) · [`pipeline/one_take.py`](pipeline/one_take.py) | Orthogonal `OUTER_SAMPLE` decomposition (`P21 = I - U_rgb @ U_rgb.T`, 3D-RGB leakage `< 1e-5`): 21D mean contraction + covariance cap + spatio-temporal HF boil damping; 3D linear RGB exposure lock (`1.0, ramp=4`, with 21D scene-change taper and `chroma_gap` guards); `One-Take` adds Rolling Scene Anchor, Shot-2 `root_interior_framing_score`, and a `drift > 0.35 & framing < 0.85` scene-drift guard, keeping prefixes bit-exact | `+0.0s` (no extra VRAM/tokens/NFE) |
| **4. Non-Timeline A/V Reference** | [`pipeline/ref2v_latent_inject.py`](pipeline/ref2v_latent_inject.py) · [`pipeline/root_ref2a.py`](pipeline/root_ref2a.py) | `Ref2V-Latent` / `Ref2V-MultiKey` appends phase-0 scene-root video latents to `minimax_refs`; in `Talking Head`, `Ref2A` appends a 2.0s active-speech Shot-1 slice as a native `kind="audio"` ref (no prompt edits or off-manifold 32D audio latent warping) | +7/+8/+12 video steps, +160 audio tokens (~`0.54%`; skipped on external refs or `One-Take` move/roll) |

> Role split (on the samples below): luminance stability and 21D mean/variance control are primarily handled by Layers 2–3. Layer 4 (`Ref2V` / `Ref2A`) supplies non-timeline appearance and native root-voice reference, lowering long-chain pause noise and 3–8kHz metallic buzz without mutating 32D audio latents off-manifold.

### Continuation Presets (v2.9.0)

| Preset | Best For | Active Strategy | Extra Cost |
| :--- | :--- | :--- | :---: |
| **One-Take (Default)** | Moving camera, multi-scene long takes, ref-guided clips | `framing >= 0.90` (with Shot-2 `root_interior_framing_score`): gated `RefreshV2` + `Ref2V-Latent` + `Uni21D`; `< 0.90`: skips `Ref2V`/`Uni21D`; `framing < 0.65` or `drift > 0.35 & framing < 0.85`: also skips `ClosedLoop21D`/`RootPhoto`; `MidBlock-AttnSink` disabled; after 2 settled clips in a new scene with sufficient sharpness, rolls `scene_root` automatically | Comparable to unanchored on rolled scenes (~`0.5s` diff on `S7/S8`) |
| **Talking Head** | Single-speaker close-ups (39f overlap recommended) | Quiet-window `RefreshV2` + `Ref2V-MultiKey` + native `Ref2A` + `MidBlock-AttnSink` + `Uni21D` + `InLoop/Outer ClosedLoop21D (ST-HF)` + `3D-RGB (1.0, ramp=4)` | Low (+8 video steps, +160 audio tokens, loop `+0.0s`) |
| **No-Ref 60s+ (Deep Sink)** | Pure T2V long chains without `ref_img` / `ref_video` | Constant `51f` relative RoPE + `Ref2V-Latent` + `ClosedLoop21D` + `3D-RGB (1.0, ramp=4)` (`Uni21D` when `tail_noise_aug=0`) | Low (loop `+0.0s`) |
| **Off (Light Guard)** | Pure parent timeline, minimal overhead | `ClosedLoop21D` + `3D-RGB (1.0, ramp=4)` only (no `RefreshV2` / `Ref2V` / `Ref2A` / `Uni21D` / `MidBlock`) | `+0.0s` / no extra VRAM/tokens |

> Legacy `Origin 1f (Global RoPE)` is hidden from the Config Studio UI (the backend enum stays supported for older workflows).

### Additional Checks: Rolling Scene Anchor (v2.8.3) & No-`Ref2V`

Measured on a single character (Huang Rong) with fixed seeds and scripts; other subjects and camera paths should be checked separately.

- **Settled bamboo sequence (`896×576`, `S5–S8`, identical `S1–S4` and seeds)**:

| Variant (`S8` / `S5→S8` trend) | `S7/S8` Time | `21D` Full / Tail | `mean_L2` | `ch16_d` | `stdR 0–13 / 14–23` | Luma `Y` | `LapCtr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.8.2` (anchors off after leaving root) | `80.3s / 80.3s` | 13.86% / 12.82% | 1.3625 | +0.9254 | 0.939 / 1.095 | 91.07 → 83.47 | 107.2 |
| `Ref2V-Latent` only (Rolling V1) | `88.5s / 88.7s` | 14.07% / 14.17% | 1.2879 | +0.8483 | 0.941 / 1.082 | 91.76 → 84.49 | 110.3 |
| `v2.8.3` Rolling + 4 layers (no `Ref2V`) | `80.7s / 80.8s` | 4.66% / 3.69% | 0.0496 | -0.0002 | 0.998 / 1.004 | 99.58 → 100.17 | 136.3 |

- **50-second 10-shot Talking Head without `Ref2V`** (`608×832`, matched `Shot 1` and seeds): keeping the 4 layers without `Ref2V-MultiKey` gave `Shots 2–10` averages of `21D` 15.93% (vs 17.21%), `mean_L2` 0.0454 (vs 0.0407), `Y` 139.76 (vs 140.16), and `seam_raw` 1.104 (vs 1.121). `S8–S10` showed a slight `L2` rise (0.0605 / 0.0668 / 0.0627 vs 0.0511 / 0.0407 / 0.0460) and 3-minute chains were not tested without `Ref2V`, so `Talking Head` retains `Ref2V-MultiKey` by default.

<details>
<summary>Deep dive: continuous decoding rationale, additional guards, and auto-skip rules</summary>

#### Why combined latent continuous decoding reduces seam degradation

> Thanks to [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) for the architectural insight in [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) that directly inspired the v2.0 continuous latent decoding overhaul.

- **Causal 3D Video VAE Cold-Start Boundaries**: Decoding each clip from a zero state starves opening frames of temporal context, producing softer detail and luminance/color offsets at every join.
- **BigVGAN Audio VAE Seam Discontinuities**: Independent audio decoding introduces phase steps or audible clicks at clip boundaries.
- **Approach**: `Clip Bin Lineage Decode` auto-detects per-clip overlaps (including mixed `5 / 22 / 39f` chains), stitches in AV latent space, and runs one continuous Video VAE pass + chunked BigVGAN Halo audio decoding; `Context AV VAE Decode` prepends the full previous clip latent during preview before cropping only new frames and audio.

#### Additional guards and auto-skip rules

- **Root-Anchored Spectral & Photometric Clamp (`spectral_clamp_strength`, default `0.0`)**: Normalized step window decoupled from `sigma_shift_video` (final step skipped), paired with a measured `minimax_h3_video_vae_fp16` 24ch→3D RGB linear subspace and cross-cycle linear interpolation to suppress 17-frame luminance ripple; auto-bypasses real scene cuts.
- **Seam-Guarded Lighting-Block Attention Weighting (`ref_lighting_balance`, default `x1.6`)**: Protects seam-adjacent steps from jump-cuts while steering blocks 31–47 toward crisp visual references (`ref_img` / bridge right target).
- **DiT Feature Guard (`dit_feature_guard`, default `0.55`)**: Tapered spatial HF damping across blocks 26–47 on inherited prefixes and per-phase feature alignment on bridge/tail-connect windows.
- **Bridge / Loop Endpoint Calibration**: Exact per-phase (`0..4`) 9-channel photometric alignment, late-approach full-24ch alignment, wide 2D macro lighting alignment, and structure/motion-gated medium-scale local convergence, paired with left-seam guards.
- **Auto-skip rules**: External `ref_video` skips `Ref2V`, `ClosedLoop21D`, `RootPhoto`, and static FL2VA `cond` injection; `spectral_clamp_strength > 0` or missing scene root skips `ClosedLoop21D` and `RootPhoto`; legacy `Fixed Shot Keystone` retains `Ref2V-Latent` + `RootPhoto(0.75, ramp=10)`.

</details>

---

<a id="storyboard"></a>

## Storyboard & Editing

The 2D Canvas storyboard offers Tree and Card-Deck views with scene cuts, mid-clip branching, virtual next-shot placeholders, and in-place renaming. `MiniMax H3 Continuation Config` provides compact preset pills, overlap chips, and a collapsible advanced AV drawer with automatic ComfyUI zh / en localization.

<a id="mask-edit"></a>

### Mask Edit (experimental)

**Already have a continuation workflow and a mask generator? Add just two cables.**

1. Clip Bin Tree Picker **Video Frames** (`video_frames`) → your mask workflow’s **`images`** input.
2. Your mask workflow’s **`MASK`** output → Continuation Applier **Edit mask** (`mask`).

Keep your existing latent, sampler, decoder and saver connections. Select a shot, click **Mask Edit**, describe the change and run. Switch back to **Auto Continue** without disconnecting the mask.

![Two new connections, then a sail repaint and a switch back to Auto Continue](assets/readme/mask-edit-en.gif)

[View the two cables](assets/readme/mask-wiring-en.png) · [Download SAM 3.1 Mask Edit workflow](examples/MiniMaxH3_Mask_Edit_SAM31.json) · The GIF uses the storyboard interface with simulated tracking, repainting and archiving.

<details>
<summary>Starting from scratch? Show the SAM 3.1 and H3 wiring</summary>

#### 1. Connect both outputs of the Clip Bin Tree Picker

Select the shot you want to change. Send `video_frames` to **Run SAM3 Video Track → images** for tracking. Send `latent` to **Continuation Applier → context_latent** to provide the original picture and audio.

Connect the video VAE to the picker if the archived video is missing or does not match. A 124-frame clip with a 39-frame prefix sends 85 visible frames to SAM. The Applier aligns the resulting masks automatically.

#### 2. Convert the tracks into a mask

1. Load SAM 3.1 with **Load Checkpoint**. Connect its `MODEL` to the tracker's `model`, and its `CLIP` to **CLIP Text Encode → clip**. Enter `red sail` and connect the encoded output to the tracker's `conditioning`.
2. Connect **Run SAM3 Video Track → track_data** to **SAM3 Track to Mask → track_data**. To check object IDs, also send the tracks and picker frames to **SAM3 Track Preview**. Set `object_indices` to the desired ID. Leaving it blank combines all objects.
3. Connect **SAM3 Track to Mask → masks** to **Continuation Applier → mask**. White repaints and black protects by default. Any external generator that outputs a standard `MASK` can connect here directly.

#### 3. Sample, preview and save

Use the H3 model for the Applier and set **Native Masked AV**. Describe the desired result in the H3 prompt, for example, “A blue mainsail with a white four-pointed star in the center.” Keep the existing noise, sampler and schedule connections.

| From | To |
|---|---|
| MiniMaxH3ReferenceToVideo → `positive`, empty `LATENT` | Continuation Applier → `conditioning`, `target_latent` |
| Continuation Applier → `model`, `conditioning` | Basic Guider → `model`, `conditioning` |
| Basic Guider → `GUIDER` | SamplerCustomAdvanced → `guider` |
| Continuation Applier → `masked_latent` | SamplerCustomAdvanced → `latent_image` |
| SamplerCustomAdvanced → **`output`** | Context AV VAE Decode → `curr_latent` |
| SamplerCustomAdvanced → **same `output`** | Clip Bin Saver → `latent` |
| Clip Bin Tree Picker → `clip_context` | Clip Bin Saver → `clip_context` |
| Context AV VAE Decode → `images` | Clip Bin Saver → `images` for thumbnails |

Connect both VAEs to the decoder and send its `images` and `audio` to your video output node. Both the PrefixStream decoder and saver restore the full frame. A generic VAE decoder may show only the sampled crop.

The two edges of the pending card let you lock adjacent shots independently. A grey lock means there is no compatible neighbor.

</details>

<a id="tail-context"></a>

### Tail-Context Continuation (Loops, Bridges & Tail-Locked Openings)

Lock the tail of the next generated clip to the head of **any archived clip** in the library and sample seamlessly under **Native Masked AV**:

![Tail-Context Continuation: cross-branch head-to-tail bridge, seamless loop, and tail-locked opening](assets/readme/tail-context-en.gif)

- **Seamless Loops (Closed Loop)**: Drag the right port back to the opening clip's head (keep `VHS_VideoCombine` `loop_count = 0` for a single loop cycle; closed-loop export automatically adds wrap-around VAE Halo).
- **Cross-Branch Bridges / Prequels / Mid-Clip Shortcuts**: Bridge any two favorite clips across branches, generate a tail-locked opening/scene cut with zero left context, or combine with **Mid-Clip Branch Cut**.
- **Interaction**: Drag a magnetic wire on the tree canvas (with edge auto-pan), click the right port for **click-to-pick mode** (`Esc` to cancel), or pick/clear in the sidebar **Tail Context (Head-to-Tail)** selector (Tree & Deck views).

<a id="import-video"></a>

### Import an Existing Video as a Clip

In **MiniMax H3 Clip Bin Tree Picker**, click **Import** in the upper-right corner of the dashed card. In Continue or Scene Cut mode, the first imported shot follows the current shot as a scene cut. In New Root mode it starts a separate chain. The picker selects the last imported shot when the job finishes.

![Import a video from the left sidebar, drag IN to trim it, then double-click the new clip to check its resolution](assets/readme/import-video-en.gif)

*The GIF shows the Clip Bin interface with a sample project and simulated encoding progress.*

- **One-time setup**: Connect an encoder-capable H3 video VAE to `video_vae` and an H3 audio VAE to `audio_vae` (required even for silent footage); requires `ffmpeg` and `ffprobe`.
- **Import** — You can also click **+ Import video** in the sidebar or right-click a shot to import after it. For a single file, set **IN / OUT** and choose whether to keep the audio. Click **Import** to queue encoding without running the sampler.
- **Check the result** — Double-click a shot to view its resolution and duration. Full-range imports also show end padding and any frames borrowed from neighboring files. These extra frames do not count toward the visible duration.
- **Sequences** — Select consecutive files together and verify natural filename order. Each whole file becomes a scene-cut child with the same canvas size. Each is converted separately to 24 fps (minimum 5 frames). Convert the original to 24 fps before splitting to avoid rounding differences.
- **Connect or disconnect** — Drag the orange arrow on A onto B to place B after A. Both shots must have the same resolution. Drag the yellow dashed line or **✂️ Cut** label to empty space and release to detach B. Press **Esc** to cancel. Double-click B to reset the order. Linking leaves the encoded footage unchanged and does not borrow frames.
- **Keep full range** is enabled by default. The encoder borrows up to 17 preceding and 16 following frames, repeating the last frame with silence when needed. A single selection pads only at the end. The archive keeps the full latent. Previews, masks and exports use the visible range. Feed Context AV VAE Decode images and audio plus the sampled latent to Saver. Use Clip Bin Lineage Decode for the chain without additional trimming. Independent edits can still show seams.
- Existing clips retain their original behavior. Uncheck the option for legacy leading trims on a single file. Aspect gaps up to 10% use center cropping, larger gaps use padding. Originals remain in `input/minimax_import`.

<a id="two-sided-retake"></a>

### Mid-Clip Branching & Two-Sided Regeneration

Retake a clip in the middle of a sequence while keeping the original — the new take locks onto both the preceding tail and the following head and rejoins the same downstream clip:

![Shot 9 retake shortcut with dashed links to the tail of Shot 8 and the head of Shot 10](assets/readme/two-sided-retake.png)

1. Hover over the target clip (e.g., **Shot 9**) and click **Retake** (confirm rejoin target in the sidebar if multiple exist).
2. Dashed links show locked previous tail + next head context; keep **Native Masked AV**, edit the prompt, and queue.
3. Click **Original** or **Retake** to steer the blue export route through your preferred take, then click **Export Only**.

Also supported: **[Trim and continue](docs/USER_GUIDE_EN.md#trim-and-continue)**, **New Scene Cut**, **in-place clip renaming**, and **timeline scene-cut reordering** in the detail modal.

---

<a id="installation"></a><a id="-installation"></a>

## Installation & Workflows

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git
cd ComfyUI-MiniMaxH3-PrefixStream
pip install -r requirements.txt
```

Restart ComfyUI to load the nodes.

### Example Workflows

| Workflow | Description |
| :--- | :--- |
| [`MiniMaxH3_PrefixStream_v1.0.json`](examples/MiniMaxH3_PrefixStream_v1.0.json) | Full continuation + one-click export (recommended) |
| [`MiniMaxH3_Mask_Edit_SAM31.json`](examples/MiniMaxH3_Mask_Edit_SAM31.json) | Mask Edit (SAM 3.1 tracking + H3 local repaint + auto switch back) |
| [`MiniMaxH3_LatentChain_ContinuousDecode.json`](examples/MiniMaxH3_LatentChain_ContinuousDecode.json) | Lightweight continuous export only (no DiT) |

![Generate a new clip or export saved clips](assets/readme/workflow-en.svg)

In this example, Shot 10 continues Shot 9: **preview** shows the 85 new frames, while **Saver** stores all 124 frames (including the 39-frame overlap).

![Inputs and outputs of the six core nodes, from selecting a clip and setting the overlap to preview, storage and export](assets/readme/core-nodes-en.svg)

[See the wiring guide and port connections](docs/USER_GUIDE_EN.md#core-nodes-and-wiring)

<details>
<summary>6 core node names and categories</summary>

| Node | Category | Purpose |
| :--- | :--- | :--- |
| **`MiniMax H3 Continuation Config`** | `MiniMaxH3/PrefixStream` | Choose a preset and how many frames to reuse. |
| **`MiniMax H3 Continuation Applier`** | `MiniMaxH3/PrefixStream` | Use the previous clip’s ending to guide the next one. |
| **`MiniMax H3 Context AV VAE Decode`** | `MiniMaxH3/PrefixStream` | Preview the new frames and audio. |
| **`MiniMax H3 Clip Bin Tree Picker`** | `MiniMaxH3/ClipBin` | [Import a video](#import-video) or pick a clip to continue, retake or export. |
| **`MiniMax H3 Clip Bin Saver (PrefixStream)`** | `MiniMaxH3/ClipBin` | Save the clip and its place in the project. |
| **`MiniMax H3 Clip Bin Lineage Decode`** | `MiniMaxH3/ClipBin` | Join the selected clips and send video and audio to the output node. |

</details>

<details>
<summary>Custom Media Library Directory (`clip_bin_config.json` / env var)</summary>

Media library data (projects, latents, keyframes, videos and timeline state) defaults to `Output/minimax_h3_bins`. To move it, edit [`clip_bin_config.json`](clip_bin_config.json) in the custom node root:

```json
{
  "clip_bin_dir": "D:\\MiniMaxMedia"
}
```

- Leave `clip_bin_dir` empty to use the default directory. Absolute paths and paths relative to the ComfyUI root are accepted; missing directories are created automatically.
- For Windows paths, forward slashes (`D:/MiniMaxMedia`) are recommended; single backslashes (`D:\MiniMaxMedia`) are also parsed leniently when the config is read.
- On Linux use a POSIX path (e.g. `/data/MiniMaxMedia`). An absolute path written for the other OS is ignored and the default directory is used instead.
- To share one config between Windows and Linux, use a relative path (e.g. `media_library`, resolved against the ComfyUI root on both platforms).
- The file is re-read on access: refresh the page or restart ComfyUI after editing (prefer doing this while no job is running).
- The `MINIMAX_CLIP_BIN_DIR` environment variable also works and takes precedence over the config file.
- Directory changes are intentionally file-only — there is no web/HTTP endpoint for changing the library root.

</details>

<details>
<summary>Local verification tests</summary>

```bash
python -m unittest discover -s tests -p "test_*.py" -v
node tests/test_clip_bin_frontend.cjs
node tests/test_continuation_ui.mjs
```

</details>

---

<a id="docs"></a>

## Documentation & Research

| Document | English | 中文 | Topics |
| :--- | :---: | :---: | :--- |
| Node & Visual Guide | [USER_GUIDE_EN.md](docs/USER_GUIDE_EN.md) | [USER_GUIDE_CN.md](docs/USER_GUIDE_CN.md) | Continuation, One-Take, Talking Head, retakes, export & wiring |
| Continuation Prompt Guide | [PROMPT_GUIDE_EN.md](docs/PROMPT_GUIDE_EN.md) | [PROMPT_GUIDE_CN.md](docs/PROMPT_GUIDE_CN.md) | Frozen-prefix timeline offset, new-frame speech budgets, templates & examples |
| Ref2V-Latent & Closed-Loop 21D | [REF2V_LATENT_REFRESH_EN.md](docs/REF2V_LATENT_REFRESH_EN.md) | [REF2V_LATENT_REFRESH_CN.md](docs/REF2V_LATENT_REFRESH_CN.md) | Architecture, mode matrix, ablations & 50s 5-way benchmarks |
| 3-Minute 36-Shot Benchmark & Shot 18 Fix | [TALK3MIN_V28_EN.md](docs/TALK3MIN_V28_EN.md) | [TALK3MIN_V28_CN.md](docs/TALK3MIN_V28_CN.md) | Minute-by-minute stability, all 36 prompts verbatim & two-sided retake fix |
| Degradation Analysis (v2.0 – v2.8.0) | [DEGRADATION_ANALYSIS_EN.md](docs/DEGRADATION_ANALYSIS_EN.md) | [DEGRADATION_ANALYSIS_CN.md](docs/DEGRADATION_ANALYSIS_CN.md) | Continuous decode, DiT drift checklist & evolution timeline |
| Talking Head & Refresh V2 | [REFRESH_V2_EN.md](docs/REFRESH_V2_EN.md) | [REFRESH_V2_CN.md](docs/REFRESH_V2_CN.md) | Auto scheduling, `PhaseDrift C`, quiet window & pixel seam review |

<details>
<summary>Anti-degradation research & experiment archive (7 bilingual reports, historical/exploratory)</summary>

| Report | English | 中文 | Scope & Outcome |
| :--- | :---: | :---: | :--- |
| 10+2 Root History Refresh (v1) | [ROOT_HISTORY_REFRESH_EN.md](docs/ROOT_HISTORY_REFRESH_EN.md) | [ROOT_HISTORY_REFRESH_CN.md](docs/ROOT_HISTORY_REFRESH_CN.md) | Early fixed-camera Shot 5→6 prototype; evolved into Refresh V2 |
| Handover-Tail Texture Control Proposal | [ADAPTIVE_CONTINUATION_EN.md](docs/ADAPTIVE_CONTINUATION_EN.md) | [ADAPTIVE_CONTINUATION_CN.md](docs/ADAPTIVE_CONTINUATION_CN.md) | v2.3.1 offline proposal & long-chain protocol (paused as default) |
| Real-Weight H3 Single-Step Propagation | [H3_PROPAGATION_STUDY_EN.md](docs/H3_PROPAGATION_STUDY_EN.md) | [H3_PROPAGATION_STUDY_CN.md](docs/H3_PROPAGATION_STUDY_CN.md) | 50-layer K/V write-back, early vs. mid/late & precision study |
| Motion vs. Appearance Dual-Path Prototype | [DUAL_PATH_EN.md](docs/DUAL_PATH_EN.md) | [DUAL_PATH_CN.md](docs/DUAL_PATH_CN.md) | Attention reallocation diagnostic (no consistent net gain) |
| Sequential Denoising-Trajectory Study | [SEQUENTIAL_HISTORY_EN.md](docs/SEQUENTIAL_HISTORY_EN.md) | [SEQUENTIAL_HISTORY_CN.md](docs/SEQUENTIAL_HISTORY_CN.md) | VAE handover audit, chord rejection & late-spike detection |
| VAE Round-Trip Mean Correction & Backtest | [H3_CYCLE_STUDY_EN.md](docs/H3_CYCLE_STUDY_EN.md) | [H3_CYCLE_STUDY_CN.md](docs/H3_CYCLE_STUDY_CN.md) | Fixed mean shift rejected; past-segment backtest design |
| H3 Paper Review & Covariance Replay | [H3_PAPERS_TAIL_PC_EN.md](docs/H3_PAPERS_TAIL_PC_EN.md) | [H3_PAPERS_TAIL_PC_CN.md](docs/H3_PAPERS_TAIL_PC_CN.md) | RH-H3 Infinite & related preprints + 15-handover replay |

</details>

---

<a id="changelog"></a>

## Changelog

### v2.9.0 · In-Loop/Post-Sample Anti-Degradation, FastStream Attention Sinks, Native `Ref2A` & One-Take Guards

- **In-loop + post-sample anti-degradation upgrade** ([`pipeline/closed_loop_21d_anchor.py`](pipeline/closed_loop_21d_anchor.py), [`pipeline/v4_lab.py`](pipeline/v4_lab.py), [`pipeline/v5_lab.py`](pipeline/v5_lab.py), [`pipeline/v6_sthf_lab.py`](pipeline/v6_sthf_lab.py)): adds sigma-annealed `InLoop CORAL-v4` (`0.68 → 0.32`), `SW-OT`, one-sided excess-only bokeh damping (`apply_excess_bokeh_damp_21d`, preventing softening on clean and pullback shots), spatio-temporal HF boil damping (`ST-HF-CORAL-21D` + zero-mean `RGB3D` ST-HF damping), and region HF CORAL to counter long-chain bokeh/detail inversion.
- **FastStream-compatible attention anchoring** ([`pipeline/midblock_attn_sink.py`](pipeline/midblock_attn_sink.py), [`pipeline/anchor_sink.py`](pipeline/anchor_sink.py)): adds fused CUDA-LSE `MidBlock-AttnSink` on `blocks 18–30` (strictly scoped to `Talking Head` mode, `~2ms`/call), and adds `H3-FastStream` `optimized_attention_override` routing plus head-role forcing (`head_forcing`) on `blocks 31–47`.
- **Native on-manifold audio anti-degradation** ([`pipeline/root_ref2a.py`](pipeline/root_ref2a.py), [`pipeline/audio_stabilizer.py`](pipeline/audio_stabilizer.py), [`pipeline/latent_stitcher.py`](pipeline/latent_stitcher.py)):
  - Injects a 2.0s active-speech slice from Shot 1 into H3's native `minimax_refs` (`kind="audio"`, `160 tokens / 0.54%` sequence length) in `Talking Head` mode, avoiding the hoarseness and metallic buzz caused by off-manifold 32D audio latent warping;
  - Replaces aggressive HF pause gating with a smooth studio broadband downward expander (max `-5.7 dB`) plus mild `>8.5kHz` softening, and adds a `2ms` (64-sample) raised-cosine micro-crossfade inside the existing `decode_audio_chunked` halo overlap.
- **Dual geometric guards for `One-Take`** ([`pipeline/one_take.py`](pipeline/one_take.py), [`nodes.py`](nodes.py)): adds `root_interior_framing_score` to eliminate the Shot-2 `framing == 1.0` tautology that falsely triggered indoor `Ref2V[5:12]`, plus a `drift > 0.35 & framing < 0.85` guard preventing accidental corridor layout similarity from triggering Shot-1 `ClosedLoop21D/RootPhoto`.
- **Measured results** (same seeds & prompts):
  - **50s 10-shot Talking Head** (vs `v2.8.0`): `21D Exc` `17.21% → 15.91%`, `corrD` `0.1041 → 0.0731`, `tdR` `1.070 → 1.032`, `f/bg` `1.548 → 1.648`, vocal `HNR` `6.36 → 7.04 dB`, pause floor `nf10` `0.00183 → 0.00096` (`-47.5%`), clipping `c99 = 0`, no seam clicks observed;
  - **3-minute tail (`S33 → S36`) causal A/B** (`Ref2A` vs no `Ref2A`): `S35–S36` 3–8kHz buzz `Buz3-8k` `-52.4%` (`0.0144 → 0.0069`), flatness `SF1-5k` `-14.8%`, `HNR +0.51 dB` (`8.46 dB` at `S36`), with no lexical echo observed (`MFCC simCtrl = 0.86–0.96`);
  - **Pullback safety (`S5`)**: `stdR = 0.996`, `lap_center = 141.9`, no color shift or foliage softening observed.

### v2.8.3 · Rolling Scene Anchor for multi-scene One-Take

- **Added [`pipeline/rolling_scene_anchor.py`](pipeline/rolling_scene_anchor.py) and enabled it by default in `One-Take`** ([`nodes.py`](nodes.py)): once two consecutive clips leave the current root (`framing < 0.65`), share settled framing (`adj_framing >= 0.85`), and pass the sharpness check (`>= 0.70×` old root), the confirmed settled clip is promoted as the new local `scene_root` with the zero-extra-token 4-layer stack (`RefreshV2 + Uni21D + ClosedLoop21D + RootPhoto`, skipping `Ref2V-Latent`).
- **Added `same_scene_verified` flag** ([`pipeline/closed_loop_21d_anchor.py`](pipeline/closed_loop_21d_anchor.py), [`pipeline/root_photo_anchor.py`](pipeline/root_photo_anchor.py), [`pipeline/uni21d_spectral_anchor.py`](pipeline/uni21d_spectral_anchor.py)): defaults to `False` (zero change to existing modes) and prevents the `0.18 → 0.38` taper from prematurely shutting off inside a verified settled rolled scene (`framing >= 0.90`).
- **Single-sample measurement** (`896×576` red corridor → settled bamboo forest `S5–S8`, vs `v2.8.2`): `mean_L2` `1.3625 → 0.0496`, `ch16` `+0.9254 → -0.0002`, `21D` `13.86% → 4.66%`, luma `Y` `91.07 → 83.47` vs `99.58 → 100.17`, `LapCtr` `107.2 → 136.3`, `S7/S8` time `80.3s → 80.7–80.8s`. `Talking Head` mode is unchanged.

### v2.8.2 · One-Take framing gates, pullback fix & cross-scene color guard

- **Framing and scene-change gating for `One-Take`** ([`nodes.py`](nodes.py)): reuses `history_scores()` to skip `Ref2V-Latent` and `Uni21D` when `framing < 0.90` (reducing moving-camera pullback toward Shot 1 while saving extra video-token overhead), and also bypasses `ClosedLoop21D` and `RootPhoto` when `framing < 0.65` (preserving zero-cost protection on minor turns in `0.65–0.90`).
- **Fixed cross-scene magenta cast and amplified `16×16 / 32×32` VAE block seams** ([`pipeline/root_photo_anchor.py`](pipeline/root_photo_anchor.py)): added the 21D scene-change taper (`0.18 → 0.38`), required all 3 RGB channels to agree in shift sign, and tapered on `chroma_gap` (`0.06 → 0.12`). Checked across all 35 continuations of the 3-minute Talking Head benchmark with no regression observed.
- **Added 21D scene-change taper to in-loop `Uni21D`** ([`pipeline/uni21d_spectral_anchor.py`](pipeline/uni21d_spectral_anchor.py)): tapers `mean_d_rms` from `0.18 → 0.38` so new scenes are not pulled back toward Shot 1's 21D statistics.

### v2.8.1 · Video sequences and scene-cut links

- Click **Import** on the dashed card to add footage after the current shot or start a new root. Multi-file imports create one shot per file in natural filename order.
- **Keep full range** is on by default. Double-click a shot to inspect borrowed frames and end padding. Previews, mask edits and exports use only the visible range.
- Drag the orange arrow to a matching-size shot to connect it. Drag the yellow dashed line or the **✂️ Cut** label to empty space to disconnect. Press Esc to cancel.
- Includes the RoPE position layout cache fix.

### v2.8.0 · Closed-Loop 21D anchor, One-Take default, Off Light Guard & Talking Head audio fixes

- Added [`pipeline/closed_loop_21d_anchor.py`](pipeline/closed_loop_21d_anchor.py) (`OUTER_SAMPLE` wrapper, `+0.0s`): applies phase-aligned mean contraction, a one-sided minor-eigenvector covariance cap, and 3-band spatial spectral anchoring strictly inside the orthogonal 21D subspace (`P21 = I - U_rgb @ U_rgb.T`), with a 4-step cosine seam ramp, dual framing-change guards (auto-bypassing wide pullbacks), and a bit-exact prefix.
- Updated [`pipeline/root_photo_anchor.py`](pipeline/root_photo_anchor.py) defaults to `strength=1.0, ramp_steps=4` (`Fixed Shot Keystone` keeps `0.75, ramp=10`), alongside in-loop `Uni21D` ([`pipeline/uni21d_spectral_anchor.py`](pipeline/uni21d_spectral_anchor.py)) and Talking Head multi-keyframe `Ref2V-MultiKey`.
- Switched newly created Config nodes' default mode to `One-Take` (saved workflows keep their stored mode); upgraded `Off (Default)` to Light Guard, enabling Closed-Loop 21D + `3D-RGB (1.0, ramp=4)` whenever no external `ref_video` is connected and `spectral_clamp_strength <= 0`.
- Improved Talking Head audio start/end stability: `Auto` audio mode without external `ref_audio` respects `audio_feather_ticks=0` for `Talking Head` and `One-Take`; [`pipeline/refresh_v2.py`](pipeline/refresh_v2.py) adds `select_quiet_window` to prefer a quieter phase-0 root window when the default tail is loudly speaking. See [benchmarks above](#anti-degradation) and [full 5-way report](docs/REF2V_LATENT_REFRESH_EN.md#35-v273--v280-closed-loop-21d-anchor-and-50-second-5-way-comparison).
- Three bridge-only fixes for two-sided regeneration (zero impact on normal forward continuations): [`pipeline/anchor_sink.py`](pipeline/anchor_sink.py) fixes the `bridge_keep_steps % 5` phase shift on `p_idx` under `is_bridge`; [`pipeline/latent_stitcher.py`](pipeline/latent_stitcher.py) raises `load_bridge_context`'s right-lock cap from `22f` to `39f`; [`nodes.py`](nodes.py) wires `[Bridge Ref2V-Latent]` into the bridge branch.

### v2.7.2 · Pure 3D-RGB photometric root anchor (anti-darkening)

- Added [`pipeline/root_photo_anchor.py`](pipeline/root_photo_anchor.py): aligns low-frequency exposure and contrast to the scene root per phase strictly inside the measured 3D linear RGB subspace of `minimax_h3_video_vae_fp16`, with a same-sign highlight guard, scene-cut taper (`0.35 → 0.60`), and 10-step cosine seam ramp. [Implementation & 3-way comparison](docs/REF2V_LATENT_REFRESH_EN.md#34-v272-pure-3d-rgb-photometric-root-anchor-anti-darkening)

### v2.7.1 · One-Take Smart Refresh, Ref2V-Latent and global audio-video sync

- Added `One-Take` gated history refresh preset and `Ref2V-Latent` non-timeline scene-root video latent injection across all non-`Off` modes. [Implementation & benchmarks](docs/REF2V_LATENT_REFRESH_EN.md)
- Added a global exact audio-tick grid with sub-tick Audio RoPE phase compensation (`-1/3 / 0 / +1/3` ticks); legacy archives automatically use monotonic piecewise waveform alignment during continuous export.

### v2.7.0 · Talking Head and adaptive history refresh

- Added `Talking Head` preset and standalone `MiniMax H3 Refresh V2` experimental node; Auto reads the sigma schedule and overlap length, with Euler prediction drift correction. [Technical details & benchmarks](docs/REFRESH_V2_EN.md)

<details>
<summary>Earlier releases (v2.6.0 – v2.2.0)</summary>

- **v2.6.0**: Added [Mask Edit (experimental)](#mask-edit) and SAM 3.1 workflow [`examples/MiniMaxH3_Mask_Edit_SAM31.json`](examples/MiniMaxH3_Mask_Edit_SAM31.json).
- **v2.5.2**: Auto center-crop video import (`<= 10%` crop loss without black bars); upgraded bridge/loop endpoint calibration; cross-cycle linear interpolation for reduced 17-frame ripple; `Deep Sink` skips static FL2VA injection with external `ref_video`.
- **v2.5.1**: Updated H3 RGB channel weights from measured `minimax_h3_video_vae_fp16`; raised right tail-context cap to 39 frames with wrap-around loop Halo; `spectral_clamp_strength` defaulted to `0.0`.
- **v2.5.0**: Added [Clip Bin video import](#import-video) (IN/OUT trimming, 24 fps H3 grid alignment, and auto resolution matching).
- **v2.4.0**: Added [Tail-Context Continuation](#tail-context) (seamless loops, cross-branch head-to-tail bridges, tail-locked openings, and mid-clip shortcuts).
- **v2.3.1**: Added in-place clip renaming, side-by-side clip detail layout with copyable prompts, and scene-cut timeline reordering/reset.
- **v2.3.0**: Added configurable media library directory via `clip_bin_config.json` or `MINIMAX_CLIP_BIN_DIR` with tighter local path checks.
- **v2.2.0**: Added [Two-Sided Regeneration](#two-sided-retake) to retake a mid-sequence clip while keeping the original and rejoining the same downstream clip.

</details>

---

<a id="acknowledgements"></a><a id="-acknowledgements--license"></a>

## Acknowledgements & License

Special thanks to the contributors and open-source projects that inspired this work:

- [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) — for the insightful review in [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) identifying per-clip VAE seam degradation and proposing **combined multi-window latent stitching + single continuous decoding**
- [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context) (H3 temporal grid phase alignment & 5/3 AV scaling)
- [Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite) (Native Masked AV per-stream masking)
- [sfumato-ai/tela](https://github.com/sfumato-ai/tela) (Continuous multi-window decoding & chunked BigVGAN audio decoding with Halo)
- [ComfyUI-NKD-Basic-Tools](https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools) (Masked AV latent packaging, local crop-and-stitch inpainting ideas, and `NKDAVLatent` audio format compatibility)

Licensed under the [MIT License](LICENSE).
