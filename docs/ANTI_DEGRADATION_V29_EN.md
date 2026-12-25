# Anti-Degradation Architecture & Benchmarks (v2.9.0)

[简体中文](ANTI_DEGRADATION_V29_CN.md) · [Back to README](../README_EN.md) · [3-Min 36-Shot Report](TALK3MIN_V28_EN.md) · [Ref2V-Latent & Closed-Loop 21D Report](REF2V_LATENT_REFRESH_EN.md)

---

## 1. Four-Layer Anti-Degradation Pipeline (v2.9.0)

| Layer | Module | Mechanism | Overhead |
| :--- | :--- | :--- | :---: |
| **1. Decode & Audio Base** | `Clip Bin Lineage Decode` / `Context AV VAE Decode` · [`pipeline/audio_stabilizer.py`](../pipeline/audio_stabilizer.py) | Stitching in AV latent space followed by a single continuous Video VAE pass + chunked BigVGAN Halo audio decoding (`256 core + 32 halo` + `2ms` raised-cosine Halo micro-crossfade + smooth studio broadband downward pause expander and soft-knee limiter), plus a global integer Audio Tick grid & sub-tick RoPE phase compensation (`-1/3 / 0 / +1/3`) | Reduces cold-start seams, chunk-edge steps & cumulative A/V drift |
| **2. In-Loop Stability & Attention Anchoring** | [`pipeline/refresh_v2.py`](../pipeline/refresh_v2.py) · [`pipeline/uni21d_spectral_anchor.py`](../pipeline/uni21d_spectral_anchor.py) · [`pipeline/midblock_attn_sink.py`](../pipeline/midblock_attn_sink.py) · [`pipeline/anchor_sink.py`](../pipeline/anchor_sink.py) | Keeps the last 2 video steps and parent audio while overwriting the first `10` video latent steps with root history (`select_quiet_window` reduces lip/audio clashes); combines `Uni21D`, sigma-annealed `InLoop CORAL-v4` (`0.68 → 0.32`), `SW-OT`, excess-only bokeh damping, and `ST-HF-CORAL-21D` / zero-mean `RGB3D` HF boil damping; `blocks 18–30` `MidBlock-AttnSink` (`Talking Head` only) and `blocks 31–47` FastStream `Anchor Sink` (`head_forcing`) stabilize appearance and lighting | `0` extra tokens / NFE (~`2ms`/call fused LSE) |
| **3. Post-Sample Orthogonal Loop & Guards** | [`pipeline/closed_loop_21d_anchor.py`](../pipeline/closed_loop_21d_anchor.py) · [`pipeline/root_photo_anchor.py`](../pipeline/root_photo_anchor.py) · [`pipeline/rolling_scene_anchor.py`](../pipeline/rolling_scene_anchor.py) · [`pipeline/one_take.py`](../pipeline/one_take.py) | Orthogonal `OUTER_SAMPLE` decomposition (`P21 = I - U_rgb @ U_rgb.T`, 3D-RGB leakage `< 1e-5`): 21D mean contraction + covariance cap + spatio-temporal HF boil damping; 3D linear RGB exposure lock (`1.0, ramp=4`, with 21D scene-change taper and `chroma_gap` guards); `One-Take` adds Rolling Scene Anchor, Shot-2 `root_interior_framing_score`, and a `drift > 0.35 & framing < 0.85` scene-drift guard, keeping prefixes bit-exact | `+0.0s` (no extra VRAM/tokens/NFE) |
| **4. Non-Timeline A/V Reference** | [`pipeline/ref2v_latent_inject.py`](../pipeline/ref2v_latent_inject.py) · [`pipeline/root_ref2a.py`](../pipeline/root_ref2a.py) | `Ref2V-Latent` / `Ref2V-MultiKey` appends phase-0 scene-root video latents to `minimax_refs`; in `Talking Head`, `Ref2A` appends a 2.0s active-speech Shot-1 slice as a native `kind="audio"` ref (no prompt edits or off-manifold 32D audio latent warping) | +7/+8/+12 video steps, +160 audio tokens (~`0.54%`; skipped on external refs or `One-Take` move/roll) |

### Preset Technical Matrix

| Preset | Active Strategy |
| :--- | :--- |
| **One-Take (Default)** | `framing >= 0.90` (with Shot-2 `root_interior_framing_score`): gated `RefreshV2` + `Ref2V-Latent` + `Uni21D`; `< 0.90`: skips `Ref2V`/`Uni21D`; `framing < 0.65` or `drift > 0.35 & framing < 0.85`: also skips `ClosedLoop21D`/`RootPhoto`; `MidBlock-AttnSink` disabled; after 2 settled clips in a new scene with sufficient sharpness, rolls `scene_root` automatically |
| **Talking Head** | Quiet-window `RefreshV2` + `Ref2V-MultiKey` + native `Ref2A` + `MidBlock-AttnSink` + `Uni21D` + `InLoop/Outer ClosedLoop21D (ST-HF)` + `3D-RGB (1.0, ramp=4)` |
| **No-Ref 60s+ (Deep Sink)** | Constant `51f` relative RoPE + `Ref2V-Latent` + `ClosedLoop21D` + `3D-RGB (1.0, ramp=4)` (`Uni21D` when `tail_noise_aug=0`) |
| **Off (Light Guard)** | `ClosedLoop21D` + `3D-RGB (1.0, ramp=4)` only (no `RefreshV2` / `Ref2V` / `Ref2A` / `Uni21D` / `MidBlock`) |

> Legacy `Origin 1f (Global RoPE)` is hidden from the Config Studio UI (the backend enum stays supported for older workflows).

### Continuous Decoding & Auto-Skip Rules

- **Causal 3D Video VAE cold-start effect**: decoding each clip from zero state softens the first frames and shifts brightness/color at boundaries. `Clip Bin Lineage Decode` stitches in latent space and runs one continuous Video VAE pass + chunked BigVGAN Halo audio decoding; `Context AV VAE Decode` prepends the previous clip's latent during preview and crops only newly generated frames.
- **Additional guards**: `spectral_clamp_strength` (default `0.0`), `ref_lighting_balance` (default `x1.6`, blocks 31–47), `dit_feature_guard` (default `0.55`, blocks 26–47), and bridge/loop tail calibration.
- **Auto-skip conditions**: when external `ref_video` is connected, `Ref2V`, `ClosedLoop21D`, `RootPhoto`, and static FL2VA `cond` injection are skipped; when `spectral_clamp_strength > 0` or no scene root exists, `ClosedLoop21D` and `RootPhoto` are skipped; legacy `Fixed Shot Keystone` keeps `Ref2V-Latent` + `RootPhoto(0.75, ramp=10)`.

---

## 2. 50-Second 10-Shot Talking Head Benchmarks (v2.7.0 → v2.9.0)

Same Shot 1, prompts, and seeds (608 × 832, 24 fps, DMAD 0.8, Euler / simple 6+1 steps, `158f/39f`; averages across Shots 2–10; cheek/eye across the 8 unoccluded shots: Shots 2–7, 9–10; peak of 9 seams in parentheses).

![50-second 10-shot face timeline 5-way comparison (v2.7.0 – v2.8.0)](../assets/ref2v/talk50-5way-faces.jpg)

### 1. v2.7.0 – v2.8.0 Progression

| Version | Key Addition | 21D Exc ↓ | Cheek 8–32 px ↓ | Eye HF ↑ | Luma `Y` | `mean_L2` ↓ | `ch16` | Seam Flow (max) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shot 1 Baseline | Shared opening clip | 20.88% | 10.37 | 4.75 | 140.72 | — | — | — |
| `v2.7.0` | `RefreshV2` + `PhaseDrift C` | 22.03% | 13.60 | 4.38 | 132.90 | 0.3922 | +0.2017 | 1.388 (1.962) |
| `v2.7.1` | `+ Ref2V-Latent` | 21.92% | 11.55 | 4.44 | 132.39 | 0.3694 | +0.1806 | 1.386 (2.030) |
| `v2.7.2` | `+ 3D-RGB (0.75, ramp=10)` | 22.17% | 11.51 | 4.93 | 138.86 | 0.3158 | +0.1784 | 1.251 (1.697) |
| `v2.7.3` | `+ Ref2V-MultiKey` + `Uni21D` | 19.82% | 10.49 | 5.01 | 138.61 | 0.2285 | +0.1179 | 1.105 (1.573) |
| **`v2.8.0`** | **`+ ClosedLoop21D + 3D-RGB (1.0, ramp=4)`** | **17.21%** | **10.24** | 4.94 | **140.22** | **0.0407** | **+0.0061** | **1.058 (1.286)** |

### 2. v2.8.0 vs v2.9.0 Joint A/V Anti-Degradation

| 50s 10-Shot Talking Head (Shots 2–10) | `21D Exc` ↓ | `corrD` ↓ | `evMin` →1 | `tdR` ↓ | `ch16` →0 | Luma `Y` | `f/bg` ↑ | Vocal `HNR` ↑ | Floor `nf10` ↓ | Clip `c99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.8.0` | 17.21% | 0.1041 | 1.058 | 1.070 | +0.0061 | 140.22 | 1.548 | 6.36 dB | 0.00183 | 0 |
| **`v2.9.0`** | **15.91%** | **0.0731** | **1.037** | **1.032** | **+0.0003** | **139.91** | **1.648** | **7.04 dB** | **0.00096** | **0** |

### 3. 3-Minute Tail Causal A/B (`S33 → S36`)

| Variant | `S35–S36` Vocal `HNR` ↑ | `SF1-5k` Flatness ↓ | `Buz3-8k` 3–8kHz Ratio ↓ | `S36 f/bg` ↑ | MFCC `simCtrl` (Echo Check) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v2.9.0` visual stack (no `Ref2A`) | 7.23 dB | 0.0456 | 0.0144 | 2.981 | Baseline |
| **`v2.9.0` + Native `Ref2A` (Default)** | **7.74 dB** (`S36: 8.46`) | **0.0388** (`-14.8%`) | **0.0069** (`-52.4%`) | 2.644 | **0.86–0.96** (no word echo observed) |

> Scope: `v2.9.0` post-sample anchoring adds `+0.0s`, fused CUDA-LSE `MidBlock-AttnSink` takes `~2ms`/call, `Ref2A` adds `160 tokens` (~`0.54%` sequence length), and `prefix_max_err = 0.0`. On Pullback safety (`S5`), `stdR = 0.996` and `lap_center = 141.9` with no observed color shift or foliage softening.

---

## 3. 3-Minute 36-Shot Continuous Talking Head (v2.8.0 Original)

**36 consecutive shots (4,320 frames / 180.00s)** from the same opening clip with `prefix_max_err = 0.0` throughout (full report: [TALK3MIN_V28_EN.md](TALK3MIN_V28_EN.md)):

| Metric | Shot 1 Baseline | Min 1 (2–12) | Min 2 (13–24) | Min 3 (25–36) | All 2–36 Mean | Slope / Shot |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 21D Full Exc ↓ | 20.88% | 17.10% | 15.34% | 15.97% | **16.11%** | `-0.0442%` |
| Cheek 8–32 px ↓ | 10.37 | 10.22 | 9.39 | 9.81 | **9.78** | `-0.0169` |
| Eye HF ↑ | 4.75 | 4.90 | 4.85 | 4.92 | **4.89** | `+0.0039` |
| Global Luma `Y` | 140.72 | 140.26 | 139.70 | 139.47 | **139.79** | `-0.0382` |
| `mean_L2` ↓ | 0.0298 | 0.0405 | 0.0559 | 0.0750 | **0.0576** | `+0.0017` |

---

## 4. Additional Ablations & Rolling Scene Anchor

### 1. Rolling Scene Anchor (v2.8.3, Red Corridor → Settled Bamboo Forest `S5–S8`, `896×576`)

| Variant (`S8` / `S5→S8` trend) | `S7/S8` Time | `21D` Full / Tail | `mean_L2` | `ch16_d` | `stdR 0–13 / 14–23` | Luma `Y` | `LapCtr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.8.2` (anchors off after scene leave) | `80.3s / 80.3s` | 13.86% / 12.82% | 1.3625 | +0.9254 | 0.939 / 1.095 | 91.07 → 83.47 | 107.2 |
| `Ref2V-Latent` only (Rolling V1) | `88.5s / 88.7s` | 14.07% / 14.17% | 1.2879 | +0.8483 | 0.941 / 1.082 | 91.76 → 84.49 | 110.3 |
| **`v2.8.3` Rolling + 4-layer (no `Ref2V`)** | **`80.7s / 80.8s`** | **4.66% / 3.69%** | **0.0496** | **-0.0002** | **0.998 / 1.004** | **99.58 → 100.17** | **136.3** |

- **50s Talking Head without `Ref2V`**: keeping the 4-layer stack without `Ref2V-MultiKey` gave Shots 2–10 mean `21D` 15.93% (vs 17.21%), `mean_L2` 0.0454 (vs 0.0407), and `Y` 139.76 (vs 140.16), with a slight `L2` rise in `S8–S10`, so `Talking Head` retains `Ref2V-MultiKey` by default.

### 2. Severe Single-Clip Drift Ablation (Shot 5 → 6, seed `624105`, 119 new frames)

| Variant | Tail / Full 21D Exc | Cheek 8–32 px | Eye HF | Global `Y` | `mean_L2` | `ch16` | Seam Flow Ratio | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` (39f) | 43.44% / 47.55% | 37.04 | 3.11 | — | — | — | 2.20 | — |
| `V2` (39f) | 25.30% / 33.03% | 15.51 | 4.01 | — | — | — | 2.34 | — |
| `V3-C` (39f) | 13.71% / 22.73% | 15.05 | 4.08 | — | — | — | 2.34 | — |
| `Ref2V-Latent` (22f) | 24.16% / 29.29% | 13.94 | 4.49 | — | — | — | 2.36 | 125s |
| `R0_v273` (v2.7.3) | 13.08% / 21.08% | 11.83 | 4.67 | 137.77 | 0.2540 | +0.1595 | 1.857 | 120.6s |
| **`R10_R7_Ramp4` (v2.8.0)** | **10.77% / 18.40%** | **11.44** | **4.67** | **140.01** | **0.0790** | **+0.0293** | **1.618** | **80.4s** |

![Shot 5→6 fixed-camera comparison](../assets/ref2v/ref2v-latent-fixed-compare.jpg)

### 3. Wide Pullback Guard & 50-Second Large-Motion Seams

Dual framing-change guards linearly taper corrections to zero as `mean_d_rms` rises over `0.18 → 0.38` and `cov_max_ratio` rises over `1.60 → 2.20`. Wide pullbacks such as `MOVE` (`mean_d_rms=0.478`, `cov_max_ratio=3.332`) automatically bypass.

![Pullback and turn comparison](../assets/ref2v/ref2v-latent-move-compare.jpg)

![50-second 4 large-motion seam handovers 3-way comparison (31s / 36s / 41s / 46s)](../assets/ref2v/talk50-3way-seams.jpg)
