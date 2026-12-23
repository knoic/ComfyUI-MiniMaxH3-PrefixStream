# Ref2V-Latent · Non-Timeline Scene-Root Reference & Closed-Loop 21D Anchoring

[简体中文](REF2V_LATENT_REFRESH_CN.md)

2026-12-23 · Implementation: [pipeline/ref2v_latent_inject.py](../pipeline/ref2v_latent_inject.py) · [pipeline/uni21d_spectral_anchor.py](../pipeline/uni21d_spectral_anchor.py) · [pipeline/root_photo_anchor.py](../pipeline/root_photo_anchor.py) · [pipeline/closed_loop_21d_anchor.py](../pipeline/closed_loop_21d_anchor.py) · Integration: [nodes.py](../nodes.py)

## 1. Purpose and Boundaries

By default during continuation, the model relies primarily on the timeline prefix from the previous clip's tail to preserve appearance and motion. Over multiple rounds of continuation, skin texture and local lighting gradually drift. Without modifying the timeline prefix, `Ref2V-Latent` extracts a phase-0-aligned segment of video latents from the current shot's opening clip (`scene_root`) and appends it as an independent non-timeline reference to the end of `conditioning[*][1]["minimax_refs"]`, giving the DiT direct access to the opening clip's appearance context during sampling.

**Boundaries and Cost**:
- Adds attention overhead for `7` or `12` video latent steps per forward pass (keeping total video steps around `54`; `59` steps for 175-frame windows).
- Verified only on single-character, same-scene Huang Rong footage with fixed seeds; dramatic lighting shifts, severe framing changes, multi-character interactions, or different LoRA/sampler combinations still require separate validation.
- Automatically skipped when an external reference video (`ref_video`) is provided, preventing reference semantic conflicts and extra VRAM usage.

---

## 2. Implementation

### 1. Call Timing and Data Flow

1. `MiniMaxPrefixCacheApplierNode.apply_cache` (in [nodes.py](../nodes.py)) runs after text encoding completes, once the prompt and any user-provided references are finalized.
2. For all modes except `Off (Default)`, it calls `_talking_head_root(ctx_target, v_ctx)` to trace back along the current branch to the scene's opening clip latent (returning `None` upon hitting a scene cut or a head-trimmed root).
3. After `RefreshV2` attachment logic, if no external `ref_video` is detected, it calls `append_root_video_ref(out_cond, scene_root, target_video=out_v)`.
4. This directly reuses the root clip's video latent stored in the Clip Bin without modifying the prompt or running VAE encode/decode.

### 2. Window Selection Rules (`select_root_ref_window`)

| Target Window Latent Steps (Frames) | Root Steps Extracted | Start Step Formula (Phase-0 Aligned) | Example (47-step root) |
| :--- | :---: | :--- | :--- |
| `target_t <= 42` (124f / 141f) | `12` | `max(0, ((root_t - 12 - 5) // 5) * 5)` | `30:42` |
| `target_t > 42` (158f / 175f) | `7` | `max(0, ((root_t - 7 - 5) // 5) * 5)` | `35:42` |
| `root_t < 7` | Skip | — | — |

The start step is aligned to H3 cycle phase 0 (multiples of 5), and skips the last 5 steps of the root clip (the tail padding region) whenever length permits.

### 3. Data Structure and Conflict Handling

The entry appended to the shallow-copied `extra["minimax_refs"]` list is structured as:

```python
{
    "kind": "video",
    "latent_t": count,
    "latent_h": h,
    "latent_w": w,
    "ref_audio_t": 0,
    "latent": z,                # [1, 24, count, H, W], CPU float32
    "audio_latent": None,
    "_minimax_root_ref2v": True,
}
```

- **Non-mutating copy**: Both the `conditioning` entry and the `minimax_refs` list are copied before appending, avoiding pollution of upstream references.
- **Idempotent deduplication**: Repeated calls remove any existing `_minimax_root_ref2v` entry before writing one for the current window.
- **Internal vs. external reference separation**: `has_external_video_reference` (called directly by `_has_video_reference` in `nodes.py`) ignores entries tagged with `_minimax_root_ref2v`, so the internal root reference never triggers the external `ref_video` skip logic.
- **Model layout compatibility**: `PackedLayout` in `comfy/model_base.py` places `kind="video"` references into a `ref_img` segment outside the target timeline (`t = max(t_v, 0.999)`), so it does not constrain the current shot's motion timeline and automatically participates in `ref_lighting_balance` reference weighting inside `anchor_sink.py`.

### 4. Per-Mode Switches and Skip Conditions (v2.8.0)

| `anchor_sink_mode` | Timeline Strategy | `Ref2V` | In-Loop `Uni21D` | `ClosedLoop21D` | `RootPhoto` (3D-RGB) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `One-Take (智能刷新)` *(new-node default)* | Gated `RefreshV2` | `Ref2V-Latent` | On | On | `1.0, ramp=4` |
| `Talking Head (口播模式)` | Quiet-window `RefreshV2` + `PhaseDrift C` | `Ref2V-MultiKey` | On | On | `1.0, ramp=4` |
| `Deep Sink (60s+ 相对锚定)` | Constant 51f relative RoPE anchor | `Ref2V-Latent` | Only when `tail_noise=0` | On | `1.0, ramp=4` |
| `Origin 1f (Global RoPE)` | Global RoPE frame-1 anchor | `Ref2V-Latent` | On | On | `1.0, ramp=4` |
| `Off (Default)` *(Light Guard)* | Keep full parent history | Off | Off | On | `1.0, ramp=4` |
| `Fixed Shot Keystone (固定机位防劣化)` | Slot-0 frame-1 lock | `Ref2V-Latent` | Off | Off | `0.75, ramp=10` |

`Ref2V` is automatically skipped in these cases: opening-shot generation, external `ref_video` detected (`kind` is `video` or `video_audio` without the internal tag), Mask Edit, two-sided regeneration and head-to-tail bridges, missing Clip Bin scene root or head-trimmed root, spatial size mismatch, or NaN/Inf tensors. `ClosedLoop21D` and `RootPhoto` also automatically skip when `spectral_clamp_strength > 0`, in addition to missing scene root or external `ref_video`.

---

## 3. Benchmarks

Local reproduction scripts: `tools/hr_ref2v_test.py` (single-clip) and `tools/hr_talk50_ref2v.py` (50s 10-shot). All experiments ran at 608×832, DMAD 0.8, Euler 6+1 steps, 24 fps.

### 1. Single-Clip Fixed Camera (Shot 5 → 6, seed `624105`, 119 new frames)

| Method | Tail / Full 21D Exc | Common Locations (Full / Tail) | Cheek 8–32 px Energy | Eye HF | Seam Ratio (Blur / Flow) | Eye Rotation | Prefix Err | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` (39f) | 43.44% / 47.55% | 47.98% / 43.22% | 37.04 | 3.11 | 1.61 (1.87 / 2.20) | 0.00° | `1.19e-7` | — |
| `V2` (39f) | 25.30% / 33.03% | 34.17% / 26.40% | 15.51 | 4.01 | 1.76 (1.90 / 2.34) | 0.91° | `0.0` | — |
| `V3-C` (39f) | 13.71% / 22.73% | 23.64% / 15.42% | 15.05 | 4.08 | 1.81 (1.95 / 2.34) | 1.00° | `0.0` | — |
| `Ref2V` (frontend `<Video 1>` + 22f) | 32.16% / 36.69% | 37.20% / 32.01% | 15.39 | 4.74 | 1.26 (1.24 / 1.70) | 0.84° | `1.19e-7` | 177s |
| `Ref2V-Latent` (tail latent + 22f) | 24.16% / 29.29% | 29.32% / 24.30% | 13.94 | 4.49 | 1.41 (1.54 / 2.36) | 0.73° | `1.19e-7` | 125s |

In this sample, `Ref2V-Latent` without `PhaseDrift` still shows higher 21D latent exceedance than `V3-C`, yet its pixel-domain cheek 8–32 px energy (`13.94`) is lower than both `Base` (`37.04`) and `V2` (`15.51`), with `0.73°` eye rotation and 52s less runtime than frontend `Ref2V`.

![Shot 5→6 fixed-camera comparison](../assets/ref2v/ref2v-latent-fixed-compare.jpg)

### 2. Single-Clip Pullback & Turn (`move`, 22f overlap + 7-step root ref)

Left to right: `move_base | move_Off (V2) | move_ref2v22 | move_ref2vlat22`. Across keyframes `f4 → f24 → f48 → f114` in this sample, `move_ref2vlat22` completes the pullback, side turn, and walk-away without visible framing snap-back or ghosting in 112s (frontend `Ref2V` took 205s).

![Pullback and turn comparison](../assets/ref2v/ref2v-latent-move-compare.jpg)

### 3. 50-Second 10-Shot Same-Root Comparison (`HR_TalkingHead_50s_ref2v` vs `v2.7.0`)

Both runs share the exact same `Shot 1` (`clip_20261222_105931_519149_Shot1`), the same 9 line/action prompts (head shake at 31s, hand to cheek at 36s, holding cheek across the 41s join, turn back at 46s), and seeds `624101..624109` (`158f/39f`, `Talking Head`). The new run appends the `[35:42]` 7-step root latent on top of `RefreshV2 + PhaseDrift C`. The 9 continuations took ~`108s`/clip (`120s` for Shot 2), all with `prefix_max_err = 0.0`, and continuous lineage decoding took `84s` (`output/HR_TalkingHead_50s_ref2v/HuangRong_50s.mp4`).

#### Per-Shot Quality Metrics

| Shot | 21D Full Exc (v2.7.0 → New) | Cheek 8–32 px Energy (v2.7.0 → New) | Eye HF (v2.7.0 → New) |
| :---: | :---: | :---: | :---: |
| 1 (shared) | 20.88% → 20.88% | 10.41 → 10.41 | 4.75 → 4.75 |
| 2 | 23.40% → 22.46% | 12.52 → 11.33 | 4.33 → 4.49 |
| 3 | 21.50% → 20.93% | 13.96 → 12.80 | 4.32 → 4.36 |
| 4 | 17.93% → 20.78% | 14.56 → 12.57 | 4.24 → 4.34 |
| 5 | 22.82% → 21.14% | 14.81 → 11.63 | 4.12 → 4.36 |
| 6 | 23.46% → 24.08% | 13.42 → 12.25 | 4.11 → 4.24 |
| 7 | 21.95% → 21.55% | 13.67 → 11.39 | 4.02 → 4.30 |
| 8 (cheek occluded) | 21.62% → 20.34% | 6.15 (n=5) → 17.02 (n=34) | 4.16 → 4.46 |
| 9 | 23.55% → 23.77% | 14.06 → 9.01 | 4.71 → 4.92 |
| 10 | 22.08% → 22.23% | 11.83 → 11.45 | 5.19 → 4.50 |

- Across the 8 unoccluded continuation shots with complete frame matches (Shots 2–7, 9–10), cheek 8–32 px energy is lower than `v2.7.0` on every shot (mean `13.60 → 11.55`, about -15.1%); Shot 8 has only 5 vs. 34 valid frames due to hand occlusion and is excluded from direct comparison.
- Eye HF is higher than `v2.7.0` on Shots 2–9 and lower on Shot 10 (`5.19 → 4.50`, slight pose/lighting difference).
- Mean 21D full exceedance stays flat (`22.03% → 21.92%`, range `20.34%–24.08%`) with no monotonic climb across clips.

#### 9 Normalized Seam Ratios

| Seam (Time) | Raw Seam Ratio (v2.7.0 → New) | Gaussian Blur σ=3 (v2.7.0 → New) | Flow-Warped (v2.7.0 → New) |
| :--- | :---: | :---: | :---: |
| `1→2` (6.58s) | 1.187 → 1.126 | 1.270 → 1.177 | 1.440 → 1.395 |
| `2→3` (11.54s) | 1.711 → 1.048 | 1.683 → 1.139 | 1.451 → 1.178 |
| `3→4` (16.50s) | 0.601 → 1.678 | 0.692 → 1.587 | 0.910 → 1.434 |
| `4→5` (21.46s) | 1.857 → 1.507 | 2.088 → 1.566 | 1.962 → 1.412 |
| `5→6` (26.42s) | 1.688 → 1.882 | 1.697 → 1.938 | 1.504 → 1.649 |
| `6→7` (31.38s, head shake) | 2.328 → 1.932 | 2.776 → 2.342 | 1.884 → 2.032 |
| `7→8` (36.33s, hand raise) | 1.019 → 0.902 | 0.982 → 0.873 | 1.010 → 0.996 |
| `8→9` (41.29s, palm on cheek) | 1.630 → 1.362 | 1.716 → 1.425 | 1.403 → 1.332 |
| `9→10` (46.25s, turn back) | 0.900 → 0.903 | 0.865 → 0.871 | 0.931 → 1.050 |

- Peak seam ratio dropped from `2.328` to `1.932` and mean from `1.436` to `1.371`; raw ratios on `3→4`, `5→6`, and `9→10` were higher than `v2.7.0`.
- Visual inspection of the 4 large-motion handovers (31s / 36s / 41s / 46s) shows no cut or obvious jump. Raw local JSON: `output/HR_Snap7/talk50_v27_vs_ref2v.json`.

![50-second 10-shot face timeline comparison (v2.7.0 vs Ref2V-Latent)](../assets/ref2v/talk50-v27-vs-ref2v-faces.jpg)

![50-second 4 large-motion seam handovers comparison (31s / 36s / 41s / 46s)](../assets/ref2v/talk50-v27-vs-ref2v-seams.jpg)

### 3.4 v2.7.2 Pure 3D-RGB Photometric Root Anchor (Anti-Darkening)

[`pipeline/root_photo_anchor.py`](../pipeline/root_photo_anchor.py) runs via an `OUTER_SAMPLE` wrapper after sampling completes to correct progressive darkening and mild saturation compression in long continuations:

- **Pure 3D linear RGB subspace**: Projects only the clean portion of the scene root `r_clean = root[:, :, :max(5, T_r-5)]` and the newly generated body `v[:, :, prefix_steps:]` into the measured 3D linear RGB subspace of `minimax_h3_video_vae_fp16` (`_H3_LATENT_RGB_FACTORS`), computes per-phase (`p0` and `p1..4`) quantile shifts and span ratios, and projects back via ridge pseudo-inverse (`_H3_RGB_RIDGE_PINV`). The orthogonal 21D texture/structure/motion subspace receives zero perturbation, and the protected prefix stays bit-exact.
- **Dual guards and seam ramp**: Applies clamped shift (`±0.18`) and scale (`[0.92, 1.12]`) only when channel median `q50` and highlight `q90` drift in the same direction, avoiding wash-out when darker foregrounds appear alongside brighter skies/highlights during wide pullbacks; linearly tapers to 0 as `mean(|q50_v - q50_r|)` rises from `0.35 → 0.60`; applies a 10-step cosine seam ramp (default `strength=0.75`).
- **Activation rules**: Automatically enabled on non-`Off` modes alongside `Ref2V-Latent`; auto-skipped when `spectral_clamp_strength > 0`, an external `ref_video` is connected, or no scene root is available.

#### 50-Second 10-Shot 3-Way Comparison (`v2.7.0` / `v2.7.1` / `v2.7.2`)

Using the same `Shot 1`, the same 9 line/action prompts, and seeds `624101..624109` (`158f/39f`, `Talking Head`):

| Shot | Global `Y` (v2.7.0 / v2.7.1 / v2.7.2) | Cheek 8–32 px Energy | Eye HF | 21D Full Exc |
| :---: | :---: | :---: | :---: | :---: |
| 1 (shared) | 139.78 / 139.78 / 139.78 | 10.41 / 10.41 / 10.46 | 4.75 / 4.75 / 4.75 | 20.88% / 20.88% / 20.88% |
| 2 | 135.87 / 135.35 / 138.15 | 12.52 / 11.33 / 11.12 | 4.33 / 4.49 / 4.76 | 23.40% / 22.46% / 24.12% |
| 3 | 133.97 / 133.08 / 138.05 | 13.96 / 12.80 / 11.63 | 4.32 / 4.36 / 4.76 | 21.50% / 20.93% / 19.89% |
| 4 | 132.36 / 131.14 / 138.15 | 14.56 / 12.57 / 13.27 | 4.24 / 4.34 / 4.68 | 17.93% / 20.78% / 19.70% |
| 5 | 131.27 / 130.66 / 138.06 | 14.81 / 11.63 / 13.24 | 4.12 / 4.36 / 4.87 | 22.82% / 21.14% / 22.40% |
| 6 | 130.87 / 130.31 / 138.18 | 13.42 / 12.25 / 11.48 | 4.11 / 4.24 / 4.61 | 23.46% / 24.08% / 22.57% |
| 7 | 131.12 / 130.48 / 137.96 | 13.67 / 11.39 / 9.61 | 4.02 / 4.30 / 4.59 | 21.95% / 21.55% / 20.68% |
| 8 (cheek occluded) | 131.52 / 133.33 / 138.29 | 6.15 / 17.02 / 18.15 | 4.16 / 4.46 / 3.63 | 21.62% / 20.34% / 20.90% |
| 9 | 128.78 / 130.16 / 137.47 | 14.06 / 9.01 / 8.77 | 4.71 / 4.92 / 5.22 | 23.55% / 23.77% / 24.88% |
| 10 | 132.37 / 128.83 / 137.52 | 11.83 / 11.45 / 12.97 | 5.19 / 4.50 / 5.92 | 22.08% / 22.23% / 24.37% |

- Global `Y` across Shots 2–10: `v2.7.2` held at `137.47–138.29` (mean `137.98`, Shot 10 `137.52`), clearly suppressing progressive darkening versus `v2.7.1` (`128.83–135.35`, mean `131.48`, Shot 10 `128.83`) and `v2.7.0` (`128.78–135.87`, mean `132.01`, Shot 10 `132.37`).
- Across the 8 unoccluded continuations (Shots 2–7, 9–10): mean eye HF `4.93` (`v2.7.1`: `4.44`, `v2.7.0`: `4.38`); mean cheek 8–32 px energy `11.51` (`v2.7.1`: `11.55`, `v2.7.0`: `13.60`); mean 21D full exceedance (Shots 2–10) `22.17%` (`v2.7.1`: `21.92%`, `v2.7.0`: `22.03%`).
- Across the 9 seams: `v2.7.2` raw mean `1.301` (peak `1.932`) vs. `v2.7.1` (`1.371`, peak `1.932`) and `v2.7.0` (`1.436`, peak `2.328`); flow-warped mean `1.252` (peak `1.698`) vs. `v2.7.1` (`1.386`, peak `2.032`) and `v2.7.0` (`1.388`, peak `1.962`).
- This 10-shot export also re-verified the `Scheme C` global audio grid: `1229f == 2048 audio ticks`, with no legacy piecewise resampling fallback and waveform seam offsets inside `{-8.38, +8.38, +0.00} ms`. Raw local JSON: `output/HR_Snap7/talk50_3way.json`.

![50-second 10-shot face 3-way comparison (v2.7.0 vs v2.7.1 vs v2.7.2)](../assets/ref2v/talk50-3way-faces.jpg)

![50-second 4 large-motion seam handovers 3-way comparison (31s / 36s / 41s / 46s)](../assets/ref2v/talk50-3way-seams.jpg)

### 3.5 v2.7.3 & v2.8.0 Closed-Loop 21D Anchor and 50-Second 5-Way Comparison

[`pipeline/closed_loop_21d_anchor.py`](../pipeline/closed_loop_21d_anchor.py) runs inside `WrappersMP.OUTER_SAMPLE` (`+0.0s`, zero extra VRAM/tokens/NFE), forming a strictly orthogonal decomposition with `root_photo_anchor(strength=1.0, ramp_steps=4)`:

- **Strictly orthogonal 21D subspace**: Uses `P21 = I - U_rgb @ U_rgb.T` (where `U_rgb` is the QR orthonormal basis of `_H3_LATENT_RGB_FACTORS`) to isolate 3D linear RGB from the 21D texture/structure/motion subspace; 3D-RGB leakage `< 1e-5`, protected prefix bit-exact.
- **Three cooperating corrections + 4-step cosine seam ramp**: (1) phase-aligned (`0..4`) median-weighted mean contraction (`mean_strength=1.0`, `mean_clamp=0.14`); (2) one-sided minor-eigenvector variance cap on the root 21D covariance eigenbasis (preserving top `keep_top_k=6` motion/structure directions, `cov_strength=0.80`, `cov_max_ratio=1.04`); (3) 3-band (LF / MID / HF) spatial spectral anchor inside the 21D subspace (`spec_strength=0.45`).
- **Dual framing-change guards (auto-bypass taper)**: Mean shift `mean_d_rms` linearly tapers to 0 over `0.18 → 0.38`, and minor-eigenvalue max ratio `cov_max_ratio` linearly tapers to 0 over `1.60 → 2.20`, so wide pullbacks (e.g., `MOVE`, measured `mean_d_rms=0.478`, `cov_max_ratio=3.332`) automatically bypass to preserve camera motion; 3D-RGB `root_photo_anchor` keeps its `0.35 → 0.60` luminance-difference taper.

#### Strong-Drift Single-Clip Ablation (Shot 5 → 6, seed `624105`, `output/exp_antidrift_results.json`)

| Variant | Tail / Full 21D Exc | Cheek 8–32 px | Eye HF | Global `Y` | `mean_L2` | `ch16` | Seam Flow Ratio | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` (39f) | 43.44% / 47.55% | 37.04 | 3.11 | — | — | — | 2.20 | — |
| `R0_v273` (v2.7.3) | 13.08% / 21.08% | 11.83 | 4.67 | 137.77 | 0.2540 | +0.1595 | 1.857 | 120.6s |
| **`R10_R7_Ramp4` (v2.8.0)** | **10.77% / 18.40%** | **11.44** | **4.67** | **140.01** | **0.0790** | **+0.0293** | **1.618** | **80.4s** |

#### 50-Second 10-Shot 5-Way Comparison Means (`output/talk50_5way.json`, shared Shot 1: `full_exc=20.88%`, `cheek=10.37`, `eye=4.75`, `Y=140.72`)

Means across Shots 2–10 (cheek 8–32 px and eye HF across the 8 unoccluded shots: Shots 2–7, 9–10); 9 seams shown as mean (peak in parentheses):

| Version | 21D Full Exc | Cheek 8–32 px | Eye HF | Global `Y` | `mean_L2` | `ch16` | `ch22` | `stdR 0–13 / 14–23` | Seam Raw (max) | Seam Flow (max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.7.0` | 22.03% | 13.60 | 4.38 | 132.90 | 0.3922 | +0.2017 | +0.1390 | 0.972 / 1.046 | 1.436 (2.328) | 1.388 (1.962) |
| `v2.7.1` | 21.92% | 11.55 | 4.44 | 132.39 | 0.3694 | +0.1806 | +0.1283 | 0.974 / 1.047 | 1.371 (1.932) | 1.386 (2.030) |
| `v2.7.2` | 22.17% | 11.51 | 4.93 | 138.86 | 0.3158 | +0.1784 | +0.1061 | 0.988 / 1.043 | 1.301 (1.932) | 1.251 (1.697) |
| `v2.7.3` | 19.82% | 10.49 | 5.01 | 138.61 | 0.2285 | +0.1179 | +0.0627 | 1.002 / 1.033 | 1.147 (1.756) | 1.105 (1.573) |
| **`v2.8.0`** | **17.21%** | **10.24** | 4.94 | **140.22** | **0.0407** | **+0.0061** | **+0.0057** | **0.999 / 1.019** | **1.137 (1.566)** | **1.058 (1.286)** |

- `v2.8.0` vs. `v2.7.3`: `mean_L2` reduced by **82.2%**, `ch16` by **94.8%**, and `ch22` by **90.9%**; vs. `v2.7.0`: `mean_L2` reduced by **89.6%**.
- Both mean 21D full exceedance (`17.21%`) and cheek band energy (`10.24`) sit below the shared opening Shot 1 baseline (`20.88%` / `10.37`), with `prefix_max_err = 0.0` on every continuation and zero added sampling time (`+0.0s`).

![50-second 10-shot face 5-way comparison (v2.7.0 – v2.8.0)](../assets/ref2v/talk50-5way-faces.jpg)
