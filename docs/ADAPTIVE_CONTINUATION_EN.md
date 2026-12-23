# Long-Video Anti-Degradation Proposal · Handover-Tail History Texture Control

[简体中文](ADAPTIVE_CONTINUATION_CN.md)

> **Round-2 Update** — The [single-step propagation study on real H3 weights](H3_PROPAGATION_STUDY_EN.md) did not observe the weak smoothing below reducing perturbation sensitivity on newly generated frames. Promotion as the preferred upgrade is paused; this page is preserved as an early hypothesis and baseline design.

Based on PrefixStream v2.3.1 (`fd849e8`) and the Huang Rong sample, 2026-12-18. This document is a design proposal with offline experiments. Sampler, defaults, and media library remained unmodified.

**Test one change first.** On every handover, measure only the history actually entering the next clip. Only when flat regions show persistent texture anomalies under similar framing and motion should a gentle adjustment be made to the copied video prefix fed into the DiT. Preserve raw stitched data and near-seam motion cues. Evaluate replacing always-on prefix hidden smoothing with this while holding all other variables fixed. The goal is reducing later-clip skin mottling while keeping eyelashes, embroidery, expressions, and camera moves intact.

## 1. Setting Priorities from Real Footage

Reconstructing 20 clip records via `parent_clip_id` and checking the matching output PNG workflows: both main chains used 768×1024, 24 fps, 158-frame windows, video/audio shift `12/3`, original reference image, Native Masked AV, and Context AV VAE Decode. Both used SLA sparsity `0.8`, Heavy Enforcement, Anchor Off, tail noise `0`, and spectral/hidden guard `0.55`.

| Route | Actual Length | Sampling & Inheritance | Comparison Limits |
|---|---:|---|---|
| A · Shot 1→11 | 1,348 frames, 56.17s | Euler / simple 20 steps, 39f (12 latent steps), Auto audio | Ref weight 1.6; includes push/pull, backlight, and speech |
| B · Shot 14→19 | 668 frames, 27.83s | DMAD 4-step LoRA, ER-SDE / beta, 56f (17 latent steps), Native Audio Guide | Shot 16 ref weight 1.0, others 1.6 |
| Branches & standalone root | Checked separately | Shot 12 off 1, 13 off 8, 20 standalone root with another 4-step LoRA | 12 lacks persisted spectral baseline; 9 and 13 share prompt but differ in seed and audio mode |

All 15 seams across both main chains were verified. Route A's max absolute prefix difference against the parent tail was ~`2.38e-7`; Route B's was `0`. Saved spectral baselines on all continuations matched recomputation from their roots, lowering priority for copy bugs or overwritten root baselines.

### Whole-clip averages miss handover changes

Reusing [existing spectral calculations](../pipeline/anchor_sink.py) (3×3 residual and flatness weights), the table below uses cycle phases 1–4, divides each channel RMS by its chain's root baseline, and lists the lower median across 24 channels plus how many channels exceed `1.02×`. `body` excludes overlap; `tail` takes the last 12 or 17 steps matching overlap length (the final clip simulates the next handover).

| Shot | Body Ratio | Tail Ratio | Channels > 1.02× (Body → Tail) | Design Implication |
|---|---:|---:|---:|---|
| 6 | 1.010 | 1.041 | 10 → 22 | Body looks close to baseline; tail warrants inspection |
| 8 | 0.871 | 0.825 | 5 → 0 | Tight close-up; avoid weakening detail further |
| 11 | 0.950 | 0.928 | 8 → 1 | Do not increase smoothing monotonically by clip index |
| 19 | 1.045 | 1.087 | 19 → 20 | Good candidate to test sustained 4-step tail excess |

On Shot 8, the Euclidean distance of latent linear-RGB proxy `p95` from the root jumped from `0.026` (body) to `0.259` (tail). Face coverage and bokeh shifts alone can cause this. **Spectral ratios and white-point distances are screening signals only** — they cannot judge skin cleanliness, identity drift, or desired exposure changes. In full-resolution tail frames, Shot 1 already shows a tiny nose-bridge speck, so fixed features reappearing in close-ups must not be blamed as noise.

### Seams are a separate issue

The RGB MAE between Shot 1's archived tail frame and Shot 2's first new frame was `0.0926`, vs. `0.0114` for `1→12` off the same parent. The former showed a visible eye/mouth jump. Downscaling archived MP4s by area to 192×256 and dividing the seam frame difference by the pooled median of the previous 9 and next 10 frame differences yielded `4.97` vs. `0.65`. Fast camera motion `7→8` had PNG diff `0.0754`, yet normalized locally to only `0.96`.

Thus check `1→2` action start, prompt, seed, and decode path first. Preview MP4s contain compression error and `1→12` changed prompt and seed, preventing single-variable attribution. Retests must continuously decode the same latents and measure on uncompressed frames. If only previews look wrong, check `used_prev_context`, crop offsets, and fallback logs first.

## 2. Check Whether Local Processing Helps First

The [read-only CPU probe](../tools/probe_local_drift.py) ran across Route A (10 continuations), Route B (5 continuations), and a white-background experimental chain (11 continuations), excluding prefixes and the first 3 new latent steps. In the top ~10% flattest regions (7×7 averaged flatness), it either amplified existing 3×3 HF residuals by 50% or injected equal-RMS white noise. Multiple thresholds were explored; Huang Rong served as the exploration set.

Using archived latent `x` as the clean reference, recovery rate is `100 × (1 − RMS(F(x+δ)−x) / RMS(δ))` over all tested positions (penalizing unintended edits elsewhere). Unperturbed change is `100 × RMS(F(x)−x) / RMS(x)`. Per-clip medians in `%`:

| Method | A Gain Rec | A Noise Rec | A Untouched Δ | B Gain Rec | B Noise Rec | B Untouched Δ |
|---|---:|---:|---:|---:|---:|---:|
| `current` · existing post-sample spatial clamp | 0.196 | 0.045 | 0.0175 | 0.287 | 0.044 | 0.0161 |
| `local` · weighted by local excess | 2.390 | 0.240 | 0.0874 | 3.094 | 0.455 | 0.1004 |
| `bounded` · above capped at 0.05% total change | 0.615 | 0.134 | 0.0500 | 0.767 | 0.152 | 0.0500 |
| `flat_only` · uniform weak flat damping, same cap | **0.748** | **0.313** | 0.0500 | **0.879** | **0.338** | 0.0500 |

**Trade-off.** Under the same budget, both Huang Rong chains favored the simpler `flat_only`, whereas on the white-background chain `bounded` (`1.752%`) beat `flat_only` (`1.394%`), so `bounded` is retained as a white-background control. Unbounded `local` recovers more gain while modifying more original signal and is excluded.

**Evidence boundaries.** Both test masks and candidate operators rely on flatness, naturally favoring flat-region operators. `current` replays only post-sample spatial clamping (white-point and shadow off), not full sampling. Original archives may already contain drift. These figures characterize operator response to synthetic perturbations only; prefix-copy placement, triggering, cross-clip propagation, and visual quality still require live runs.

## 3. Sampling Design

### 3.1 Decide at handover time

Once [Continuation Applier](../nodes.py) obtains the actual plan from `apply_native_masked_av`, extract history from `out_v[:, :, :context_steps]`, when the true overlap and cut point are known without guessing future overlap choices (22 / 39 / 56f).

1. **Keep root statistics immutable.** Build a compact 5-step cycle summary from the scene root: 8×8 low-frequency framing, luminance quantiles, edge density, same-phase cross-cycle deltas, and flat-region HF distributions. Framing signatures reuse `_framing_signature_rgb8` projection ideas (mean-subtracted, contrast-normalized; exposure tracked separately). Store statistics only—no extra reference image tokens.
2. **Match comparable framing.** Pick the two most similar root cycles for each complete 5-step prefix cycle. Initial gates: normalized framing cosine ≥ `0.80` and edge-density gap ≤ `0.10`. Bypass added edits and log reasons on fast push/pull, back views, occlusion, framing mismatch, or insufficient root history. Never detect scene cuts from white-point distance alone.
3. **Confirm persistent anomaly.** Group phase `0` and phases `1–4`, dividing by same-phase matched root baselines. Initially vote using `1–4` only (log `0` separately). A cycle flags when ≥ 16/24 channels exceed `1.02×` and flat-region residual RMS `p90` exceeds the matched baseline by > 8%. Trigger only after two consecutive full cycles flag. Veto if flat coverage < 5%, edge energy ratio < 0.90, or motion > 2× matched samples. These are starting thresholds: 39/56f yield 2/3 full cycles; 5/22f fall back to current logic.
4. **Recomputable state.** Recompute from the true parent tail without cross-project globals. Add optional versioned fields handled by [continuation_state](../engine/continuation_state.py). Legacy projects trace read-only along scene parents. Rebuild on scene cuts; branches see only history prior to cut points; recompute root stats if the root itself is trimmed. Fall back and log on missing fields, model/resolution changes, or invalid tensors.

### 3.2 Protect motion before damping historical influence

Experimental switch: `Legacy / Observe / Adaptive` (old workflows default to `Legacy`). `Observe` logs decisions without altering computation. Initial `Adaptive` scope: Native Masked AV, hard video prefix, standard `Off` anchor, zero tail noise. Two-sided retakes, Keystone, Deep Sink, soft masks, and non-contiguous windows stay on existing paths.

Precompute one history delta outside `make_anchor_sink_diffusion_wrapper`, applying it only to the temporary video tensor fed into the executor without mutating `x`, saved latents, stitched prefixes, audio, or masks. Reuse flatness `w` and 3×3 residual `f` from [anchor_sink](../pipeline/anchor_sink.py) (`clip` clamps to `[0, 1]`):

```text
M = clip((w − 0.52) / 0.18) × clip((avg5(w) − 0.625) / 0.08)
D = −0.082 × M × f × taper × alarm
D = D × min(1, 0.0005 × RMS(prefix) / max(RMS(D), ε))
video_for_DiT[:P] = prefix + D
```

- `taper` is `0` on the final 2 steps before the seam, `0.33` and `0.67` on the 2 steps preceding them, and `1` earlier (the last 2 steps cover 5 frames at 39/56f). The first new step keeps reference-tilt shielding. One constant `D` is reused across all denoising steps rather than accumulating.
- `alarm` is the persistent-anomaly flag above. Skip copy operations when inactive. When evidence suffices, `Adaptive` disables the legacy 8-block prefix smoothing to avoid double damping; include "disable legacy smoothing only" as a separate control, falling back cleanly to `Legacy` under insufficient evidence.
- Validate low-frequency tone/exposure separately from structural detail. Round 1 keeps existing in-loop `x0`, `OUTER_SAMPLE`, and ref weights to isolate gains. Round 2 tests framing-confidence gating on highlights and shadows together (`shadow_alpha` must be multiplied explicitly; scaling only white-point may still lift shadows). When detail looks low, drop smoothing first—never sharpen to game metrics.
- Target zero extra DiT forwards. Because video and audio share attention, audio may still shift indirectly; verify speech continuity, lip sync, and music joins.

### 3.3 Two factors that easily distort experiments

**4-step vs. 20-step.** Aligned by step index, existing `_spectral_step_window_weight` gives roughly `[0, 0.053, 0.987, 0]` for 4 steps and 13 nonzero positions for 20 steps. Weight sums (`1.04` vs. `6.84`) cannot be treated linearly as effect ratios. Log actual sigma, corrected `x0` RMS, and sampler step size. Test the old 4-step window first, then compare `[0, 0.30, 0.74, 0]` separately (first and last steps kept zero). Do not force fixed arrays onto unaligned schedules.

**Reference weight and SLA.** Local SLA uses `optimized_attention_override`. Existing reference boosting switches directly to ATen attention on 13 target layers once LSE is obtained, potentially bypassing SLA. Changing weight from `1.6` to `1.0` prevents the patch from mounting at all, and workflows alone do not reveal which kernel each layer actually ran. Add per-layer hit, fallback, and timing counters. Fix the same dense path when comparing reference weights (setting the blend delta to zero at `1.0`), then toggle SLA separately. Do not rely on Shot 16 alone to evaluate reference weighting.

### 3.4 Research basis and alternatives

[Stable Video Infinity](https://arxiv.org/abs/2510.09212) addresses self-generated history errors via training; here we borrow the error-replay mindset. [Relax Forcing](https://arxiv.org/abs/2603.21366) separates recent motion from long-term memory, and [TetherCache](https://arxiv.org/abs/2606.13035) filters history recall. Since H3 currently lacks an equivalent cross-clip KV cache, these ideas guide root-stat selection and recent-motion protection instead.

If replay shows dominant color-temperature or lighting-ratio drift, separately test a low-frequency attention correction inspired by [FreqForcing](https://arxiv.org/abs/2607.27110): on `_balanced_attention_group`'s existing `Δp × (oK − oC)`, reshape new video queries by time and 2D spatial grid and apply per-frame spatial low-pass solely to the delta while keeping the base output. Process full frames, skipping the first new step, text, and audio queries. Because this alters per-query blending semantics, check motion, VRAM, and sparse-backend compatibility separately before adopting.

## 4. Criteria for Replacing Defaults

**Short same-source branches first.** Test `1→2` (motion start), `6→7` (high-frequency tail), `7→8→9` (wide→close→wide), `15→16→17` (turn away and back), and `18→19` plus two more clips (4-step late chain). Fix model, ref image, prompts, audio mode, overlap, seed sequence, and attention backend; run ≥ 3 seed sets per arm. Run `Observe` first to verify trigger locations—zero triggers signals threshold/coverage issues, not proof of stability.

| Arm | Single Variable Changed | Question Answered |
|---|---|---|
| A0 | Current default | Unmodified baseline |
| A1 | Disable prefix hidden smoothing on eligible windows | Do detail gains come solely from dropping smoothing? |
| A2 | A1 + on-demand `flat_only` copy | Does it reduce later blotching while preserving real motion? |
| A3 | Replace A2 operator with `bounded` | Do white walls or fixed cameras need a different allocation? |
| A4 | Best arm + tone/color gating; separate round tests 4-step window | Separates lighting and schedule contributions |

**Then run full closed loops.** Short branches share the same parent; long chains share only the opening clip, thereafter consuming their own history. At 39f overlap run 12/24 clips (~61.1/120.6s); at 56f run 14/28 clips (~61.8/121.3s). Include unseen subjects, static white walls, strong backlight, fast turns, and no-ref prompts. Report 20-step and 4-step separately. Proposed initial acceptance bars (not yet met):

- **Primary metric**: After continuous decoding, match face regions by inter-ocular distance, orientation, and lighting (avoiding eyes, mouth, hair strands, shadow edges, and accessories). Measure `2–8`, `8–32`, and `32–128 px` luma and chroma via [texture_band_rms](../engine/texture_diagnostics.py). Against an early same-framing median baseline, target ≥ 20% reduction vs. A0 in late-half `8–32 px` positive excess `p90`. Mark inconclusive when excess is absent or coverage is insufficient, and report match coverage separately.
- **No smoothing-out or stiffness**: Retain ≥ 95% median `2–8 px` energy on matched eyelashes, hair, and embroidery, and ≥ 90% median subject optical-flow magnitude. Do not increase motion-compensated flicker in low-texture zones. Blind-review face shape, fixed beauty marks, embroidery, lip sync, motion, and cuts with ≥ 2 reviewers, listing disagreements separately.
- **Seams**: Floor the local normalized frame-diff denominator at `0.005`; `p95` ≤ `1.05×` A0. Manually inspect every seam > `2.5` alongside optical-flow residuals. If `1→2` still jumps, test prompting the first 4 frames to hold prior motion before speaking (keeping original branches; never overwrite assets).
- **Resources & regressions**: `0` added NFE, warmed median per-clip runtime increase ≤ 5%, peak VRAM increase ≤ 256 MiB. Confirm bit-identical `Legacy` vs. `Observe`, unmutated parent tensors, zero edit on the last 2 steps, preserved dual-end bridge and audio masks, plus tests for scene cuts, trims, legacy archives, mixed overlaps, and missing-LSE fallback. Any hard failure keeps the old default.

## 5. Offline Reproduction

Run from the plugin root with ComfyUI Python (PyTorch, Pillow, NumPy, safetensors). The snippet selects the two verified routes by trailing Shot index; the script re-verifies parent-child links, reads only complete phase-aligned hard-prefix windows, outputs JSON, and loads no generative model. Pass explicit directories for other projects.

```powershell
$python = '../../../venv312/Scripts/python.exe'
$clips = Get-ChildItem -Directory -LiteralPath '../../output/minimax_h3_bins/黄蓉'
$byShot = @{}
foreach ($clip in $clips) {
    if ($clip.Name -match '_Shot(\d+)$') { $byShot[[int]$Matches[1]] = $clip.FullName }
}
$routeA = 1..11 | ForEach-Object { $byShot[$_] }
$routeB = 14..19 | ForEach-Object { $byShot[$_] }
& $python -B tools/probe_local_drift.py @routeA
& $python -B tools/probe_local_drift.py @routeB
```

`body` and `tail` match Section 1. `tail` assumes the next clip keeps the same overlap; live sampling must recompute from the actual plan. `gain_recovery_pct` and `noise_recovery_pct` match Section 2. The `outside_pct` suffix denotes change RMS outside the perturbed mask relative to original clip RMS. Ignore `png_seam_mae` if an archived PNG is a placeholder image.
