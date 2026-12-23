# Huang Rong Dual-Path Study · Can Motion and Appearance Be Inherited Separately?

[简体中文](DUAL_PATH_CN.md)

Research prototype, 2026-12-18. Active only inside the [H3 single-step probe tool](../tools/probe_h3_propagation.py); not mounted in production nodes. See [grouped data](dual_path_results.csv) and [previous model & measurement setup](H3_PROPAGATION_STUDY_EN.md).

## What Actually Changed

Joint H3 attention is retained. For each newly generated video query on each attention head, three group readouts are computed separately: old history `H` covers inherited video excluding the last 2 steps, motion `M` reads the last 2 steps, and appearance `A` reads the original image reference. Each group normalizes its own `K`-matched read over `V`. Let `p` denote each group's probability mass inside the global softmax, and `O` denote the original layer output:

```text
u = min(new_step_index / 3, 1)              # 0-based; index 0 skipped completely
da = min(r × u × pH, 0.5 × pA)
dm = min(r × (1 − u) × pH, 0.5 × pM)
O' = O + da × (A − H) + dm × (M − H)
```

This reallocates a portion of old-history probability while preserving all other group shares. Prefix, audio, and reference queries are untouched directly (though the first new step can still shift indirectly through later layers). Because both paths still share one model, grouping yields only an approximate motion/appearance split. Explicit attention scores are computed in 64-query chunks for diagnosis and are not optimized for full-resolution inference.

- `dual10/35/70` add the reallocation above on layers `0–9` while keeping legacy reference boosting on mid/late layers (`r` = 10%, 35%, 70%).
- `late10/35/70` apply the reallocation only on layers `40–49`, neutralizing legacy reference boosting on those layers to avoid stacking. `late0` only removes legacy boosting on those layers without adding reallocation. All groups retain the original hidden guard. Layer indices are 0-based.
- Each shot and sigma share identical raw inputs and noise across three conditions: clean, history HF-amplified, and last-2-step horizontal shift. The horizontal shift slides right by 1 latent cell and blends linearly at `0.25` and `0.50` — a proxy for motion sensitivity that cannot stand in for real expressions, turns, or camera moves.
- `sensitivity` is the RMS diff of new `x0` before vs. after HF amplification; `change_pct` is its percentage delta vs. default (lower is better). `seam_pct` checks only the first new step; `audio_pct` compares new audio velocity response. `projection` projects the shift response onto the default response direction (`1` = same amplitude along default; cosine reported separately). `clean_shift` measures unperturbed shift vs. default prediction, and `target_error` measures RMS diff vs. archived target after texture perturbation.

## Main Results

| Continuation | σ | Path | Texture Sensitivity Δ | First-Step Sensitivity Δ | Motion Projection |
|---|---:|---|---:|---:|---:|
| Shot7 | 0.75 | `dual10` | 6.43% | 6.00% | 0.856 |
| Shot7 | 0.75 | `late0` | 0.51% | 4.98% | 0.980 |
| Shot7 | 0.75 | `late35` | 0.67% | 2.09% | 0.986 |
| Shot7 | 0.92 | `dual10` | 4.79% | -2.29% | 0.767 |
| Shot7 | 0.92 | `late0` | -1.26% | -1.31% | 0.957 |
| Shot7 | 0.92 | `late35` | -0.71% | -0.73% | 0.970 |
| Shot9 | 0.75 | `dual10` | -0.76% | 8.18% | 0.844 |
| Shot9 | 0.75 | `late0` | -0.96% | -1.01% | 0.956 |
| Shot9 | 0.75 | `late35` | -0.73% | -1.05% | 0.973 |
| Shot9 | 0.92 | `dual10` | -1.21% | 13.53% | 0.939 |
| Shot9 | 0.92 | `late0` | -0.92% | 1.56% | 0.941 |
| Shot9 | 0.92 | `late35` | -2.43% | -1.01% | 0.947 |

**Retain current defaults.** At `σ=0.75` on both shots, early 35% reallocation dropped motion projection to `0.787` and `0.656` while raising first-step sensitivity by ~`11%` and `33%`. Late 35% reallocation kept motion projection above `0.94` across all four cases, with texture sensitivity ranging from `-2.43%` to `+0.67%`. Compared against `late0`, only Shot 9 at `σ=0.92` showed lower texture sensitivity — insufficient evidence for a consistent net gain.

Global reallocation does not identify *where* error occurs. Any follow-up should first label trackable skin/fabric regions under matching framing, compare identical seeds and conditions to test whether local anomalies can be isolated, and only then consider localized reference weighting. No production node parameters are added.

## Reproduction

PRISM INT8 ConvRot dequantized to BF16. Center `16×16` latent, `12` prefix steps and `10` new video steps, keeping image reference and audio, empty text, dense attention. One seed per shot. No multi-step sampling, VAE decoding, 4-step LoRA, or 60s+ continuation were run; these figures do not represent final video quality gains.

```powershell
$py = '../../../venv312/Scripts/python.exe'
$model = 'E:/模型/models/unet/Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors'
foreach ($id in 7,9) {
    $clip = (Get-ChildItem -LiteralPath '../../output/minimax_h3_bins/黄蓉' -Directory -Filter "*_Shot$id").FullName
    $seed = if ($id -eq 7) { 42 } else { 115 }
    foreach ($batch in 'dual10 dual35 dual70','late0 late10 late35 late70','dual10 late0 late10 late35') {
        $sigma = if ($batch -eq 'dual10 late0 late10 late35') { 0.92 } else { 0.75 }
        $variants = $batch.Split(' ') | ForEach-Object { "${_}_clean"; "${_}_dirty"; "${_}_motion" }
        & $py -B tools/probe_h3_propagation.py $model $clip --seed $seed --sigma $sigma --variants motion @variants
    }
}
```
