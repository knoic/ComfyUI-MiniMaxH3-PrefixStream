# Anti-Degradation Architecture & Benchmarks (v2.10.0)

[中文](ANTI_DEGRADATION_V210_CN.md) · [Back to README](../README_EN.md) · [v2.9.0 Benchmarks](ANTI_DEGRADATION_V29_EN.md) · [3-Min Report](TALK3MIN_V28_EN.md)

---

## 1. Key v2.10.0 Milestones (Talking Head + One-Take)

Informed by a **48-block DiT X-Ray probe**, **3-min/50s latent & acoustic forensics**, and a **60s 12-shot Steadicam One-Take forensic audit**, v2.10.0 eliminates six root causes found in `v2.9.0`:

| Root Cause (`v2.9.0`) | `v2.10.0` Fix | Module |
| :--- | :--- | :--- |
| **`TokenRefiner` shifted `block_index` by +2** (skipped blocks 46–47) | Exact `transformer_options["block_index"]` routing across blocks `10,12,14,16` + `18,21,24,27,30` + `31–47` | [`pipeline/midblock_attn_sink.py`](../pipeline/midblock_attn_sink.py) · [`pipeline/anchor_sink.py`](../pipeline/anchor_sink.py) |
| **`Ref2V` forced to `dc_retain=0`; tail outweighed `Ref2V` 1.8×** | **Split-Anchor Joint-AV Attention**: same-scene `Ref2V` keeps `dc_retain=1.0`, external `char_sheet` keeps `dc_retain=0.0` (pure AC identity), head-role-gated tail attenuation, and body-only on-manifold `V_tail → V_ref2v` cleansing | [`pipeline/midblock_attn_sink.py`](../pipeline/midblock_attn_sink.py) |
| **Step 6 (`sigma=0.207`) skipped; `21lamMn` collapsed to `0.39–0.58`** | **v7 Full-Trajectory Manifold Closure**: floor-only bidirectional eigen-floor (`eigen_upper_cap=False`, `0.30 < lam < 0.92`, eliminating double upper contraction after `v6 CORAL-v4`), cross-subspace `3D-RGB × 21D` slope alignment, `p0..p4` phase balance, and guarded `Cb/Cr` chroma restoration via exact `pinv(F)` (`dY` leak `< 5e-10`) during steps 1–5; edge-preserving-only final step | [`pipeline/v7_manifold_closure.py`](../pipeline/v7_manifold_closure.py) · [`pipeline/closed_loop_21d_anchor.py`](../pipeline/closed_loop_21d_anchor.py) |
| **Narrowband & drifting quiet-pause whine (`2.1–5.1 kHz` `qTonHi` buildup)** | **Dual-PSD + median-preserving quiet tonal notch**: `45ms` pause envelope detects persistent `>800 Hz` narrowband carriers (frame-normalized + energy-weighted PSDs, `-33.6 to -34.5 dB` stationary notch) and clamps extreme drifting carriers (`>60×` frame median clamped to `4×`, `P(white noise) < 1e-18`), leaving active speech and flat white noise `0.0` exact | [`pipeline/audio_stabilizer.py`](../pipeline/audio_stabilizer.py) |
| **One-Take moving-shot guard gap** (`S03–S12` collapsed to `LapPx=70`, boil `+34%`, no `Ref2A`) | **Scene-Invariant One-Take Guard**: zero-mean `3×3` HF-21D eigen conditioning with unclamped median-eigenvalue scale invariance (`0.4×–4.0×`), fixed-grid 2nd-diff boil suppression, mid/late appearance-only `DEFAULT_OT_ID_BLOCKS=(22,26,30,31..47)` AC-only `char_sheet` boost (`1.35`), speech-gated 1.5s `Ref2A`, and Tier-2 gliding anchor (`DEFAULT_GLIDE_MAX_DRIFT=0.60`) | [`pipeline/one_take_guard.py`](../pipeline/one_take_guard.py) · [`pipeline/root_ref2a.py`](../pipeline/root_ref2a.py) · [`pipeline/rolling_scene_anchor.py`](../pipeline/rolling_scene_anchor.py) |
| **Ridge writeback bias (`2.67%`) in chroma/exposure** | Replaced with exact rank-3 Moore-Penrose pseudoinverse `torch.linalg.pinv(f_mat)` (`cond=5.24`) across `v7_manifold_closure.py`, `closed_loop_21d_anchor.py`, `one_take_guard.py`, and `root_photo_anchor.py`, cutting `‖PF−I‖` from `2.67e-2` to `4.74e-7` | [`pipeline/v7_manifold_closure.py`](../pipeline/v7_manifold_closure.py) · [`pipeline/one_take_guard.py`](../pipeline/one_take_guard.py) · [`pipeline/root_photo_anchor.py`](../pipeline/root_photo_anchor.py) |

---

## 2. Measured Production Benchmarks (Same Seed / Prompts, Zero Lab Nodes)

### 50s 10-Shot Talking Head (`608×832`, `140.9s/shot`, `prefix_max_err = 0.0`)

| Version | `corrD` ↓ | `mean_L2` ↓ | `seam_lat` →1 | Luma `Y` | `fSimC` ↑ | `HNR` ↑ | `nf10` ↓ | `qTonHi` ↓ | `pk2` / `c99_2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.8.0` | 0.1041 | 0.0407 | 1.0949 | 140.35 | 0.9721 | — | 0.00200 | — | — |
| `v2.9.0` | 0.0731 | 0.0473 | 1.0143 | 139.91 | 0.9691 | 7.04 dB | 0.00096 | 179.3 | `0.905 / 0` |
| **`v2.10.0` (`Prod_v210r2_TH50`)** | **0.0701** | **0.0465** | **1.0107** | **139.94** | **0.9696** | **7.28 dB** | **0.00074 (`-22.9%`)** | **8.9 (`-95.0%`)** | **`0.844 / 0`** |

### 61.1s 12-Shot Steadicam One-Take (`896×576`, full `1467` frames, `121.8s/shot`, `prefix_max_err = 1.19e-7`)

| Version | `S2–S12` Mean `LapPx` ↑ | `S04` / `S05` / `S06` `LapPx` | `S08` `LapPx` ↑ | `S10` `LapPx` ↑ | `S12` `LapPx` ↑ | Full Export `qTonHi` ↓ | Speaking Mean `qTonHi` ↓ | `S12` `qTonHi` ↓ | `c99_2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.9.0` (`Prod_v62_OneTake_60s`) | 157.9 | `157 / 104 / 99` | 142.4 | 70.5 | 141.0 | 449.6 | 2219.9 | 6166.4 | 0 |
| **`v2.10.0` (`Prod_v210r2_OneTake_60s`)** | **179.6 (`+13.7%`)** | **`229.6 / 130.2 / 117.6`** | **210.8 (`+48.0%`)** | **108.4 (`+53.8%`)** | **143.5** | **21.8 (`-95.2%`)** | **192.3 (`-91.3%`)** | **49.4 (`-99.2%`)** | **0** |

> Notes: full-export `LapPx=182.1`; Tier-2 `[One-Take Gliding]` activated cleanly on `S11–S12`. In the `S09` seam A/B, `seam_boost=1.00` (`seamL2=0.8919`) outperformed `2.20` (`0.8983`), so defaults remain `DEFAULT_OT_SEAM_TAIL_BOOST=1.00`, `DEFAULT_OT_CHAR_AC_BAL=1.35`, and `DEFAULT_OT_REF2A_BAL=1.12`. The 61.1s run showed `3` same-scene framing transitions (`S08 off=29`, `S09 off=0`, `S12 off=0`; `S12` cut severity dropped from `L1=62.0 / corr=0.060` in `v2.9.0` to `L1=52.3 / corr=0.275`).

### 3-Min Tail (`S33` / `S34–S36`) & Pullback Safety

- **`S33` ablation vs `v2.9.0`**: `lap_f 212.6→231.2`, `f/bg 1.352→1.444`, `corrD 0.1786→0.1387`, `dAI 1.279→1.008`, `21lamMn 0.528→0.608`, `rgbBoil 1.22→1.15`, `HNR 6.87→7.41 dB`, `aud_snr 8.75→10.67 dB` (`140.4s→128.4s`).
- **`S34–S36` (`Prod_v210r2_3minTail` vs `v2.9.0`, `137.8s/shot`, `pref_err=0.0`)**: `corrD 0.0461→0.0430`, `21lamMn 0.608→0.637`, `HNR 7.23→7.26 dB`, `nf10 0.00169→0.00099` (`-41.4%`), `qTonHi 1534.7→97.2` (`-93.7%`), and **`S36 qTonHi 4091.2→176.4` (`-95.7%`)**.
- **Pullback safety (`Prod_v210_Pullback`, `S5–S6`, `896×576`)**: `S5 prefix_err=0.0`, `mean_L2=0.0093`, `stdR=0.995`, `lap_center=181.5` (vs `v2.9.0` `141.9`); `S6 stdR=0.993`, `lap_center=168.8`.

---

## 3. CPU-Only Theoretical Verification

- **Exact subspace orthogonality**: `‖P21²−P21‖=3.84e-7`, `‖P21@F‖=7.97e-8`, `21D max|ΔRGB|=8.04e-8`, `pinv(F) dY_leak=4.66e-10`.
- **Temporal boil transfer function**: `H(0)=1.000` (static edges untouched), [a translating texture can trigger damping even at constant velocity](../tests/test_motion_evidence.py), Nyquist `H(π)=0.300=1−d`.
- **100-shot AR dynamics**: inflating mode (`α=1.045/shot`) `81.59 → 1.032`; collapsing mode (`α=0.978/shot`) `v2.9: 0.108 → v2.10: 0.913`.
- **Fused-LSE multi-subset softmax**: video/audio/Tail-VC vs brute-force log-bias softmax error `≤ 3.58e-7`; CharSheet AC-only DC leak `7.45e-9`.
- **Quiet-pause tonal notch**: `-33.61 to -34.46 dB` stationary suppression across `900–8500 Hz`; active speech interior and flat white-noise pause errors both `0.00e+00`.
