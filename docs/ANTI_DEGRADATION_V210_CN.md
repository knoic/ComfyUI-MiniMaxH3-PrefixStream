# 防劣化架构与实测总览（v2.10.0）

[English](ANTI_DEGRADATION_V210_EN.md) · [返回 README](../README.md) · [v2.9.0 基准报告](ANTI_DEGRADATION_V29_CN.md) · [3 分钟 36 段报告](TALK3MIN_V28_CN.md)

---

## 一、v2.10.0 核心突破（口播 + 一镜到底双里程碑）

基于对 `v2.9.0` 的 **48 层 DiT 全量 X-Ray 探针**、**3 分钟/50 秒潜空间与声学法医分析**以及 **60 秒 12 镜 Steadicam 一镜到底法医剖析**，定位并根治了 6 项深层瓶颈：

| 瓶颈根因（v2.9.0 实测） | v2.10.0 根治方案 | 模块 |
| :--- | :--- | :--- |
| **`TokenRefiner` 导致 `block_index` 偏移 +2**（漏掉 blocks 46–47） | 统一改用 ComfyUI 精确 `transformer_options["block_index"]`，零偏移覆盖 blocks `10,12,14,16` + `18,21,24,27,30` + `31–47` | [`pipeline/midblock_attn_sink.py`](../pipeline/midblock_attn_sink.py) · [`pipeline/anchor_sink.py`](../pipeline/anchor_sink.py) |
| **`Ref2V` 被强制 `dc_retain=0`、退化尾段反超全量 `Ref2V` 1.8×** | **Split-Anchor Joint-AV 注意力**：同景 `Ref2V` 保持 `dc_retain=1.0`（全量肤色/光影），外部 `char_sheet` 保持 `dc_retain=0.0`（纯 AC 身份），分头角色门控仅对 memory/anchor 头衰减退化尾段，非接缝正文执行流形内 `V_tail → V_ref2v` 置信度清洗 | [`pipeline/midblock_attn_sink.py`](../pipeline/midblock_attn_sink.py) |
| **`InLoop-CL21D` 漏掉第 6 步（`sigma=0.207`），3 分钟 `21lamMn` 坍缩至 `0.39–0.58`** | **v7 全轨迹流形闭环**：`steps 1–5` 在 `v6 CORAL-v4` 后仅启用纯下限特征值托底（`eigen_upper_cap=False`，`0.30 < lam < 0.92`，避免二次上界收缩）、跨子空间 `3D-RGB × 21D` 回归斜率对齐、五相位 `p0..p4` 方差平衡与护栏化 `Cb/Cr` 色度恢复（精确伪逆 `pinv(F)`，亮度 `dY` 泄漏 `< 5e-10`）；末步仅执行零软化边保真算子（`rgb3d` 沸腾抑制 + 跨协方差 + 相位 + 色度） | [`pipeline/v7_manifold_closure.py`](../pipeline/v7_manifold_closure.py) · [`pipeline/closed_loop_21d_anchor.py`](../pipeline/closed_loop_21d_anchor.py) |
| **静音停顿窄带/漂移啸叫（`2.1–5.1 kHz` `qTonHi` 随链长指数攀升）** | **双通道 + 保中位数静音啸叫陷波**：`45ms` 快速静音包络检测 `>800 Hz` 持续窄带共振峰（帧归一化 + 能量加权双 PSD，`900–8500 Hz` 压制 `-33.6 ~ -34.5 dB`），并对极强漂移载波（`>60×` 帧中位数）仅钳位至 `4×`（不拉低中位数底噪，`P(白噪声)<1e-18`）；语音内区与纯白噪声静音段误差精确为 `0.0` | [`pipeline/audio_stabilizer.py`](../pipeline/audio_stabilizer.py) |
| **One-Take 连续行走段防劣化真空**（`S03–S12` 锐度坍缩至 `LapPx=70`、沸腾 `+34%`、无 `Ref2A`） | **场景无关 One-Take 守护（`OneTake-Invariant`）**：仅作用于零均值 `3×3` 高频 21D（`0.000` 全局色偏/拉回），使用无钳位中位特征值归一化实现 `0.4×–4.0×` 纹理复杂度尺度不变性；配合二阶差分沸腾抑制（固定位置的信号随时间线性变化时为零）、中后层外观块 `DEFAULT_OT_ID_BLOCKS=(22,26,30,31..47)` 的 `char_sheet` 纯 AC 身份增强（`char_ac=1.35`）、语音门控 1.5s 原生 `Ref2A`（`has_active_speech`）及二级滑行环境锚点（`DEFAULT_GLIDE_MAX_DRIFT=0.60`） | [`pipeline/one_take_guard.py`](../pipeline/one_take_guard.py) · [`pipeline/root_ref2a.py`](../pipeline/root_ref2a.py) · [`pipeline/rolling_scene_anchor.py`](../pipeline/rolling_scene_anchor.py) |
| **旧岭逆 `P_ridge` 存在 `2.67%` 回写偏差** | 在 `v7_manifold_closure.py`、`closed_loop_21d_anchor.py`、`one_take_guard.py` 与 `root_photo_anchor.py` 全部改用精确秩 3 伪逆 `torch.linalg.pinv(f_mat)`（`cond=5.24`），`‖PF−I‖` 从 `2.67e-2` 降至 `4.74e-7` | [`pipeline/v7_manifold_closure.py`](../pipeline/v7_manifold_closure.py) · [`pipeline/one_take_guard.py`](../pipeline/one_take_guard.py) · [`pipeline/root_photo_anchor.py`](../pipeline/root_photo_anchor.py) |

---

## 二、量化基准实测（同种子 / 同提示词 / 零 Lab 节点）

### 1. 50 秒 10 镜口播全链（`608×832`，`140.9s/镜`，`prefix_max_err = 0.0`）

| 版本 | `corrD` ↓ | `mean_L2` ↓ | `seam_lat` →1 | 亮度 `Y` | `fSimC` ↑ | `HNR` ↑ | `nf10` ↓ | `qTonHi` ↓ | `pk2` / `c99_2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.8.0` | 0.1041 | 0.0407 | 1.0949 | 140.35 | 0.9721 | — | 0.00200 | — | — |
| `v2.9.0` | 0.0731 | 0.0473 | 1.0143 | 139.91 | 0.9691 | 7.04 dB | 0.00096 | 179.3 | `0.905 / 0` |
| **`v2.10.0`（`Prod_v210r2_TH50`）** | **0.0701** | **0.0465** | **1.0107** | **139.94** | **0.9696** | **7.28 dB** | **0.00074 (`-22.9%`)** | **8.9 (`-95.0%`)** | **`0.844 / 0`** |

### 2. 61.1 秒 12 镜 Steadicam 一镜到底（`896×576`，完整 `1467` 帧，`121.8s/镜`，`prefix_max_err = 1.19e-7`）

| 版本 | `S2–S12` 均值 `LapPx` ↑ | `S04` / `S05` / `S06` `LapPx` | `S08` `LapPx` ↑ | `S10` `LapPx` ↑ | `S12` `LapPx` ↑ | 完整导出 `qTonHi` ↓ | 说话镜均值 `qTonHi` ↓ | `S12` `qTonHi` ↓ | `c99_2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.9.0`（`Prod_v62_OneTake_60s`） | 157.9 | `157 / 104 / 99` | 142.4 | 70.5 | 141.0 | 449.6 | 2219.9 | 6166.4 | 0 |
| **`v2.10.0`（`Prod_v210r2_OneTake_60s`）** | **179.6 (`+13.7%`)** | **`229.6 / 130.2 / 117.6`** | **210.8 (`+48.0%`)** | **108.4 (`+53.8%`)** | **143.5** | **21.8 (`-95.2%`)** | **192.3 (`-91.3%`)** | **49.4 (`-99.2%`)** | **0** |

> 注：完整导出 `LapPx=182.1`，`[One-Take Gliding]` 已在 `S11–S12` 正常触发；`S09` 接缝因果 A/B 确认 `seam_boost=1.00`（`seamL2=0.8919`）略优于 `2.20`（`0.8983`），故默认 `DEFAULT_OT_SEAM_TAIL_BOOST=1.00`、`DEFAULT_OT_CHAR_AC_BAL=1.35`、`DEFAULT_OT_REF2A_BAL=1.12`。本轮存在 `3` 处同场景景别/机位切换（`S08 off=29`、`S09 off=0`、`S12 off=0`，其中 `S12` 切镜跳变较 `v2.9.0` 由 `L1=62.0 / corr=0.060` 降至 `L1=52.3 / corr=0.275`）。

### 3. 3 分钟尾段压力测试（`S33` / `S34–S36`）与 Pullback 安全性

- **`S33` 因果消融**（对比 `v2.9.0`）：`lap_f` `212.6→231.2`、`f/bg` `1.352→1.444`、`corrD` `0.1786→0.1387`、`dAI` `1.279→1.008`、`21lamMn` `0.528→0.608`、`rgbBoil` `1.22→1.15`、`HNR` `6.87→7.41 dB`、`aud_snr` `8.75→10.67 dB`（耗时 `140.4s→128.4s`）。
- **`S34–S36` 全段均值（`Prod_v210r2_3minTail` 对比 `v2.9.0`，`137.8s/镜`，`pref_err=0.0`）**：`corrD` `0.0461→0.0430`、`21lamMn` `0.608→0.637`、`HNR` `7.23→7.26 dB`、`nf10` `0.00169→0.00099`（`-41.4%`）、`qTonHi` `1534.7→97.2`（`-93.7%`），其中 **`S36 qTonHi` `4091.2→176.4`（`-95.7%`）**。
- **Pullback 安全性**（`Prod_v210_Pullback`，`S5–S6`，`896×576`）：`S5` `prefix_err=0.0`、`mean_L2=0.0093`、`stdR=0.995`、`lap_center=181.5`（对比 `v2.9.0` `141.9`）；`S6` `stdR=0.993`、`lap_center=168.8`。

---

## 三、理论与代数验证摘要（纯 CPU 闭环）

- **子空间严格正交**：`‖P21²−P21‖=3.84e-7`、`‖P21@F‖=7.97e-8`、`21D max|ΔRGB|=8.04e-8`、`pinv(F) dY_leak=4.66e-10`。
- **沸腾滤波传递函数**：`H(0)=1.000`（静态锐边零模糊）、[纹理匀速平移仍可能触发抑制](MOTION_EVIDENCE_CN.md)、Nyquist `H(π)=0.300=1−d`。
- **100 镜自回归动力系统**：膨胀模（`α=1.045/镜`）未锚定 `81.59 → v2.10: 1.032`；坍缩模（`α=0.978/镜`）`v2.9: 0.108 → v2.10: 0.913`。
- **融合 LSE 多子集 Softmax**：视频/音频/Tail-VC 与暴力 log-bias Softmax 误差 `≤ 3.58e-7`；CharSheet 纯 AC 直流泄漏 `7.45e-9`。
- **静音窄带/漂移啸叫陷波**：`900–8500 Hz` 稳态抑制 `-33.61 ~ -34.46 dB`，语音内区与纯白噪声静音段误差均为 `0.00e+00`。
