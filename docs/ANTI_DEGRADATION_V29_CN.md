# 防劣化架构与实测总览（v2.9.0）

[English](ANTI_DEGRADATION_V29_EN.md) · [返回 README](../README.md) · [3 分钟 36 段报告](TALK3MIN_V28_CN.md) · [Ref2V-Latent 与闭环 21D 报告](REF2V_LATENT_REFRESH_CN.md)

---

## 一、四层防劣化管线（v2.9.0）

| 层级 | 模块 | 作用机制 | 开销 |
| :--- | :--- | :--- | :---: |
| **1. 解码与音频基座** | `Clip Bin Lineage Decode` / `Context AV VAE Decode` · [`pipeline/audio_stabilizer.py`](../pipeline/audio_stabilizer.py) | AV Latent 空间拼接后执行单次连续视频 VAE 解码 + BigVGAN 分块 Halo 音频解码（`256 core + 32 halo` + `2ms` 升余弦 Halo 微交叉淡化 + 平滑 Studio 宽带下扩停顿降噪与软膝限幅）；全局整数 Audio Tick 网格与亚 tick RoPE 相位补偿（`-1/3 / 0 / +1/3`） | 抑制冷启动接缝、chunk 边沿跳变与累积音画漂移 |
| **2. 采样内稳定与注意力锚定** | [`pipeline/refresh_v2.py`](../pipeline/refresh_v2.py) · [`pipeline/uni21d_spectral_anchor.py`](../pipeline/uni21d_spectral_anchor.py) · [`pipeline/midblock_attn_sink.py`](../pipeline/midblock_attn_sink.py) · [`pipeline/anchor_sink.py`](../pipeline/anchor_sink.py) | 保留末两步视频历史与父段音频，覆写前 `10` 步为首段画面（`select_quiet_window` 降音唇冲突）；采样内联合执行 `Uni21D`、`InLoop CORAL-v4`（Sigma 退火 `0.68 → 0.32`）、`SW-OT`、单边超额虚化保护与 `ST-HF-CORAL-21D` / 零均值 `RGB3D` 高频沸腾抑制；`blocks 18–30` `MidBlock-AttnSink`（口播专用）与 `blocks 31–47` FastStream `Anchor Sink`（`head_forcing`）稳固外观与光影 | `0` 额外 Token / NFE（融合 LSE 约 `2ms`/步） |
| **3. 采样后正交闭环与门控** | [`pipeline/closed_loop_21d_anchor.py`](../pipeline/closed_loop_21d_anchor.py) · [`pipeline/root_photo_anchor.py`](../pipeline/root_photo_anchor.py) · [`pipeline/rolling_scene_anchor.py`](../pipeline/rolling_scene_anchor.py) · [`pipeline/one_take.py`](../pipeline/one_take.py) | `OUTER_SAMPLE` 正交分解（`P21 = I - U_rgb @ U_rgb.T`，3D-RGB 泄漏 `< 1e-5`）：21D 均值收缩 + 协方差上限 + 时空高频沸腾抑制；3D 线性 RGB 曝光锁（`1.0, ramp=4`，含 21D 换景衰减与色差保护）；`One-Take` 支持动态场景滚转、第 2 镜 `root_interior_framing_score` 与 `drift > 0.35 & framing < 0.85` 场景漂移门控，前缀比特级不变 | `+0.0s`（0 额外显存/Token/NFE） |
| **4. 非时间轴音画参考** | [`pipeline/ref2v_latent_inject.py`](../pipeline/ref2v_latent_inject.py) · [`pipeline/root_ref2a.py`](../pipeline/root_ref2a.py) | `Ref2V-Latent` / `Ref2V-MultiKey` 复用首段 phase-0 视频潜变量追加至 `minimax_refs`；口播模式下 `Ref2A` 追加首镜 2.0s 活跃语音原生 `kind="audio"` 参考（不改提示词、不做 32D off-manifold 改写） | 视频 +7/+8/+12 步，音频 +160 tokens（约 `0.54%`，外部参考或 `One-Take` 换景时跳过） |

### 预设技术策略矩阵

| 预设 | 启用策略 |
| :--- | :--- |
| **One-Take（默认）** | `framing >= 0.90`（第 2 镜联合核验 `root_interior_framing_score`）启用门控 `RefreshV2` + `Ref2V-Latent` + `Uni21D`；`< 0.90` 跳过 `Ref2V`/`Uni21D`；`framing < 0.65` 或 `drift > 0.35 & framing < 0.85` 同步跳过 `ClosedLoop21D`/`RootPhoto`；不启用 `MidBlock-AttnSink`；离开旧景连续 2 段停稳且清晰度达标后滚转新 `scene_root` |
| **Talking Head（口播）** | 静默窗 `RefreshV2` + `Ref2V-MultiKey` + 原生 `Ref2A` + `MidBlock-AttnSink` + `Uni21D` + `InLoop/Outer ClosedLoop21D (ST-HF)` + `3D-RGB (1.0, ramp=4)` |
| **No-Ref 60s+（Deep Sink）** | 恒定 `51f` 相对 RoPE + `Ref2V-Latent` + `ClosedLoop21D` + `3D-RGB (1.0, ramp=4)`（`tail_noise_aug=0` 时启用 `Uni21D`） |
| **Off（Light Guard）** | 仅 `ClosedLoop21D` + `3D-RGB (1.0, ramp=4)`（无 `RefreshV2` / `Ref2V` / `Ref2A` / `Uni21D` / `MidBlock`） |

> 旧版 `Origin 1f (Global RoPE)` 已从面板隐藏（后端枚举保留以兼容旧工作流）。

### 连续解码原理与自动跳过条件

- **因果 3D 视频 VAE 冷启动效应**：每段单独从零状态解码时，段首帧重建偏软、亮色易偏移，拼接形成周期性接缝；`Clip Bin Lineage Decode` 在 Latent 空间拼接后执行单次连续视频解码 + BigVGAN Halo 音频解码，`Context AV VAE Decode` 在实时预览时自动拼上完整上一段 Latent 再裁切新增部分。
- **其余护栏**：`spectral_clamp_strength`（默认 `0.0`，按需开启）、`ref_lighting_balance`（默认 `x1.6`，blocks 31–47）、`dit_feature_guard`（默认 `0.55`，blocks 26–47）以及桥接/闭环末端校准。
- **自动跳过条件**：接入外部 `ref_video` 时跳过 `Ref2V`、`ClosedLoop21D`、`RootPhoto` 与静态 FL2VA `cond` 注入；开启 `spectral_clamp_strength > 0` 或无场景首段时跳过 `ClosedLoop21D` 与 `RootPhoto`；旧版 `Fixed Shot Keystone` 沿用 `Ref2V-Latent` + `RootPhoto(0.75, ramp=10)`。

---

## 二、50 秒 10 段口播实测（v2.7.0 → v2.9.0）

同一首段、同一提示词与同一组种子（608 × 832，24 fps，DMAD 0.8，Euler / simple 6+1 步，`158f/39f`；取第 2–10 段均值，双颊/眼周取未遮挡的 8 段：Shots 2–7、9–10，9 处接缝括号内为峰值）。

![50 秒 10 段面部时间轴五方对比（v2.7.0 – v2.8.0）](../assets/ref2v/talk50-5way-faces.jpg)

### 1. v2.7.0 – v2.8.0 演进对照

| 版本 | 引入机制 | 21D 超限 ↓ | 双颊 8–32 px ↓ | 眼周高频 ↑ | 亮度 `Y` | `mean_L2` ↓ | `ch16` | 接缝光流 (峰) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shot 1 基线 | 共用首段 | 20.88% | 10.37 | 4.75 | 140.72 | — | — | — |
| `v2.7.0` | `RefreshV2` + `PhaseDrift C` | 22.03% | 13.60 | 4.38 | 132.90 | 0.3922 | +0.2017 | 1.388 (1.962) |
| `v2.7.1` | `+ Ref2V-Latent` | 21.92% | 11.55 | 4.44 | 132.39 | 0.3694 | +0.1806 | 1.386 (2.030) |
| `v2.7.2` | `+ 3D-RGB (0.75, ramp=10)` | 22.17% | 11.51 | 4.93 | 138.86 | 0.3158 | +0.1784 | 1.251 (1.697) |
| `v2.7.3` | `+ Ref2V-MultiKey` + `Uni21D` | 19.82% | 10.49 | 5.01 | 138.61 | 0.2285 | +0.1179 | 1.105 (1.573) |
| **`v2.8.0`** | **`+ ClosedLoop21D + 3D-RGB (1.0, ramp=4)`** | **17.21%** | **10.24** | 4.94 | **140.22** | **0.0407** | **+0.0061** | **1.058 (1.286)** |

### 2. v2.8.0 vs v2.9.0 音画联合防劣化对照

| 50 秒 10 段口播（Shots 2–10） | `21D 超限` ↓ | `corrD` ↓ | `evMin` →1 | `tdR` ↓ | `ch16` →0 | 亮度 `Y` | `f/bg` ↑ | 人声 `HNR` ↑ | 底噪 `nf10` ↓ | 削波 `c99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.8.0` | 17.21% | 0.1041 | 1.058 | 1.070 | +0.0061 | 140.22 | 1.548 | 6.36 dB | 0.00183 | 0 |
| **`v2.9.0`** | **15.91%** | **0.0731** | **1.037** | **1.032** | **+0.0003** | **139.91** | **1.648** | **7.04 dB** | **0.00096** | **0** |

### 3. 3 分钟劣化尾段因果 A/B（`S33 → S36`）

| 方案 | `S35–S36` 人声 `HNR` ↑ | `SF1-5k` 沙哑度 ↓ | `Buz3-8k` 3–8kHz 杂声 ↓ | `S36 f/bg` ↑ | MFCC `simCtrl`（防词回声） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v2.9.0` 视觉栈（不挂 `Ref2A`） | 7.23 dB | 0.0456 | 0.0144 | 2.981 | 基准 |
| **`v2.9.0` + 原生 `Ref2A`（默认）** | **7.74 dB**（`S36: 8.46`） | **0.0388**（`-14.8%`） | **0.0069**（`-52.4%`） | 2.644 | **0.86–0.96**（未见词回声） |

> 范围说明：`v2.9.0` 采样后锚定额外耗时 `+0.0s`、`MidBlock-AttnSink` 单步约 `2ms`、`Ref2A` 占 `160 tokens`（约 `0.54%` 序列长度），前缀误差 `prefix_max_err = 0.0`；Pullback 安全性样本（`S5`）实测 `stdR = 0.996`、`lap_center = 141.9`，未见偏色或竹林软化。

---

## 三、3 分钟 36 段连续口播（v2.8.0 原版）

从同一首段连续续写 **36 段（4,320 帧 / 180.00s）**，全程 `prefix_max_err = 0.0`（完整分析见 [TALK3MIN_V28_CN.md](TALK3MIN_V28_CN.md)）：

| 指标 | Shot 1 基线 | 第 1 分钟（2–12） | 第 2 分钟（13–24） | 第 3 分钟（25–36） | 全链均值（2–36） | 斜率 / 段 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 21D 全段超限 ↓ | 20.88% | 17.10% | 15.34% | 15.97% | **16.11%** | `-0.0442%` |
| 双颊 8–32 px ↓ | 10.37 | 10.22 | 9.39 | 9.81 | **9.78** | `-0.0169` |
| 眼周高频 ↑ | 4.75 | 4.90 | 4.85 | 4.92 | **4.89** | `+0.0039` |
| 全局亮度 `Y` | 140.72 | 140.26 | 139.70 | 139.47 | **139.79** | `-0.0382` |
| `mean_L2` ↓ | 0.0298 | 0.0405 | 0.0559 | 0.0750 | **0.0576** | `+0.0017` |

---

## 四、补充消融与跨场景滚转实测

### 1. 跨场景滚转（v2.8.3，红走廊走入绿竹林停稳连拍 `S5–S8`，`896×576`）

| 方案（末段 `S8` / `S5→S8` 趋势） | `S7/S8` 单段耗时 | `21D` 全 / 尾 | `mean_L2` | `ch16_d` | `stdR 0–13 / 14–23` | 亮度 `Y` | `LapCtr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.8.2`（离开起点后锚点关闭） | `80.3s / 80.3s` | 13.86% / 12.82% | 1.3625 | +0.9254 | 0.939 / 1.095 | 91.07 → 83.47 | 107.2 |
| 仅 `Ref2V-Latent`（Rolling V1） | `88.5s / 88.7s` | 14.07% / 14.17% | 1.2879 | +0.8483 | 0.941 / 1.082 | 91.76 → 84.49 | 110.3 |
| **`v2.8.3` 滚转 + 4 层（不挂 `Ref2V`）** | **`80.7s / 80.8s`** | **4.66% / 3.69%** | **0.0496** | **-0.0002** | **0.998 / 1.004** | **99.58 → 100.17** | **136.3** |

- **50 秒口播去 `Ref2V` 对照**：保留 4 层、去掉 `Ref2V-MultiKey` 时，`Shots 2–10` 均值 `21D` 15.93%（vs 17.21%）、`mean_L2` 0.0454（vs 0.0407）、`Y` 139.76（vs 140.16）；`S8–S10` 出现轻微 `L2` 回升，故口播模式保持默认 `Ref2V-MultiKey`。

### 2. 强漂移单段消融（Shot 5 → 6，种子 `624105`，119 新增帧）

| 方案 | 尾段 / 全段 21D 超限 | 双颊 8–32 px | 眼周高频 | 全局 `Y` | `mean_L2` | `ch16` | 接缝光流比 | 耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base`（39f） | 43.44% / 47.55% | 37.04 | 3.11 | — | — | — | 2.20 | — |
| `V2`（39f） | 25.30% / 33.03% | 15.51 | 4.01 | — | — | — | 2.34 | — |
| `V3-C`（39f） | 13.71% / 22.73% | 15.05 | 4.08 | — | — | — | 2.34 | — |
| `Ref2V-Latent`（22f） | 24.16% / 29.29% | 13.94 | 4.49 | — | — | — | 2.36 | 125s |
| `R0_v273`（v2.7.3） | 13.08% / 21.08% | 11.83 | 4.67 | 137.77 | 0.2540 | +0.1595 | 1.857 | 120.6s |
| **`R10_R7_Ramp4`（v2.8.0）** | **10.77% / 18.40%** | **11.44** | **4.67** | **140.01** | **0.0790** | **+0.0293** | **1.618** | **80.4s** |

![Shot 5→6 固定机位对比](../assets/ref2v/ref2v-latent-fixed-compare.jpg)

### 3. 大幅拉远保护与 50 秒大动作交接

双构图变化保护在均值偏移 `mean_d_rms`（`0.18 → 0.38`）与小特征值最大比 `cov_max_ratio`（`1.60 → 2.20`）超出阈值时线性衰减至 0。大幅拉远样本 `MOVE`（`mean_d_rms=0.478`, `cov_max_ratio=3.332`）自动旁路。

![拉远转身对照](../assets/ref2v/ref2v-latent-move-compare.jpg)

![50 秒 4 处大动作交接三方对比（31s / 36s / 41s / 46s）](../assets/ref2v/talk50-3way-seams.jpg)
