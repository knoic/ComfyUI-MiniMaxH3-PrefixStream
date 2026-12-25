<div align="center">

# ComfyUI-MiniMaxH3-PrefixStream

**MiniMax H3 长视频续写、长链防劣化与故事板工作台**

基于 Native Masked AV 实现音画同步逐段续写；通过 AV Latent 连续解码与零额外耗时闭环根锚定显著抑制长链纹理漂移、渐进变暗和接缝跳变，并提供 2D Canvas 故事板完成分叉、重拍、闭环与遮罩重绘。

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.9.0-blue.svg)](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/tag/v2.9.0)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-green.svg)]()
[![Model](https://img.shields.io/badge/model-MiniMax--H3-orange.svg)]()

[English](README_EN.md) · [节点指南](docs/USER_GUIDE_CN.md) · [提示词指南](docs/PROMPT_GUIDE_CN.md) · [实测数据](docs/REF2V_LATENT_REFRESH_CN.md)

[防劣化实测](#anti-degradation) · [演示视频](#demo) · [机制与预设](#architecture) · [故事板与编辑](#storyboard) · [安装与工作流](#installation) · [文档索引](#docs) · [更新日志](#changelog)

</div>

---

<a id="anti-degradation"></a>

## 长链防劣化实测

MiniMax H3 多段续写容易出现渐进变暗、脸颊中频斑驳、潜空间均值偏移和接缝跳变。以下为同一首段、同一提示词与同一组种子下的 50 秒 10 段口播对照（608 × 832，24 fps，DMAD 0.8，Euler / simple 6+1 步，`158f/39f`；取第 2–10 段均值，双颊/眼周取未遮挡的 8 段：Shots 2–7、9–10，9 处接缝括号内为峰值）。

![50 秒 10 段面部时间轴五方对比（v2.7.0 – v2.8.0）](assets/ref2v/talk50-5way-faces.jpg)

| 版本 | 引入机制 | 21D 超限 ↓ | 双颊 8–32 px ↓ | 眼周高频 ↑ | 亮度 `Y` | `mean_L2` ↓ | `ch16` | 接缝光流 (峰) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shot 1 基线 | 共用首段 | 20.88% | 10.37 | 4.75 | 140.72 | — | — | — |
| `v2.7.0` | `RefreshV2` + `PhaseDrift C` | 22.03% | 13.60 | 4.38 | 132.90 | 0.3922 | +0.2017 | 1.388 (1.962) |
| `v2.7.1` | `+ Ref2V-Latent` | 21.92% | 11.55 | 4.44 | 132.39 | 0.3694 | +0.1806 | 1.386 (2.030) |
| `v2.7.2` | `+ 3D-RGB (0.75, ramp=10)` | 22.17% | 11.51 | 4.93 | 138.86 | 0.3158 | +0.1784 | 1.251 (1.697) |
| `v2.7.3` | `+ Ref2V-MultiKey` + `Uni21D` | 19.82% | 10.49 | 5.01 | 138.61 | 0.2285 | +0.1179 | 1.105 (1.573) |
| **`v2.8.0`** | **`+ ClosedLoop21D + 3D-RGB (1.0, ramp=4)`** | **17.21%** | **10.24** | 4.94 | **140.22** | **0.0407** | **+0.0061** | **1.058 (1.286)** |

指标说明：`21D 超限` 为非 RGB 潜空间纹理异常占比，`双颊 8–32 px` 衡量像素域皮肤斑驳，`眼周高频` 用于确认细节未被平滑抹掉，`mean_L2` / `ch16` 反映相对首段的潜空间均值漂移，`接缝光流` 为运动补偿后的交接帧跳变比（越接近 1 越平顺）。

#### `v2.9.0` 音画联合防劣化实测（同首段 / 同提示词 / 同种子）

在 `v2.8.0` 基础上引入采样内 `InLoop CORAL-v4 / SW-OT / ST-HF-CORAL-21D`、单边超额虚化保护、FastStream `MidBlock-AttnSink`（口播专用）以及原生 on-manifold 根音色 `Ref2A` + Studio 宽带下扩停顿降噪后，50 秒 10 段口播与 3 分钟劣化尾段（`S33 → S36`）对照如下：

| 50 秒 10 段口播（Shots 2–10） | `21D 超限` ↓ | `corrD` ↓ | `evMin` →1 | `tdR` ↓ | `ch16` →0 | 亮度 `Y` | `f/bg` ↑ | 人声 `HNR` ↑ | 底噪 `nf10` ↓ | 削波 `c99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.8.0` | 17.21% | 0.1041 | 1.058 | 1.070 | +0.0061 | 140.22 | 1.548 | 6.36 dB | 0.00183 | 0 |
| **`v2.9.0`** | **15.91%** | **0.0731** | **1.037** | **1.032** | **+0.0003** | **139.91** | **1.648** | **7.04 dB** | **0.00096** | **0** |

| 3 分钟劣化尾段因果 A/B（`S33 → S36`） | `S35–S36` 人声 `HNR` ↑ | `SF1-5k` 沙哑度 ↓ | `Buz3-8k` 3–8kHz 杂声 ↓ | `S36 f/bg` ↑ | MFCC `simCtrl`（防词回声） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v2.9.0` 视觉栈（不挂 `Ref2A`） | 7.23 dB | 0.0456 | 0.0144 | 2.981 | 基准 |
| **`v2.9.0` + 原生 `Ref2A`（默认）** | **7.74 dB**（`S36: 8.46`） | **0.0388**（`-14.8%`） | **0.0069**（`-52.4%`） | 2.644 | **0.86–0.96**（未见词回声） |

测试范围：`v2.9.0` 采样后锚定额外耗时 `+0.0s`、`MidBlock-AttnSink` 融合 CUDA LSE 单步约 `2ms`、`Ref2A` 占 `160 tokens`（约 `0.54%` 序列长度），前缀误差 `prefix_max_err = 0.0`；在 Pullback 安全性样本（`S5`）中实测 `stdR = 0.996`、`lap_center = 141.9`，未见偏色或竹林软化。当前数据基于上述固定基准素材，大幅换光、多人交互或不同 LoRA/采样器组合仍需按实际场景复核。

<details>
<summary>展开更多对照：强漂移单段消融、大幅拉远保护、大动作接缝</summary>

#### 1. 强漂移单段消融（Shot 5 → 6，种子 `624105`，119 新增帧）

| 方案 | 尾段 / 全段 21D 超限 | 双颊 8–32 px | 眼周高频 | 全局 `Y` | `mean_L2` | `ch16` | 接缝光流比 | 耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base`（39f） | 43.44% / 47.55% | 37.04 | 3.11 | — | — | — | 2.20 | — |
| `V2`（39f） | 25.30% / 33.03% | 15.51 | 4.01 | — | — | — | 2.34 | — |
| `V3-C`（39f） | 13.71% / 22.73% | 15.05 | 4.08 | — | — | — | 2.34 | — |
| `Ref2V-Latent`（22f） | 24.16% / 29.29% | 13.94 | 4.49 | — | — | — | 2.36 | 125s |
| `R0_v273`（v2.7.3） | 13.08% / 21.08% | 11.83 | 4.67 | 137.77 | 0.2540 | +0.1595 | 1.857 | 120.6s |
| **`R10_R7_Ramp4`（v2.8.0）** | **10.77% / 18.40%** | **11.44** | **4.67** | **140.01** | **0.0790** | **+0.0293** | **1.618** | **80.4s** |

![Shot 5→6 固定机位对比](assets/ref2v/ref2v-latent-fixed-compare.jpg)

#### 2. 大幅拉远转身与构图保护（`move`，22f 重叠 + 7 步首段参考）

双构图变化保护在均值偏移 `mean_d_rms`（`0.18 → 0.38`）与小特征值最大比 `cov_max_ratio`（`1.60 → 2.20`）超出阈值时线性衰减至 0。实测大幅拉远样本 `MOVE`（`mean_d_rms=0.478`, `cov_max_ratio=3.332`）自动旁路，避免破坏运镜与景别过渡。

![拉远转身对照](assets/ref2v/ref2v-latent-move-compare.jpg)

#### 3. 50 秒 4 处大动作交接（31s 摇头 / 36s 抬手 / 41s 跨段托腮 / 46s 转身回望）

![50 秒 4 处大动作交接三方对比（31s / 36s / 41s / 46s）](assets/ref2v/talk50-3way-seams.jpg)

</details>

详细数据与实现见：[3 分钟 36 段实测报告](docs/TALK3MIN_V28_CN.md) · [Ref2V-Latent 与闭环 21D 实测报告](docs/REF2V_LATENT_REFRESH_CN.md) · [劣化分析总览](docs/DEGRADATION_ANALYSIS_CN.md) · [口播与 Refresh V2 实测](docs/REFRESH_V2_CN.md)

---

<a id="demo"></a>

## 演示视频

### 黄蓉讲桃花岛的故事 · 3 分钟 36 段有声口播（v2.8.0 原版）

![黄蓉 3 分钟 36 段关键帧时间轴（Shot 01–36）](assets/ref2v/talk3min-v28-timeline.jpg)

[下载原片（MP4，90.5 MiB / 94.9 MB，v2.8.0 Release）](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/download/v2.8.0/HuangRong_3min.mp4) · [查看完整 36 段实测报告与提示词存档](docs/TALK3MIN_V28_CN.md)

从同一首段连续续写 **36 段（4,320 帧 / 180.00s）**，全程 `prefix_max_err = 0.0`：

| 指标 | Shot 1 基线 | 第 1 分钟（2–12） | 第 2 分钟（13–24） | 第 3 分钟（25–36） | 全链均值（2–36） | 斜率 / 段 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 21D 全段超限 ↓ | 20.88% | 17.10% | 15.34% | 15.97% | **16.11%** | `-0.0442%` |
| 双颊 8–32 px ↓ | 10.37 | 10.22 | 9.39 | 9.81 | **9.78** | `-0.0169` |
| 眼周高频 ↑ | 4.75 | 4.90 | 4.85 | 4.92 | **4.89** | `+0.0039` |
| 全局亮度 `Y` | 140.72 | 140.26 | 139.70 | 139.47 | **139.79** | `-0.0382` |
| `mean_L2` ↓ | 0.0298 | 0.0405 | 0.0559 | 0.0750 | **0.0576** | `+0.0017` |

**复现设置**：608 × 832，24 fps，DMAD LoRA 0.8，Euler / simple 6+1 步，每窗 158 帧，重叠 39 帧，预设 `Talking Head (口播模式)`（`dit_feature_guard=0.55`、`ref_lighting_balance=1.6`），沿镜头树连续解码导出 180s 原片。35 处接缝 `raw` 均值 `1.221`、`warp` 均值 `1.159`（注：原版 Shot 18 含一次前倾抬手提示词诱发跳变 `f2105`，保留原版未做重拍替换，详见[报告说明](docs/TALK3MIN_V28_CN.md)）。

<details>
<summary>50 秒口播演示（v2.7.0）、工作流动图与往期一镜到底演示</summary>

#### 黄蓉讲桃花岛的故事 · 50 秒有声口播（v2.7.0）

https://github.com/user-attachments/assets/52a7095d-1d66-4232-9cb3-2bd0e4bc36d7

[下载原片（MP4，24.8 MB）](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/download/v2.7.0/HuangRong_50s.mp4) · [查看动作截图](assets/readme/talking-head-50s.jpg)

从首段开始连续续写 10 段。**31 秒**开始摇头，**36 秒**抬手托腮，**41 秒**跨段保持托腮再放下手，**46 秒**转身回望。[口播设置与适用范围](docs/USER_GUIDE_CN.md#talking-head)

![生成首个镜头、逐段续写、分叉并导出](assets/readme/overview-zh.gif)

动图展示真实插件界面，帆船的生成和导出过程为模拟。下方为往期导出视频。

https://github.com/user-attachments/assets/6366a7d1-8607-4f9c-bf29-95c7ac4cd92b

![MiniMax H3 2D Canvas 故事板树谱](assets/readme/storyboard-tree-zh.jpg)

</details>

---

<a id="architecture"></a>

## 防劣化机制与续写预设

### 四层防劣化管线（v2.9.0）

| 层级 | 模块 | 作用机制 | 开销 |
| :--- | :--- | :--- | :---: |
| **1. 解码与音频基座** | `Clip Bin Lineage Decode` / `Context AV VAE Decode` · [`pipeline/audio_stabilizer.py`](pipeline/audio_stabilizer.py) | AV Latent 空间拼接后执行单次连续视频 VAE 解码 + BigVGAN 分块 Halo 音频解码（`256 core + 32 halo` + `2ms` 升余弦 Halo 微交叉淡化 + 平滑 Studio 宽带下扩停顿降噪与软膝限幅）；全局整数 Audio Tick 网格与亚 tick RoPE 相位补偿（`-1/3 / 0 / +1/3`） | 抑制冷启动接缝、chunk 边沿跳变与累积音画漂移 |
| **2. 采样内稳定与注意力锚定** | [`pipeline/refresh_v2.py`](pipeline/refresh_v2.py) · [`pipeline/uni21d_spectral_anchor.py`](pipeline/uni21d_spectral_anchor.py) · [`pipeline/midblock_attn_sink.py`](pipeline/midblock_attn_sink.py) · [`pipeline/anchor_sink.py`](pipeline/anchor_sink.py) | 保留末两步视频历史与父段音频，覆写前 `10` 步为首段画面（`select_quiet_window` 降音唇冲突）；采样内联合执行 `Uni21D`、`InLoop CORAL-v4`（Sigma 退火 `0.68 → 0.32`）、`SW-OT`、单边超额虚化保护与 `ST-HF-CORAL-21D` / 零均值 `RGB3D` 高频沸腾抑制；`blocks 18–30` `MidBlock-AttnSink`（口播专用）与 `blocks 31–47` FastStream `Anchor Sink`（`head_forcing`）稳固外观与光影 | `0` 额外 Token / NFE（融合 LSE 约 `2ms`/步） |
| **3. 采样后正交闭环与门控** | [`pipeline/closed_loop_21d_anchor.py`](pipeline/closed_loop_21d_anchor.py) · [`pipeline/root_photo_anchor.py`](pipeline/root_photo_anchor.py) · [`pipeline/rolling_scene_anchor.py`](pipeline/rolling_scene_anchor.py) · [`pipeline/one_take.py`](pipeline/one_take.py) | `OUTER_SAMPLE` 正交分解（`P21 = I - U_rgb @ U_rgb.T`，3D-RGB 泄漏 `< 1e-5`）：21D 均值收缩 + 协方差上限 + 时空高频沸腾抑制；3D 线性 RGB 曝光锁（`1.0, ramp=4`，含 21D 换景衰减与色差保护）；`One-Take` 支持动态场景滚转、第 2 镜 `root_interior_framing_score` 与 `drift > 0.35 & framing < 0.85` 场景漂移门控，前缀比特级不变 | `+0.0s`（0 额外显存/Token/NFE） |
| **4. 非时间轴音画参考** | [`pipeline/ref2v_latent_inject.py`](pipeline/ref2v_latent_inject.py) · [`pipeline/root_ref2a.py`](pipeline/root_ref2a.py) | `Ref2V-Latent` / `Ref2V-MultiKey` 复用首段 phase-0 视频潜变量追加至 `minimax_refs`；口播模式下 `Ref2A` 追加首镜 2.0s 活跃语音原生 `kind="audio"` 参考（不改提示词、不做 32D off-manifold 改写） | 视频 +7/+8/+12 步，音频 +160 tokens（约 `0.54%`，外部参考或 `One-Take` 换景时跳过） |

> 角色分工（基于下表样本）：亮度保持与 21D 均值/方差收敛主要由层 2、层 3 承担；层 4（`Ref2V` / `Ref2A`）提供非时间轴外观与原声根参考，在不改变生成流形的前提下抑制长链人声底噪与 3–8kHz 金属杂声。

### 续写预设矩阵（v2.9.0）

| 预设 | 适用场景 | 启用策略 | 额外开销 |
| :--- | :--- | :--- | :---: |
| **One-Take（一镜到底，默认）** | 运镜、多场景长镜、带参考图续写 | `framing >= 0.90`（第 2 镜联合核验 `root_interior_framing_score`）启用门控 `RefreshV2` + `Ref2V-Latent` + `Uni21D`；`< 0.90` 跳过 `Ref2V`/`Uni21D`；`framing < 0.65` 或 `drift > 0.35 & framing < 0.85` 同步跳过 `ClosedLoop21D`/`RootPhoto`；不启用 `MidBlock-AttnSink`；离开旧景连续 2 段停稳且清晰度达标后滚转新 `scene_root` | 滚转后与关闭锚点相近（样本中 `S7/S8` 差约 `0.5s`） |
| **Talking Head（口播模式）** | 单人近景讲话（建议重叠 39 帧） | 静默窗 `RefreshV2` + `Ref2V-MultiKey` + 原生 `Ref2A` + `MidBlock-AttnSink` + `Uni21D` + `InLoop/Outer ClosedLoop21D (ST-HF)` + `3D-RGB (1.0, ramp=4)` | 低（+8 视频步 +160 音频 token，闭环 `+0.0s`） |
| **No-Ref 60s+（Deep Sink）** | 无 `ref_img` / `ref_video` 纯文生视频长链 | 恒定 `51f` 相对 RoPE + `Ref2V-Latent` + `ClosedLoop21D` + `3D-RGB (1.0, ramp=4)`（`tail_noise_aug=0` 时启用 `Uni21D`） | 低（闭环 `+0.0s`） |
| **Off（Light Guard 轻量模式）** | 保留父段历史、零额外显存/Token | 仅 `ClosedLoop21D` + `3D-RGB (1.0, ramp=4)`（无 `RefreshV2` / `Ref2V` / `Ref2A` / `Uni21D` / `MidBlock`） | `+0.0s` / 0 额外显存/Token |

> 旧版 `Origin 1f (Global RoPE)` 已从面板隐藏（后端枚举保留以兼容旧工作流）。

### 补充对照：跨场景滚转（v2.8.3）与去 `Ref2V`

以下为单角色（黄蓉）、单组种子、固定实验脚本下的实测数据，其他素材与运镜组合需单独复核。

- **竹林停稳 4 段（`896×576`，`S5–S8`，共用同一份 `S1–S4` 与种子）**：

| 方案（末段 `S8` / `S5→S8` 趋势） | `S7/S8` 单段耗时 | `21D` 全 / 尾 | `mean_L2` | `ch16_d` | `stdR 0–13 / 14–23` | 亮度 `Y` | `LapCtr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.8.2`（离开起点后锚点关闭） | `80.3s / 80.3s` | 13.86% / 12.82% | 1.3625 | +0.9254 | 0.939 / 1.095 | 91.07 → 83.47 | 107.2 |
| 仅 `Ref2V-Latent`（Rolling V1） | `88.5s / 88.7s` | 14.07% / 14.17% | 1.2879 | +0.8483 | 0.941 / 1.082 | 91.76 → 84.49 | 110.3 |
| `v2.8.3` 滚转 + 4 层（不挂 `Ref2V`） | `80.7s / 80.8s` | 4.66% / 3.69% | 0.0496 | -0.0002 | 0.998 / 1.004 | 99.58 → 100.17 | 136.3 |

- **50 秒 10 段口播去 `Ref2V` 对照**（`608×832`，同源 `Shot 1` 与种子）：保留 4 层、去掉 `Ref2V-MultiKey` 时，`Shots 2–10` 均值 `21D` 15.93%（vs 17.21%）、`mean_L2` 0.0454（vs 0.0407）、`Y` 139.76（vs 140.16）、`seam_raw` 1.104（vs 1.121）；`S8–S10` 出现轻微 `L2` 回升（0.0605 / 0.0668 / 0.0627，vs 0.0511 / 0.0407 / 0.0460），且 3 分钟长链未测无 `Ref2V`，故口播模式保持默认 `Ref2V-MultiKey` 不变。

<details>
<summary>展开底层说明：连续解码原理、其余护栏与自动跳过条件</summary>

#### 连续解码为何能减少接缝劣化

> 感谢 [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) 在 [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 中提出的架构建议，促成了 v2.0 的连续解码重构。

- **因果 3D 视频 VAE 的冷启动边界效应**：每段单独从零状态解码时，段首若干帧重建偏软、亮色易偏移，拼接后形成周期性接缝。
- **BigVGAN 音频 VAE 的切片断层**：独立解码音频容易在接缝处出现相位不连续或轻微爆音。
- **处理方式**：`Clip Bin Lineage Decode` 自动识别每段真实重叠帧（兼容 `5 / 22 / 39f` 混合链），在 Latent 空间拼接后执行单次连续视频解码 + BigVGAN Halo 音频解码；`Context AV VAE Decode` 在实时预览时自动拼上完整上一段 Latent 再裁切新增部分。

#### 其余护栏与自动跳过条件

- **频谱与光度根锚定（`spectral_clamp_strength`，默认 `0.0`，按需开启）**：采用与 `sigma_shift_video` 解耦的归一化步进窗（末步跳过），基于实测 `minimax_h3_video_vae_fp16` 24ch→3D RGB 线性子空间与跨周期线性插值抑制 17 帧周期轻闪；真实切景自动绕行。
- **接缝护盾光影层注意力权重（`ref_lighting_balance`，默认 `x1.6`）**：在 H3 光影/肤质层（blocks 31–47）保护接缝首步不跳切，其余新生成帧守恒迁回清晰参考（`ref_img` / 桥接右端目标）。
- **DiT 隐层特征护盾（`dit_feature_guard`，默认 `0.55`）**：在 blocks 26–47 对继承前缀施加渐进高频阻尼，并在桥接模式下逐相位对齐目标端特征。
- **桥接 / 闭环末端校准**：同相位（`0..4`）9 通道光度 + 末端全 24 通道全局对齐 + 宽核宏观 2D 光照场 + 结构/运动双门控中尺度局部色差收敛，配合短前缀左缝护栏。
- **自动跳过条件**：接入外部 `ref_video` 时跳过 `Ref2V`、`ClosedLoop21D`、`RootPhoto` 与静态 FL2VA `cond` 注入；开启 `spectral_clamp_strength > 0` 或无场景首段时跳过 `ClosedLoop21D` 与 `RootPhoto`；旧版 `Fixed Shot Keystone` 沿用 `Ref2V-Latent` + `RootPhoto(0.75, ramp=10)`。

</details>

---

<a id="storyboard"></a>

## 故事板与编辑功能

2D Canvas 故事板支持关系树 / 卡片流双视图、切镜新场景、中段截断分叉、虚拟占位预览与片段原地改名；`MiniMax H3 续写配置` 提供场景预设胶囊、重叠帧数选择与折叠音画高级抽屉，随 ComfyUI 自动切换简体中文 / English。

<a id="mask-edit"></a>

### 遮罩重绘（实验）

**已有续写工作流和遮罩生成流程？只加两根线。**

1. 树谱的 **视频帧**（`video_frames`）→ 遮罩工作流的 **图像输入**（`images`）。
2. 遮罩工作流的 **`MASK` 输出** → 续写应用器的 **重绘遮罩**（`mask`）。

原有 Latent、采样、解码和归档接线保持不变。选中镜头，点击 **遮罩重绘**，修改提示词后运行。想继续生成时，切回 **自动续写** 即可，无需拔线。

![两根新增连线、局部换帆及切回自动续写的操作演示](assets/readme/mask-edit-zh.gif)

[查看两根线的接法](assets/readme/mask-wiring-zh.png) · [下载 SAM 3.1 遮罩重绘示例工作流](examples/MiniMaxH3_Mask_Edit_SAM31.json) · 动图使用树谱界面，追踪、重绘和归档为模拟演示。

<details>
<summary>还没有遮罩工作流？展开 SAM 3.1 和 H3 的完整接线说明</summary>

#### 1. 确认树谱的输出

选中要修改的镜头。树谱的 **视频帧** 给 SAM 看，**Latent** 给 H3 作重绘底图。原有续写流程通常已接好 Latent。

| 从输出端拉线 | 接到输入端 | 作用 |
|---|---|---|
| 故事板树谱 → 视频帧 `video_frames` | Run SAM3 Video Track → `images` | 发送整批可见帧，无需额外解码节点 |
| 故事板树谱 → `latent` | 续写应用器 → 上一段 Latent `context_latent` | 提供原片完整画面和音频 |

如果归档视频缺失或与镜头不匹配，请给树谱接上 **视频 VAE**。124 帧中有 39 帧前缀时，SAM 收到 85 帧，应用器会自动对齐前缀。

#### 2. 追踪目标，把遮罩接回续写应用器

1. 用 **Load Checkpoint** 加载 SAM 3.1。将它的 `MODEL` 接到 **Run SAM3 Video Track → model**，`CLIP` 接到 **CLIP Text Encode → clip**。输入识别词 `red sail`，将编码结果接到追踪节点的 `conditioning`。
2. 将 **Run SAM3 Video Track → track_data** 接到 **SAM3 Track to Mask → track_data**。需要确认对象编号时，另接 **SAM3 Track Preview** 的 `track_data` 和树谱的 `video_frames → images`。在 `object_indices` 填入目标编号，留空会合并全部目标。
3. 将 **SAM3 Track to Mask → masks** 接到 **续写应用器 → 重绘遮罩 `mask`**。默认白色重绘，黑色保留。其他工具若已输出标准 `MASK`，可直接从这一步接入。

#### 3. 用 H3 采样，分别预览和归档

H3 提示词描述**改完后的画面**，例如“主帆为蓝色，中央有一枚白色四角星”。续写应用器的 `model` 使用 **H3 模型**。保留原有噪声、采样器和调度器接线，选择 **Native Masked AV**。

| 从输出端拉线 | 接到输入端 |
|---|---|
| MiniMaxH3ReferenceToVideo → `positive`、空 `LATENT` | 续写应用器 → 正向条件 `conditioning`、目标 Latent `target_latent` |
| 续写应用器 → `model`、`conditioning` | Basic Guider → `model`、`conditioning` |
| Basic Guider → `GUIDER` | SamplerCustomAdvanced → `guider` |
| 续写应用器 → 遮罩 Latent `masked_latent` | SamplerCustomAdvanced → `latent_image` |
| SamplerCustomAdvanced → **`output`** | 上下文音视频无损解码 → 当前 Latent `curr_latent` |
| SamplerCustomAdvanced → **同一个 `output`** | 媒体库归档器 → `latent` |
| 故事板树谱 → `clip_context` | 媒体库归档器 → `clip_context` |
| 上下文音视频无损解码 → `images` | 媒体库归档器 → `images`，用于缩略图 |

给解码器接上视频和音频 VAE，将 `images`、`audio` 接到视频合成节点。局部采样时，普通 VAE 可能只显示裁剪区域。PrefixStream 的上下文解码器和归档器都会自动将结果回贴到完整画幅。

重绘卡左侧锁前，右侧锁后。没有可接续的相邻镜头时，对应开关置灰。可在续写配置的高级设置中调整裁剪、扩张和羽化。

</details>

<a id="tail-context"></a>

### 指定尾部上下文（无缝循环 / 跨支线桥接 / 尾锁新片头）

在续写、分叉或生成独立新片头时，可以把即将生成的片段**片尾锁定到媒体库中任意镜头的片头**，在 **Native Masked AV** 模式下一次采样完成双端或尾端衔接：

![指定尾部上下文：跨支线首尾接续、首尾闭环循环与尾部固定新片头操作演示](assets/readme/tail-context-zh.gif)

- **无缝循环（首尾闭环）**：右侧端口拖回首段片头即可自然过渡回第一帧（单遍循环导出时 `VHS_VideoCombine` 的 `loop_count` 保持 `0`；闭环导出自动启用首尾 Halo 连续解码）。
- **跨支线桥接 / 倒推开场 / 中段直连**：可连接任意另一支线镜头生成过渡桥段，或在「独立新片头 / 切镜新场景」下零左端上下文生成落位到既有镜头的开场，亦可叠加「中段截断分叉」。
- **操作方式**：关系树画布直接**拖线磁吸**（边缘自动滚屏）、点击右侧端口进入**画布点选模式**（`Esc` 取消），或在侧边栏 **「尾部上下文 (首尾接续)」** 下拉框中选择（关系树 / 卡片流通用）。

<a id="import-video"></a>

### 导入已有视频为镜头

在 **MiniMax H3 Clip Bin Tree Picker** 的虚线卡片右上角点击「导入」。续写或切镜时，第一段素材会以切镜方式接在当前镜头之后。选择「新片头」可另起一条独立主线。入库完成后会自动选中最后一个导入的镜头。

![在镜头树左侧栏导入视频，拖动 IN 选择片段，入库后双击镜头查看分辨率](assets/readme/import-video-zh.gif)

*动图使用示例项目演示实际镜头库界面，编码进度为模拟数据。*

- **首次接线**：将支持编码的 H3 视频 VAE 接到 `video_vae`、音频 VAE 接到 `audio_vae`（无声素材也需接音频 VAE），环境需安装 `ffmpeg` 和 `ffprobe`。
- **选择素材**　也可以从左侧栏「＋ 导入视频」或既有镜头的右键菜单进入。单选文件可拖动 **IN / OUT** 截取区间，并选择是否保留原声。点击「确认入库」独立排队编码，不触发采样器。
- **核对帧数**　双击镜头查看分辨率、正片帧数和时长。保留完整区间时，详情会单列「尾部补帧」，有借帧时还会显示「相邻镜头借帧」。这些额外帧不计入正片时长。
- **连续片段**　一次多选同一长视频切出的文件，核对按文件名自然排序的列表。每个文件整段入库，按切镜关系串联，入库尺寸需一致。每段独立转为 24 fps，至少 5 帧。建议先把原片转为 24 fps 再切分，避免分段转换产生舍入误差。
- **拖线串联与断开**　从 A 右侧橙色箭头拖到 B，B 会接在 A 之后，替换原有切镜关系。两镜头的宽高须一致。按住黄色虚线或「✂️ 切镜」标签，拖到空白处松手即可断开。按 **Esc** 取消拖动，双击 B 可重置串联关系。拖线不会重新编码或借帧。
- **保留完整区间**　默认开启。编码时向前借最多 17 帧，再向后借 0～16 帧对齐 H3，素材末尾不足时重复末帧并补静音。单选只用选区，缺帧时同样补尾。镜头库保留完整 latent，预览、遮罩和输出只用正文。重绘后将 Context AV VAE Decode 的画面和音频连到 Saver，latent 直接使用采样结果。整链使用 Clip Bin Lineage Decode，无需额外裁切。独立重绘仍可能出现视觉接缝。
- **兼容与存储**　单选取消勾选可沿用旧版片头裁切。旧镜头按原记录读取。画幅差异 ≤ 10% 时自动居中裁切，否则补黑边。原片保存在 `input/minimax_import`。

<a id="two-sided-retake"></a>

### 中段分叉与双端重生成

中间某段需要重做时，保留原版并让新版同时锁住前一段片尾与后一段片头，无缝接回同一个后续镜头：

![Shot 9 的重生成入口与两条虚线，分别连接 Shot 8 片尾和 Shot 10 片头](assets/readme/two-sided-retake.png)

1. 悬停目标镜头（如 **Shot 9**）点击 **「重生成」**（多个可接回镜头时在侧栏确认目标）。
2. 两条虚线表示采样时锁定的前段片尾 + 后段片头上下文，保持 **Native Masked AV** 并修改提示词后排队。
3. 保存后点击 **「原版」** 或 **「新版」** 切换蓝线经过的导出路线，再点击 **「仅导出」**。

此外还支持 **[从片段中间裁剪接续](docs/USER_GUIDE_CN.md#从片段中间裁剪接续)**、**切镜新场景（Scene Cut）**、**片段原地改名** 与 **详情窗调整切镜串联顺序**。

---

<a id="installation"></a><a id="-安装与验证"></a>

## 安装与工作流

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git
cd ComfyUI-MiniMaxH3-PrefixStream
pip install -r requirements.txt
```

重启 ComfyUI 后即可使用。

### 示例工作流

| 工作流 | 说明 |
| :--- | :--- |
| [`MiniMaxH3_PrefixStream_v1.0.json`](examples/MiniMaxH3_PrefixStream_v1.0.json) | 完整续写 + 一键导出（推荐） |
| [`MiniMaxH3_Mask_Edit_SAM31.json`](examples/MiniMaxH3_Mask_Edit_SAM31.json) | 遮罩重绘（SAM 3.1 追踪 + H3 局部重绘 + 自动切回续写） |
| [`MiniMaxH3_LatentChain_ContinuousDecode.json`](examples/MiniMaxH3_LatentChain_ContinuousDecode.json) | 轻量独立全量导出（无 DiT） |

![生成与仅导出两条流程](assets/readme/workflow-zh.svg)

下图以从 Shot 9 续写 Shot 10 为例：**预览**只显示新增的 85 帧，**归档**保留含 39 帧重叠的完整采样结果。

![六个核心节点的输入和输出，从选择上一段、设置重叠到预览、归档和导出](assets/readme/core-nodes-zh.svg)

[查看接线图解与端口表](docs/USER_GUIDE_CN.md#核心节点与接线)

<details>
<summary>6 个核心节点英文名称与分类</summary>

| 节点 | 分类 | 用途 |
| :--- | :--- | :--- |
| **`MiniMax H3 Continuation Config`** | `MiniMaxH3/PrefixStream` | 选择续写预设，设置与上一段重叠的帧数。 |
| **`MiniMax H3 Continuation Applier`** | `MiniMaxH3/PrefixStream` | 用上一段的结尾引导下一段生成。 |
| **`MiniMax H3 Context AV VAE Decode`** | `MiniMaxH3/PrefixStream` | 预览本次新增的画面和声音。 |
| **`MiniMax H3 Clip Bin Tree Picker`** | `MiniMaxH3/ClipBin` | [导入视频](#import-video)，选择要续写、重拍或导出的片段。 |
| **`MiniMax H3 Clip Bin Saver (PrefixStream)`** | `MiniMaxH3/ClipBin` | 将片段和它在故事板中的位置保存到项目。 |
| **`MiniMax H3 Clip Bin Lineage Decode`** | `MiniMaxH3/ClipBin` | 按所选路线合并片段，将画面和声音送到视频输出节点。 |

</details>

<details>
<summary>自定义媒体库目录（`clip_bin_config.json` / 环境变量）</summary>

媒体库数据（项目、Latent、关键帧、视频与时间线状态）默认保存在 `Output/minimax_h3_bins`。需要更换位置时，编辑自定义节点根目录下的 [`clip_bin_config.json`](clip_bin_config.json)：

```json
{
  "clip_bin_dir": "D:\\MiniMaxMedia"
}
```

- `clip_bin_dir` 留空即使用默认目录；支持绝对路径或相对 ComfyUI 根目录的路径，目录不存在会自动创建；
- Windows 路径推荐用正斜杠（如 `D:/MiniMaxMedia`），单个反斜杠（`D:\MiniMaxMedia`）也会在读取时自动兼容解析；
- Linux 下填写 POSIX 路径（如 `/data/MiniMaxMedia`）；与当前系统不匹配的 Windows/Linux 绝对路径会被忽略并回退默认目录；
- 需要在 Windows / Linux 间共用同一份配置时，可填相对路径（如 `media_library`，相对 ComfyUI 根目录解析）；
- 配置文件会在读取时重新加载，修改后刷新页面/重启 ComfyUI 即可生效（建议在无任务运行时修改）；
- 也可用环境变量 `MINIMAX_CLIP_BIN_DIR`（优先级高于配置文件）；
- 目录切换只通过本地配置文件完成，不提供网页/HTTP 修改入口。

</details>

<details>
<summary>本地单元测试</summary>

```bash
python -m unittest discover -s tests -p "test_*.py" -v
node tests/test_clip_bin_frontend.cjs
node tests/test_continuation_ui.mjs
```

</details>

---

<a id="docs"></a>

## 文档与研究记录

| 文档 | 中文 | English | 内容 |
| :--- | :---: | :---: | :--- |
| 节点与操作指南 | [USER_GUIDE_CN.md](docs/USER_GUIDE_CN.md) | [USER_GUIDE_EN.md](docs/USER_GUIDE_EN.md) | 续写、One-Take、口播模式、重拍、导出与接线 |
| 接续提示词编写指南 | [PROMPT_GUIDE_CN.md](docs/PROMPT_GUIDE_CN.md) | [PROMPT_GUIDE_EN.md](docs/PROMPT_GUIDE_EN.md) | 冻结前缀时间轴偏移、新增时长台词预算、模板与跨段/桥接/循环范例 |
| Ref2V-Latent 与闭环 21D 锚定 | [REF2V_LATENT_REFRESH_CN.md](docs/REF2V_LATENT_REFRESH_CN.md) | [REF2V_LATENT_REFRESH_EN.md](docs/REF2V_LATENT_REFRESH_EN.md) | 架构、开关表、消融与黄蓉 50 秒五方实测 |
| 3 分钟 36 段实测与 Shot 18 修复 | [TALK3MIN_V28_CN.md](docs/TALK3MIN_V28_CN.md) | [TALK3MIN_V28_EN.md](docs/TALK3MIN_V28_EN.md) | 分时段稳定性、36 段全部提示词存档与双端重生成修复 |
| 劣化分析总览（v2.0 – v2.8.0） | [DEGRADATION_ANALYSIS_CN.md](docs/DEGRADATION_ANALYSIS_CN.md) | [DEGRADATION_ANALYSIS_EN.md](docs/DEGRADATION_ANALYSIS_EN.md) | 连续解码、DiT 反馈漂移排查矩阵与演进路线 |
| 口播模式与 Refresh V2 实测 | [REFRESH_V2_CN.md](docs/REFRESH_V2_CN.md) | [REFRESH_V2_EN.md](docs/REFRESH_V2_EN.md) | 自动调度、`PhaseDrift C`、静默窗与接缝像素复核 |

<details>
<summary>展开防劣化研究与实验档案（7 份中英双语报告，历史/探索阶段）</summary>

| 报告 | 中文 | English | 范围与结论 |
| :--- | :---: | :---: | :--- |
| 10+2 首段历史替换原型（v1） | [ROOT_HISTORY_REFRESH_CN.md](docs/ROOT_HISTORY_REFRESH_CN.md) | [ROOT_HISTORY_REFRESH_EN.md](docs/ROOT_HISTORY_REFRESH_EN.md) | Shot 5→6 早期固定机位原型，后续演进为 Refresh V2 |
| 交接尾段历史纹理控制提案 | [ADAPTIVE_CONTINUATION_CN.md](docs/ADAPTIVE_CONTINUATION_CN.md) | [ADAPTIVE_CONTINUATION_EN.md](docs/ADAPTIVE_CONTINUATION_EN.md) | v2.3.1 离线诊断提案与长链验收协议（未作首选升级） |
| 真实 H3 权重单步传播实验 | [H3_PROPAGATION_STUDY_CN.md](docs/H3_PROPAGATION_STUDY_CN.md) | [H3_PROPAGATION_STUDY_EN.md](docs/H3_PROPAGATION_STUDY_EN.md) | 50 层 K/V 回填、早期 vs 中后期传播与精度对比 |
| 运动与外观双路径原型 | [DUAL_PATH_CN.md](docs/DUAL_PATH_CN.md) | [DUAL_PATH_EN.md](docs/DUAL_PATH_EN.md) | 注意力组重分配诊断（无稳定净收益，未接入正式节点） |
| 顺序续写与父段去噪轨迹 | [SEQUENTIAL_HISTORY_CN.md](docs/SEQUENTIAL_HISTORY_CN.md) | [SEQUENTIAL_HISTORY_EN.md](docs/SEQUENTIAL_HISTORY_EN.md) | VAE 交接复核、直线回放否定与末期纹理突增检测 |
| VAE 往返均值校正与回测设计 | [H3_CYCLE_STUDY_CN.md](docs/H3_CYCLE_STUDY_CN.md) | [H3_CYCLE_STUDY_EN.md](docs/H3_CYCLE_STUDY_EN.md) | 否定固定均值校正，提出同镜头过去段回测方案 |
| H3 长视频论文复核与协方差回放 | [H3_PAPERS_TAIL_PC_CN.md](docs/H3_PAPERS_TAIL_PC_CN.md) | [H3_PAPERS_TAIL_PC_EN.md](docs/H3_PAPERS_TAIL_PC_EN.md) | RH-H3 Infinite 等论文复核与 15 处交接点回放 |

</details>

---

<a id="changelog"></a>

## 更新日志

### v2.9.0 · 采样内/后多维防劣化、FastStream 注意力锚定、原生 `Ref2A` 根音色与 One-Take 双重门控

- **采样内 + 采样后防劣化栈升级**（[`pipeline/closed_loop_21d_anchor.py`](pipeline/closed_loop_21d_anchor.py)、[`pipeline/v4_lab.py`](pipeline/v4_lab.py)、[`pipeline/v5_lab.py`](pipeline/v5_lab.py)、[`pipeline/v6_sthf_lab.py`](pipeline/v6_sthf_lab.py)）：采样内新增 `InLoop CORAL-v4`（Sigma 退火 `0.68 → 0.32`）、`SW-OT`、单边超额虚化保护（`apply_excess_bokeh_damp_21d`，避免干净镜与 Pullback 竹林软化）、时空高频沸腾抑制（`ST-HF-CORAL-21D` + 零均值 `RGB3D` 高频沸腾抑制）及区域高频 `CORAL` 修复长链焦外/前景反相。
- **FastStream 兼容注意力锚定**（[`pipeline/midblock_attn_sink.py`](pipeline/midblock_attn_sink.py)、[`pipeline/anchor_sink.py`](pipeline/anchor_sink.py)）：在 `blocks 18–30` 新增融合 CUDA LSE `MidBlock-AttnSink`（仅限口播模式，单步约 `2ms`），`blocks 31–47` `Anchor Sink` 补齐 `H3-FastStream` `optimized_attention_override` 路由与分头角色加权（`head_forcing`）。
- **原生 On-Manifold 音频防劣化**（[`pipeline/root_ref2a.py`](pipeline/root_ref2a.py)、[`pipeline/audio_stabilizer.py`](pipeline/audio_stabilizer.py)、[`pipeline/latent_stitcher.py`](pipeline/latent_stitcher.py)）：
  - 口播模式通过 H3 原生 `minimax_refs`（`kind="audio"`，提取首镜 2.0s 活跃语音，仅占 `160 tokens / 0.54%` 序列长度）注入干净根音色，规避 32D BigVGAN 潜空间改写带来的沙哑与金属声；
  - 升级停顿降噪为平滑 Studio 宽带下扩（最大 `-5.7 dB`）+ 温和 `>8.5kHz` 柔化，并在 `decode_audio_chunked` 已有 Halo 重叠区加入 `2ms`（64 样本）升余弦微交叉淡化。
- **One-Take 双重几何门控修复**（[`pipeline/one_take.py`](pipeline/one_take.py)、[`nodes.py`](nodes.py)）：新增第 2 镜 `root_interior_framing_score` 解决 `framing == 1.0` 恒成立误触室内 `Ref2V[5:12]` 的问题，并补齐 `drift > 0.35 & framing < 0.85` 场景漂移门控，减少跨场景构图巧合误触 `ClosedLoop21D/RootPhoto`。
- **实测数据**（同种子/同提示词对比）：
  - **50 秒 10 镜黄蓉口播**（对比 `v2.8.0`）：`21D 超限` `17.21% → 15.91%`、`corrD` `0.1041 → 0.0731`、`tdR` `1.070 → 1.032`、`f/bg` `1.548 → 1.648`、人声 `HNR` `6.36 → 7.04 dB`、底噪 `nf10` `0.00183 → 0.00096`（`-47.5%`）、削波 `c99 = 0`、9 处接缝未见爆音；
  - **3 分钟劣化尾段（`S33 → S36`）因果 A/B**（`Ref2A` 对比无 `Ref2A`）：`S35–S36` 3–8kHz 金属杂声 `Buz3-8k` `-52.4%`（`0.0144 → 0.0069`）、沙哑度 `SF1-5k` `-14.8%`、`HNR +0.51 dB`（`S36` 达 `8.46 dB`），MFCC 滑窗互相关 `0.86–0.96`，未见首镜词回声；
  - **Pullback 安全性（`S5`）**：`stdR=0.996`、`lap_center=141.9`，未见偏色或软化。

### v2.8.3 · One-Take 动态场景锚点滚转（Rolling Scene Anchor）

- **新增 [`pipeline/rolling_scene_anchor.py`](pipeline/rolling_scene_anchor.py) 并默认接入 `One-Take (智能刷新)`**（[`nodes.py`](nodes.py)）：连续 2 段离开旧场景（`framing < 0.65`）、相邻帧停稳（`adj_framing >= 0.85`）且清晰度达标（`>= 0.70×` 旧锚点）时，自动将新场景稳定段晋升为局部 `scene_root`，挂载零额外 Token 的 `RefreshV2 + Uni21D + ClosedLoop21D + RootPhoto` 四层保护（不重复挂 `Ref2V-Latent`）。
- **新增 `same_scene_verified` 参数**（[`pipeline/closed_loop_21d_anchor.py`](pipeline/closed_loop_21d_anchor.py)、[`pipeline/root_photo_anchor.py`](pipeline/root_photo_anchor.py)、[`pipeline/uni21d_spectral_anchor.py`](pipeline/uni21d_spectral_anchor.py)）：默认 `False`（零影响现有模式），仅在滚转后 `framing >= 0.90` 已确认同场景时保持保护全开，防止累积漂移超过 `0.38` 后提前关断。
- **单样本实测**（`896×576` 红走廊走入绿竹林停稳连拍 `S5–S8`，对比 `v2.8.2`）：`mean_L2` `1.3625 → 0.0496`、`ch16` `+0.9254 → -0.0002`、`21D` `13.86% → 4.66%`、亮度 `Y` 从 `91.07 → 83.47` 变为 `99.58 → 100.17`、`LapCtr` `107.2 → 136.3`，`S7/S8` 耗时 `80.3s → 80.7–80.8s`；口播模式（`Talking Head`）保持原样不变。

### v2.8.2 · One-Take 换景门控、防拉回与跨场景防偏色

- **`One-Take (智能刷新)` 补齐构图/换景门控**（[`nodes.py`](nodes.py)）：复用 `history_scores()`，当 `framing < 0.90` 时自动跳过 `Ref2V-Latent` 与 `Uni21D`（减少长镜头推进被拉回起点的情况，并降低多余视频 Token 算力开销）；当 `framing < 0.65` 时进一步跳过 `ClosedLoop21D` 与 `RootPhoto`（避免跨场景拉色与干扰，`0.65–0.90` 的轻微转头/摇镜仍保留零开销防劣化保护）。
- **修复跨场景紫红偏色与 `16×16 / 32×32` 解码块放大**（[`pipeline/root_photo_anchor.py`](pipeline/root_photo_anchor.py)）：补齐 21D 换景衰减（`0.18 → 0.38`）、RGB 三通道同向偏移约束及 `chroma_gap` 衰减（`0.06 → 0.12`），抑制平均亮度相近但主色相反的场景（如红走廊切入绿竹林）出现单通道拉偏；在 3 分钟口播基准（35/35 段）上未见退化。
- **采样内 `Uni21D` 补齐 21D 换景衰减**（[`pipeline/uni21d_spectral_anchor.py`](pipeline/uni21d_spectral_anchor.py)）：`mean_d_rms` 在 `0.18 → 0.38` 间线性衰减至 0，避免跨场景被拉回首段 21D 均值与频谱。

### v2.8.1 · 连续导入与切镜串联

- 在关系树虚线卡片右上角点击「导入」，可接在当前镜头后，也可从新片头独立入库。多选文件按文件名自然排序，每个文件生成一个镜头。
- 默认保留完整区间。双击镜头查看相邻镜头借帧和尾部补帧，预览、遮罩重绘和导出只使用正片区间。
- 从橙色箭头拖到同尺寸镜头建立切镜关系。将黄色虚线或「✂️ 切镜」标签拖到空白处即可断开，按 Esc 取消。
- 包含 RoPE 位置编码布局缓存修复。

### v2.8.0 · 闭环 21D 锚定、默认 One-Take、轻量模式防劣化与口播音频修复

- 新增 [`pipeline/closed_loop_21d_anchor.py`](pipeline/closed_loop_21d_anchor.py)（`OUTER_SAMPLE` 包装器，`+0.0s`）：在严格正交 21D 子空间（`P21 = I - U_rgb @ U_rgb.T`）执行相位对齐均值收缩、单边小特征值协方差上限与三频段空间频谱锚定，配合 4 步余弦接缝渐变与双构图变化保护（大拉远自动旁路），前缀比特级不变。
- [`pipeline/root_photo_anchor.py`](pipeline/root_photo_anchor.py) 默认调整为 `strength=1.0, ramp_steps=4`（`Fixed Shot Keystone` 保持 `0.75, ramp=10`）；同步整合采样内 `Uni21D` 频谱锚定（[`pipeline/uni21d_spectral_anchor.py`](pipeline/uni21d_spectral_anchor.py)）与口播多关键帧 `Ref2V-MultiKey`。
- 新建续写配置节点默认切换为 `One-Take`（旧工作流保持原设置）；`Off (Default)` 升级为 Light Guard，无外部 `ref_video` 且 `spectral_clamp_strength <= 0` 时默认启用闭环 21D + `3D-RGB (1.0, ramp=4)`。
- 修复口播音频开头/尾部稳定性：`Talking Head` 与 `One-Take` 在 `Auto` 音频模式（无外部 `ref_audio`）下尊重 `audio_feather_ticks=0`；[`pipeline/refresh_v2.py`](pipeline/refresh_v2.py) 新增 `select_quiet_window` 在首段默认尾部人声较响时改选更安静的 phase-0 窗口。数据见[防劣化实测](#anti-degradation)与[完整对照报告](docs/REF2V_LATENT_REFRESH_CN.md#35-v273--v280-闭环-21d-锚定与-50-秒五方对照)。
- 双端重生成（`bridge`）仅限桥接分支的三项修复（零影响正常前向续写）：[`pipeline/anchor_sink.py`](pipeline/anchor_sink.py) 修复 `is_bridge` 下 `p_idx` 相位偏移 `bridge_keep_steps % 5` 导致的周期闪烁；[`pipeline/latent_stitcher.py`](pipeline/latent_stitcher.py) 将 `load_bridge_context` 右端锁定上限从 `22f` 对齐至 `39f`；[`nodes.py`](nodes.py) 为桥接分支补接 `[Bridge Ref2V-Latent]`。

### v2.7.2 · 纯 3D-RGB 光度根锚定（防渐进变暗）

- 新增 [`pipeline/root_photo_anchor.py`](pipeline/root_photo_anchor.py)：仅在实测 `minimax_h3_video_vae_fp16` 的 3D 线性 RGB 子空间内按相位对齐场景首段低频亮度与对比度，内置同号高光保护、大亮度差衰减（`0.35 → 0.60`）与 10 步余弦平滑过渡。[实现与三方对照](docs/REF2V_LATENT_REFRESH_CN.md#34-v272-纯-3d-rgb-光度根锚定防渐进变暗)

### v2.7.1 · One-Take 智能刷新、Ref2V-Latent 与全局音画对齐

- 新增 `One-Take` 门控刷新预设，以及除 `Off (Default)` 外全模式接入的 `Ref2V-Latent` 非时间轴首段潜变量参考。[实现与实测](docs/REF2V_LATENT_REFRESH_CN.md)
- 新增全局精确 Audio Tick 网格与亚 tick 音频 RoPE 补偿（`-1/3 / 0 / +1/3` 偏移）；旧存档导出时自动启用分段微重采样兜底。

### v2.7.0 · 口播模式与自适应历史刷新

- 新增 `Talking Head` 预设与独立实验节点 `MiniMax H3 Refresh V2`；Auto 读取实际采样调度和重叠长度，Euler 支持预测稳定性纠偏。[技术说明与实测](docs/REFRESH_V2_CN.md)

<details>
<summary>查看早期版本（v2.6.0 – v2.2.0）</summary>

- **v2.6.0**：新增[遮罩重绘（实验）](#mask-edit)与 SAM 3.1 示例工作流 [`examples/MiniMaxH3_Mask_Edit_SAM31.json`](examples/MiniMaxH3_Mask_Edit_SAM31.json)。
- **v2.5.2**：视频导入支持自动居中裁切（裁切损失 ≤ 10% 不留黑边）；升级桥接/闭环末端校准；根锚定跨周期线性插值降低 17 帧轻闪；含外部 `ref_video` 时 `Deep Sink` 自动跳过静态 FL2VA 注入。
- **v2.5.1**：按实测 `minimax_h3_video_vae_fp16` 修正 RGB 通道权重；右端锁上下文上限提升至 39 帧并补齐闭环 Halo 解码；`spectral_clamp_strength` 默认设为 `0.0`。
- **v2.5.0**：新增[外部视频导入为镜头](#import-video)（IN/OUT 选区、24 fps 网格对齐与自动分辨率匹配）。
- **v2.4.0**：新增[指定尾部上下文](#tail-context)（首尾闭环循环、跨支线桥接、尾锁新片头与中段截断直连）。
- **v2.3.1**：支持片段原地改名、详情窗左右分栏、提示词直复制与切镜串联顺序调整/重置。
- **v2.3.0**：支持通过 `clip_bin_config.json` 或 `MINIMAX_CLIP_BIN_DIR` 自定义媒体库根目录，收紧本地路径校验。
- **v2.2.0**：新增[双端重生成](#two-sided-retake)，允许重拍中段镜头并保留原版、接回同一后续镜头。

</details>

---

<a id="acknowledgements"></a>

## 致谢与许可证

特别感谢以下贡献者与开源项目的启发和参考：

- [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) — 在 [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 中精准指出分段 VAE 解码接缝与冗余模块问题，并提出**多窗口 Latent 拼接后单次连续解码**的核心优化思路
- [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)（H3 时空周期网格对齐与 5/3 音画比例）
- [Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite)（Native Masked AV 原生双流遮罩思路）
- [sfumato-ai/tela](https://github.com/sfumato-ai/tela)（多窗口连续解码与 BigVGAN 分块 Halo 音频解码参考）
- [ComfyUI-NKD-Basic-Tools](https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools)（AV Latent 遮罩封装与局部裁剪回贴重绘思路及 `NKDAVLatent` 音轨兼容参考）

本项目基于 [MIT 许可证](LICENSE) 开源。
