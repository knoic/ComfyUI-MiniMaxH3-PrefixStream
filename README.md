<div align="center">

# ComfyUI-MiniMaxH3-PrefixStream

**MiniMax H3 音画同步长视频续写与故事板工作台**

基于 Native Masked AV 逐段续写音视频；通过 Latent 连续解码与多层级防劣化锚定抑制长链变暗、纹理漂移和声音杂音，并在 2D Canvas 故事板中完成分叉、重拍、闭环与遮罩重绘。

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.10.0-blue.svg)](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/tag/v2.10.0)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-green.svg)]()
[![Model](https://img.shields.io/badge/model-MiniMax--H3-orange.svg)]()

[English](README_EN.md) · [节点指南](docs/USER_GUIDE_CN.md) · [提示词指南](docs/PROMPT_GUIDE_CN.md) · [防劣化架构与实测](docs/ANTI_DEGRADATION_V210_CN.md) · [更新日志](CHANGELOG.md)

[效果演示](#demo) · [快速开始](#installation) · [续写预设](#presets) · [二采高清](#two-pass) · [故事板与编辑](#storyboard) · [文档与更新](#docs) · [致谢](#acknowledgements)

![PrefixStream 工作流总览：生成首个镜头、逐段续写、分叉并导出](assets/readme/overview-zh.gif)

*动图展示真实插件界面，帆船动画与生成导出过程为演示模拟。[查看实际导出视频](#demo)*

</div>

---

<a id="demo"></a><a id="anti-degradation"></a>

## 效果演示

### 50 秒 10 段有声口播（v2.9.0）

https://github.com/user-attachments/assets/c8e98a86-edb9-492b-bb87-0dc872cac9cd

同一首段连续续写 **10 段（50 秒 / 1,200 帧）**，31s 摇头 / 36s 抬手 / 41s 跨段托腮 / 46s 转身回望，全程 `prefix_max_err = 0.0`。同首段 / 同提示词 / 同种子演进对照（Shots 2–10 均值）：

| 版本 | 21D 纹理异常 ↓ | 亮度 `Y`（首段 140.72） | 通道偏移 `ch16` →0 | 人声清晰度 `HNR` ↑ | 停顿底噪 `nf10` ↓ | 削波 `c99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.7.0` | 22.03% | 132.90 | +0.2017 | — | — | — |
| `v2.8.0` | 17.21% | 140.22 | +0.0061 | 6.36 dB | 0.00183 | 0 |
| **`v2.9.0`** | **15.91%** | **139.91** | **+0.0003** | **7.04 dB** | **0.00096** | **0** |

在 **v2.10.0** 中，同首段/同提示词/同种子 50 秒口播（`Prod_v210r2_TH50`）进一步将 `corrD` 从 `0.0731` 降至 `0.0701`、`mean_L2` 从 `0.0473` 降至 `0.0465`、`seam_lat` 从 `1.0143` 收敛至 `1.0107`、`HNR` 升至 `7.28 dB`、`nf10` 降至 `0.00074`（`-22.9%`）、静音高频啸叫 `qTonHi` 下降 `95.0%`（`179.3 → 8.9`）；61.1 秒 12 镜 Steadicam 一镜到底（`Prod_v210r2_OneTake_60s`）`S2–S12` 均值 `LapPx` 从 `157.9` 升至 `179.6`（`+13.7%`；`S08 +48.0%`、`S10 +53.8%`）、完整导出 `qTonHi` 下降 `95.2%`（`449.6 → 21.8`）、说话镜均值 `qTonHi` 下降 `91.3%`（`2219.9 → 192.3`）。完整架构与实测见 [v2.10.0 防劣化架构与实测](docs/ANTI_DEGRADATION_V210_CN.md) 与 [v2.9.0 基准报告](docs/ANTI_DEGRADATION_V29_CN.md)。

<details>
<summary>展开更多演示：3 分钟 36 段关键帧时间轴与故事板树谱</summary>

#### 3 分钟 36 段有声口播（v2.8.0 原版）

![黄蓉 3 分钟 36 段关键帧时间轴（Shot 01–36）](assets/ref2v/talk3min-v28-timeline.jpg)

同一首段连续续写 **36 段（3 分钟 / 4,320 帧）**。[下载 3 分钟原片（MP4，90.5 MiB）](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/download/v2.8.0/HuangRong_3min.mp4) · [查看 36 段报告与提示词](docs/TALK3MIN_V28_CN.md)

![MiniMax H3 2D Canvas 故事板树谱](assets/readme/storyboard-tree-zh.jpg)

</details>

---

<a id="installation"></a><a id="-安装与验证"></a>

## 快速开始

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git
cd ComfyUI-MiniMaxH3-PrefixStream
pip install -r requirements.txt
```

重启 ComfyUI 后，直接将下方任一示例工作流拖入画布即可使用：

| 示例工作流 | 用途 |
| :--- | :--- |
| [`MiniMaxH3_PrefixStream_v1.0.json`](examples/MiniMaxH3_PrefixStream_v1.0.json) | 完整续写 + 一键连续导出（推荐） |
| [`MiniMaxH3_PrefixStream_TwoPass.json`](examples/MiniMaxH3_PrefixStream_TwoPass.json) | 二采模式 1（默认推荐）：完整一采 `1→0` + 超分重加噪二采，自动落库干净一采，支持 3 阶段切换 |
| [`MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json`](examples/MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json) | 二采模式 2（LBH / Spark-H3）：8 步 `SplitSigmas(4)` 取 `denoised_output` 超分 + `ManualSigmas (0.9035→0.0)` 联合精修 |
| [`MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json`](examples/MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json) | 二采模式 3（连续切分 / Warmup 换模）：`SplitSigmas` + `DisableNoise` 同分 `1.0×` 续跑，支持 `pass2_model` 换模 |
| [`MiniMaxH3_Mask_Edit_SAM31.json`](examples/MiniMaxH3_Mask_Edit_SAM31.json) | SAM 3.1 遮罩局部重绘 + 自动切回续写 |
| [`MiniMaxH3_LatentChain_ContinuousDecode.json`](examples/MiniMaxH3_LatentChain_ContinuousDecode.json) | 独立全量导出（不加载 DiT） |

![生成与仅导出两条流程](assets/readme/workflow-zh.svg)

![六个核心节点的输入和输出](assets/readme/core-nodes-zh.svg)

详细接线与端口说明见 [节点与操作指南](docs/USER_GUIDE_CN.md#核心节点与接线)。

<details>
<summary>核心节点清单、自定义媒体库目录与本地测试</summary>

| 节点 | 分类 | 用途 |
| :--- | :--- | :--- |
| **`MiniMax H3 Continuation Config`** | `MiniMaxH3/PrefixStream` | 选择续写预设与重叠帧数 |
| **`MiniMax H3 Continuation Applier`** | `MiniMaxH3/PrefixStream` | 注入上一段上下文与防劣化锚点 |
| **`MiniMax H3 Second Pass (Upscale & Refine)`** | `MiniMaxH3/PrefixStream` | 衔接一采与二采，自动回填高清前缀并按状态锁音频 |
| **`MiniMax H3 Context AV VAE Decode`** | `MiniMaxH3/PrefixStream` | 实时预览本次新增画面与声音 |
| **`MiniMax H3 Clip Bin Tree Picker`** | `MiniMaxH3/ClipBin` | 管理故事板、导入视频、选定续写/导出路线 |
| **`MiniMax H3 Clip Bin Saver (PrefixStream)`** | `MiniMaxH3/ClipBin` | 保存生成片段到项目媒体库 |
| **`MiniMax H3 Clip Bin Lineage Decode`** | `MiniMaxH3/ClipBin` | 沿选定路线连续解码并输出成片 |

- **自定义媒体库目录**：默认保存在 `Output/minimax_h3_bins`。编辑根目录 [`clip_bin_config.json`](clip_bin_config.json) 中的 `clip_bin_dir`（支持完整路径或相对路径，或设置环境变量 `MINIMAX_CLIP_BIN_DIR`）即可切换。
- **本地单元测试**：
  ```bash
  python -m unittest discover -s tests -p "test_*.py" -v
  node tests/test_clip_bin_frontend.cjs
  node tests/test_continuation_ui.mjs
  ```

</details>

---

<a id="presets"></a><a id="architecture"></a>

## 续写预设怎么选

在 **`MiniMax H3 Continuation Config`** 中按镜头类型选择预设，其余防劣化模块会自动协同（界面随 ComfyUI 自动切换中/英文）：

| 预设 | 适用场景 | 特点与开销 |
| :--- | :--- | :--- |
| **One-Take（一镜到底，默认）** | 运镜、多场景长镜、带参考图续写 | 自动检测构图与场景变化：稳镜启用保护、大幅运镜自动避让、进入新场景停稳后自动切换局部锚点，降低拉回旧景与跨景偏色风险 |
| **Talking Head（口播模式）** | 单人近景讲话（建议重叠 39 帧） | 启用全套音画锚定（含原生首镜根音色与中层注意力锚定），兼顾面部纹理、亮度、口型稳定与长链人声清晰度 |
| **No-Ref 60s+（Deep Sink）** | 无参考图纯文生视频长链 | 使用恒定相对位置锚定与正交闭环防漂移，适合无外部 `ref_img` / `ref_video` 的长链续写 |
| **Off（轻量模式）** | 保留纯父段历史、追求最低显存开销 | 仅保留 `+0.0s` 正交闭环与曝光保护，不增加视频/音频参考 Token |

> 四层管线原理、门控阈值与自动跳过条件见 [防劣化架构与实测总览](docs/ANTI_DEGRADATION_V29_CN.md)。

---

<a id="storyboard"></a>

## 故事板与编辑功能

2D Canvas 故事板支持关系树 / 卡片流切换、中段截断分叉、切镜新场景、片段原地改名与仅导出成片。

<a id="two-pass"></a>

### 二采高清精修与一键补二采

完整支持 MiniMax H3 主流的 **3 种二采调度**以及故事板 **叠卡翻转 / 卷帘对比 / 卡片角标一键「↑ 补2采」**。

![MiniMax H3 二采三种模式、双文件隔离续写、叠卡对比与一键补二采演示](assets/readme/two-pass-zh.gif)

| 模式 | 示例工作流 | Sigma 路径 | 音频与落库 |
| :--- | :--- | :--- | :--- |
| **模式 1 · 完整一采 + 超分精修（推荐）** | [`TwoPass.json`](examples/MiniMaxH3_PrefixStream_TwoPass.json) | `1→0` 出干净 `x0` → 超分 → 重加噪 `0.x→0` | 自动落库干净一采；`Auto` 锁一采音专注提锐 |
| **模式 2 · 截断 `x0` 极速超分（LBH / Spark-H3）** | [`TwoPass_TruncatedX0.json`](examples/MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json) | `SplitSigmas(4)` 取 `denoised_output` → 超分 → `0.9035→0` | 跳过半成品落库；收尾存 HD 并派生收敛低清 |
| **模式 3 · 连续切分换模（SplitWarmup）** | [`TwoPass_SplitWarmup.json`](examples/MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json) | `SplitSigmas` `1→0.x` → `DisableNoise` `0.x→0`（`1.0×`） | 支持 `pass2_model` 换模；自动防拆防解码噪点 |

- **磁盘双文件隔离 & 无损续写**：`latent.safetensors` 严格只存一采低清，`pass2_latent.safetensors` 独立存二采高清；续写段自动复用父段一采低清并**原样回填父段高清前缀**（`prefix_max_err = 0.0`），双端口（`Latent` 槽位 0 / `二采 Latent` 槽位 7·8）完全兼容三方节点。
- **卡片快捷交互**：`2采 HD` 叠卡点击 `⇄` 或露边一键翻转底卡、详情页支持按需解码一采并卷帘/并排对比；**任意仅 `1采` 卡片悬停右上角即变为青绿色「↑ 补2采」按钮，单击直接锁定补跑二采（免去切换左栏，再次点击取消）**。

<a id="mask-edit"></a>

### 遮罩重绘（实验）

已有续写工作流和遮罩流程时，只需新增两根线：**树谱 `video_frames` → 遮罩节点 `images`**、**遮罩输出 `MASK` → 续写应用器 `mask`**。选中镜头切到 **遮罩重绘**、改写提示词运行，完成后切回 **自动续写** 即可继续。

![两根新增连线、局部换帆及切回自动续写的操作演示](assets/readme/mask-edit-zh.gif)

[两根线接法图](assets/readme/mask-wiring-zh.png) · [SAM 3.1 示例工作流](examples/MiniMaxH3_Mask_Edit_SAM31.json)

<details>
<summary>展开 SAM 3.1 完整接线步骤</summary>

1. 将故事板树谱的 `video_frames` 接到 **Run SAM3 Video Track → `images`**，树谱 `latent` 接到续写应用器 `context_latent`。
2. 用 **Load Checkpoint** 加载 SAM 3.1，经 `Run SAM3 Video Track` → `SAM3 Track to Mask`，将输出 `masks` 接到续写应用器 `mask`（白色重绘、黑色保留）。
3. 保持 **Native Masked AV** 与原采样器接线，将采样器 `output` 同时连到 `Context AV VAE Decode` 与 `Clip Bin Saver`；局部裁剪重绘会自动回贴完整画幅。

</details>

<a id="tail-context"></a>

### 指定尾部上下文（无缝循环 / 跨支线桥接）

将右侧端口拖向任意镜头片头（或在侧边栏选择目标），即可在单次 **Native Masked AV** 采样中锁定片尾，完成**首尾闭环循环**、**跨支线桥接**或**尾锁开场**。

- 同场景回环可启用 `Seamless Loop`（单次原生 K-steering + 可选环缝双端重绘节点 `MiniMaxClipBinLoopRefineDecode`）；全仓库注意力钩子已统一通过 `optimized_attention_override` 兼容 Comfy Kitchen（含 `.container_function` 预量化释放）、SageAttention、Sol-Attn、H3-FastStream、FlashAttention 与 PyTorch SDPA（详参 [ATTENTION_COMPAT_CN.md](docs/ATTENTION_COMPAT_CN.md)）。

![指定尾部上下文操作演示](assets/readme/tail-context-zh.gif)

<a id="import-video"></a>

### 导入外部视频为镜头

在树谱虚线卡片右上角点击 **「导入」**（需连接视频/音频 VAE 与本地 `ffmpeg/ffprobe`）：支持 **IN / OUT** 区间截取、多文件按文件名自然排序批量入库、拖拽橙色箭头串联/断开切镜关系，并默认保留完整正片区间自动对齐 H3 帧网格。

![导入视频并选择区间操作演示](assets/readme/import-video-zh.gif)

<a id="two-sided-retake"></a>

### 中段分叉与双端重生成

悬停任意中间镜头点击 **「重生成」**，新版会同时锁定前段片尾与后段片头无缝接回后续镜头，原版完整保留并可在树谱中一键切换导出路线；也可从片段中段任意位置裁剪分叉，详参 [节点与操作指南](docs/USER_GUIDE_CN.md#重拍中间一段)。

![双端重生成示意](assets/readme/two-sided-retake.png)

---

<a id="docs"></a><a id="changelog"></a>

## 文档与更新

### 最新版本（v2.10.0）

- **精确索引 Split-Anchor Joint-AV 注意力**：修复 `TokenRefiner` 引起的 `block_index +2` 偏移，分离同景 `Ref2V`（`dc_retain=1.0`）与外部 `char_sheet`（`dc_retain=0.0`），并接入分头尾段衰减、正文流形内 `V_tail → V_ref2v` 清洗及原生 `Ref2A` 注意力增强。
- **v7 全轨迹流形闭环 + 双通道保中位数静音啸叫陷波**：`steps 1–5` 去重上界收缩仅做反坍缩托底，全链路改用精确伪逆 `pinv(F)`（`dY` 泄漏 `< 5e-10`）；新增 `45ms` 包络 `>800 Hz` 稳态陷波（`-33.6 ~ -34.5 dB`）与极强漂移载波钳位（语音内区与纯白噪声静音段误差 `0.0`）。
- **One-Take 场景无关守护与二级滑行锚点**：新增无钳位中位特征值尺度不变 HF-21D + 二阶差分沸腾守护、中后层外观块（`22,26,30,31..47`）`char_sheet` 纯 AC 身份增强、语音门控 1.5s 原生 `Ref2A` 与二级滑行环境锚点。完整历史见 [`CHANGELOG.md`](CHANGELOG.md) 与 [GitHub Releases](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases)。

### 文档索引

| 文档 | 中文 | English | 内容 |
| :--- | :---: | :---: | :--- |
| 节点与操作指南 | [USER_GUIDE_CN.md](docs/USER_GUIDE_CN.md) | [USER_GUIDE_EN.md](docs/USER_GUIDE_EN.md) | 续写、预设、导入、重拍、导出与完整接线 |
| 接续提示词指南 | [PROMPT_GUIDE_CN.md](docs/PROMPT_GUIDE_CN.md) | [PROMPT_GUIDE_EN.md](docs/PROMPT_GUIDE_EN.md) | 时间轴偏移、台词预算、跨段/桥接/循环范例 |
| 防劣化架构与实测（v2.10.0） | [ANTI_DEGRADATION_V210_CN.md](docs/ANTI_DEGRADATION_V210_CN.md) | [ANTI_DEGRADATION_V210_EN.md](docs/ANTI_DEGRADATION_V210_EN.md) | Split-Anchor、v7 闭环、啸叫陷波、One-Take 61s 与理论验证 |
| 注意力后端兼容与实测 | [ATTENTION_COMPAT_CN.md](docs/ATTENTION_COMPAT_CN.md) | [ATTENTION_COMPAT_EN.md](docs/ATTENTION_COMPAT_EN.md) | Comfy Kitchen、Sage、Sol-Attn、FastStream 兼容与 FlashAttn2 LSE 加速 |
| 防劣化架构与实测（v2.9.0） | [ANTI_DEGRADATION_V29_CN.md](docs/ANTI_DEGRADATION_V29_CN.md) | [ANTI_DEGRADATION_V29_EN.md](docs/ANTI_DEGRADATION_V29_EN.md) | 四层管线、预设策略、50s / 3min 尾段与滚转实测 |
| 3 分钟 36 段实测报告 | [TALK3MIN_V28_CN.md](docs/TALK3MIN_V28_CN.md) | [TALK3MIN_V28_EN.md](docs/TALK3MIN_V28_EN.md) | 分时段稳定性、36 段全部提示词与重生成修复 |
| Ref2V-Latent 与闭环 21D | [REF2V_LATENT_REFRESH_CN.md](docs/REF2V_LATENT_REFRESH_CN.md) | [REF2V_LATENT_REFRESH_EN.md](docs/REF2V_LATENT_REFRESH_EN.md) | 早期消融与五方对照详情 |
| 劣化分析与 Refresh V2 | [DEGRADATION_ANALYSIS_CN.md](docs/DEGRADATION_ANALYSIS_CN.md) | [DEGRADATION_ANALYSIS_EN.md](docs/DEGRADATION_ANALYSIS_EN.md) | 连续解码与反馈漂移排查总览（另见 [Refresh V2](docs/REFRESH_V2_CN.md)） |

<details>
<summary>展开早期研究档案（7 份中英双语实验记录）</summary>

- [10+2 首段历史替换原型](docs/ROOT_HISTORY_REFRESH_CN.md)（[EN](docs/ROOT_HISTORY_REFRESH_EN.md)）
- [交接尾段历史纹理控制提案](docs/ADAPTIVE_CONTINUATION_CN.md)（[EN](docs/ADAPTIVE_CONTINUATION_EN.md)）
- [真实 H3 权重单步传播实验](docs/H3_PROPAGATION_STUDY_CN.md)（[EN](docs/H3_PROPAGATION_STUDY_EN.md)）
- [运动与外观双路径原型](docs/DUAL_PATH_CN.md)（[EN](docs/DUAL_PATH_EN.md)）
- [顺序续写与父段去噪轨迹](docs/SEQUENTIAL_HISTORY_CN.md)（[EN](docs/SEQUENTIAL_HISTORY_EN.md)）
- [VAE 往返均值校正与回测](docs/H3_CYCLE_STUDY_CN.md)（[EN](docs/H3_CYCLE_STUDY_EN.md)）
- [H3 长视频论文复核与协方差回放](docs/H3_PAPERS_TAIL_PC_CN.md)（[EN](docs/H3_PAPERS_TAIL_PC_EN.md)）

</details>

---

<a id="acknowledgements"></a>

## 致谢与许可证

感谢以下贡献者与开源项目的启发和参考：

- [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) — 在 [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 中指出分段 VAE 接缝问题并提出多窗口 Latent 拼接后单次连续解码的思路
- [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)（H3 时空周期网格对齐与 5/3 音画比例）
- [Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite)（Native Masked AV 双流遮罩思路）
- [sfumato-ai/tela](https://github.com/sfumato-ai/tela)（多窗口连续解码与 BigVGAN 分块 Halo 音频解码参考）
- [ComfyUI-NKD-Basic-Tools](https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools)（AV Latent 遮罩封装、局部裁剪重绘与 `NKDAVLatent` 音轨兼容参考）

本项目基于 [MIT 许可证](LICENSE) 开源。
