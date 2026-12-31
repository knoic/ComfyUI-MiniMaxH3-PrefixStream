<div align="center">

# ComfyUI-MiniMaxH3-PrefixStream

**在 ComfyUI 里，把 MiniMax H3 的有声短片接成长片。**

音画同步续写，用分镜故事板管理分支、重拍与闭环。长链防劣化同时保护画面纹理、亮度和人声。

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.11.0-blue.svg)](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/tag/v2.11.0)

[v2.11.0 新功能](#whats-new) · [长链防劣化](#anti-degradation) · [实际成片](#demo) · [快速开始](#installation) · [English](README_EN.md)

![在 PrefixStream 故事板生成首段、接拍、分叉并导出选定路线](assets/readme/overview-zh.gif)

*故事板操作演示，帆船片段和进度为模拟。*

</div>

---

<a id="whats-new"></a>

## v2.11.0 版本亮点

- **无缝循环升级。** 同场景首尾回环支持单次采样引导，可用 `MiniMaxLoopTakeSelector` 从多个候选中择优，再用 `MiniMaxClipBinLoopRefineDecode` 精修环缝两侧。导出时也会处理回环处的音频衔接。[闭环与桥接操作](#tail-context)
- **注意力后端兼容与加速。** 支持 Comfy Kitchen INT8、SageAttention / SageAttention3、Sol-Attn、H3-FastStream 等后端。RTX 4080 上的两项 FlashAttention2 LSE 内核基准提速 **1.69×–1.73×**。[后端矩阵与测试条件](docs/ATTENTION_COMPAT_CN.md)
- **时间轴预览与导出。** 修复拖动进度时卡死的问题，MP4 导出改为原子写入，并补齐 Windows 磁盘流式导出的 FFmpeg 回退。[完整更新日志](CHANGELOG.md) · [发布页](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases)

![在故事板上指定尾部上下文，连接首尾或跨分支桥接](assets/readme/tail-context-zh.gif)

*在故事板上连到目标片头，就能为回环或桥接指定尾部上下文。*

---

<a id="anti-degradation"></a>

## 长链防劣化

Native Masked AV 用上一段的音视频潜变量续写。随着段数增加，**口播模式**会用首镜音色和画面参考抑制人声、亮度与纹理漂移，**一镜到底模式**则在运镜和换景时调整锚定，降低画面被拉回旧景的风险。成片导出时，先拼接所选路线的音视频潜变量，再用 VAE 连续解码，减少逐段解码带来的接缝。[续写预设](#presets)

**同种子、同提示词实测，v2.9.0 → v2.10.0**

| 测试 | 画面 | 声音 |
| :--- | :--- | :--- |
| **50 秒口播 · 10 段** | 平均亮度 `Y` 为 **139.94**（首段 **140.72**） | 停顿啸叫指标 `qTonHi` 从 **179.3 → 8.9（−95.0%）** |
| **61.1 秒一镜到底 · 12 段** | 第 2–12 段平均锐度指标 `LapPx` 从 **157.9 → 179.6（+13.7%）** | 全片啸叫指标 `qTonHi` 从 **449.6 → 21.8（−95.2%）** |

v2.11.0 沿用这套防劣化管线，并通过 H3-FastStream 完成 **51.21 秒、10 段**口播回归，最大前缀误差为 **0.0**。[防劣化架构与实测](docs/ANTI_DEGRADATION_V210_CN.md) · [v2.11.0 回归记录](CHANGELOG.md)

<a id="demo"></a>

### 实际成片

#### 50 秒有声口播 · 10 段（v2.9.0）

https://github.com/user-attachments/assets/c8e98a86-edb9-492b-bb87-0dc872cac9cd

从同一个片头接成 **10 段、1,200 帧**。播放到 **41 秒**，可以看人物如何跨段接上托腮动作，同时听台词怎样衔接。[v2.9.0 基准报告](docs/ANTI_DEGRADATION_V29_CN.md)

<details>
<summary>3 分钟有声口播 · 36 段的关键帧时间轴（v2.8.0）</summary>

![3 分钟有声口播的 36 段关键帧时间轴](assets/ref2v/talk3min-v28-timeline.jpg)

全片 **4,320 帧**，从首段连续接出其余 35 段。报告收录每段的提示词，以及第 18 段动作跳变的双端重拍实验。[下载原片（MP4，90.5 MiB）](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/download/v2.8.0/HuangRong_3min.mp4) · [完整案例](docs/TALK3MIN_V28_CN.md)

</details>

<details>
<summary>展开历史实测数据（v2.7.0 → v2.10.0）</summary>

#### 50 秒口播历史量化演进（Shots 2–10 均值，同首段 / 同提示词 / 同种子）

v2.9.0 样片的全链前缀误差为 `prefix_max_err = 0.0`。

| 版本 | 21D 纹理异常 ↓ | 亮度 `Y`（首段 140.72） | 通道偏移 `ch16` →0 | 人声清晰度 `HNR` ↑ | 停顿底噪 `nf10` ↓ | 削波 `c99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.7.0` | 22.03% | 132.90 | +0.2017 | — | — | — |
| `v2.8.0` | 17.21% | 140.22 | +0.0061 | 6.36 dB | 0.00183 | 0 |
| **`v2.9.0`** | **15.91%** | **139.91** | **+0.0003** | **7.04 dB** | **0.00096** | **0** |

在 **v2.10.0** 中，同首段 / 同提示词 / 同种子 50 秒口播（`Prod_v210r2_TH50`）进一步将 `corrD` 从 `0.0731` 降至 `0.0701`、`mean_L2` 从 `0.0473` 降至 `0.0465`、`seam_lat` 从 `1.0143` 收敛至 `1.0107`、`HNR` 升至 `7.28 dB`、`nf10` 降至 `0.00074`（`-22.9%`）、静音高频啸叫 `qTonHi` 下降 `95.0%`（`179.3 → 8.9`）；61.1 秒 12 镜 Steadicam 一镜到底（`Prod_v210r2_OneTake_60s`）`S2–S12` 均值 `LapPx` 从 `157.9` 升至 `179.6`（`+13.7%`；`S08 +48.0%`、`S10 +53.8%`）、完整导出 `qTonHi` 下降 `95.2%`（`449.6 → 21.8`）、说话镜均值 `qTonHi` 下降 `91.3%`（`2219.9 → 192.3`）。

</details>

---

<a id="installation"></a><a id="-安装与验证"></a>

## 快速开始

Windows 和 Linux 均可使用。请用运行 ComfyUI 的 Python 环境安装依赖。

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git
cd ComfyUI-MiniMaxH3-PrefixStream
pip install -r requirements.txt
```

1. 重启 ComfyUI，拖入[完整续写工作流](examples/MiniMaxH3_PrefixStream_v1.0.json)，选好 H3 模型、文本编码器、视频 VAE 和音频 VAE。示例还用到 VideoHelperSuite、KJNodes 和 LayerStyle。
2. 在故事板新建项目，选 **自动续写**，写开场提示词并排队。第一张卡片出现后，选中它，写下一段动作并再次排队。
3. 选中最后一段，确认蓝线经过预期镜头，点击 **仅导出**。[查看完整接线与操作](docs/USER_GUIDE_CN.md#生成第一段)

<details>
<summary>查看其他示例与接线图</summary>

| 示例工作流 | 用途 |
| :--- | :--- |
| [`MiniMaxH3_PrefixStream_TwoPass.json`](examples/MiniMaxH3_PrefixStream_TwoPass.json) | 二采模式 1（默认推荐）：完整一采 `1→0` + 超分重加噪二采，自动落库干净一采，支持 3 阶段切换 |
| [`MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json`](examples/MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json) | 二采模式 2（LBH / Spark-H3）：8 步 `SplitSigmas(4)` 取 `denoised_output` 超分 + `ManualSigmas (0.9035→0.0)` 联合精修 |
| [`MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json`](examples/MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json) | 二采模式 3（连续切分 / Warmup 换模）：`SplitSigmas` + `DisableNoise` 同分 `1.0×` 续跑，支持 `pass2_model` 换模 |
| [`MiniMaxH3_Mask_Edit_SAM31.json`](examples/MiniMaxH3_Mask_Edit_SAM31.json) | SAM 3.1 遮罩局部重绘 + 自动切回续写 |
| [`MiniMaxH3_LatentChain_ContinuousDecode.json`](examples/MiniMaxH3_LatentChain_ContinuousDecode.json) | 独立全量导出（不加载 DiT） |
| [`MiniMaxH3_LongVideo_Slicer_Reassembler_Template.json`](examples/MiniMaxH3_LongVideo_Slicer_Reassembler_Template.json) | 长视频切片与时间轴重组工作流 |

![生成与仅导出两条流程](assets/readme/workflow-zh.svg)

![六个核心节点的输入和输出](assets/readme/core-nodes-zh.svg)

详细接线与端口说明见 [节点与操作指南](docs/USER_GUIDE_CN.md#核心节点与接线)。

</details>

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
| **`MiniMaxClipBinLoopRefineDecode`** | `MiniMaxH3/ClipBin` | 闭环导出并可选执行环缝双端重绘 |
| **`MiniMaxLoopTakeSelector`** | `MiniMaxH3/ClipBin` | 多候选闭环片段环缝质量自动择优 |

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

[中段分叉与重拍](#two-sided-retake) · [二采高清](#two-pass) · [遮罩重绘](#mask-edit) · [循环与桥接](#tail-context) · [导入视频](#import-video)

![PrefixStream 故事板的多条分支，蓝线标出当前导出路线 Shot 2 → Shot 8](assets/readme/storyboard-tree-zh.jpg)

选中一张卡片即可续写。导出时，蓝线标出选定的起点和终点之间经过的镜头。[导出操作](docs/USER_GUIDE_CN.md#导出成片)

<a id="two-sided-retake"></a>

### 从中途分叉，或只重拍中间一段

- **换个走向。** 把「下一段从哪接续」拖到想保留的位置，改写提示词并排队。新分支从该位置接拍，原片仍可选用。[裁剪接续步骤](docs/USER_GUIDE_CN.md#从片段中间裁剪接续)
- **换掉一段。** 悬停中间镜头，点「重生成」，确认两端连到前段片尾和后段片头。保存后可切换原版和新版，导出时按蓝线选用对应版本。[双端重拍步骤](docs/USER_GUIDE_CN.md#重拍中间一段)

![重拍 Shot 9 时，两条虚线分别连到 Shot 8 的片尾和 Shot 10 的片头](assets/readme/two-sided-retake.png)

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

同场景回环可启用 `Seamless Loop`，导出时可选环缝修复。[操作演示](#whats-new) · [闭环模式与节点说明](docs/USER_GUIDE_CN.md#无缝闭环与-v2110-兼容性补充)

<a id="import-video"></a>

### 导入外部视频为镜头

在树谱虚线卡片右上角点击 **「导入」**（需连接视频/音频 VAE 与本地 `ffmpeg/ffprobe`）：支持 **IN / OUT** 区间截取、多文件按文件名自然排序批量入库、拖拽橙色箭头串联/断开切镜关系，并默认保留完整正片区间自动对齐 H3 帧网格。

![导入视频并选择区间操作演示](assets/readme/import-video-zh.gif)

---

<a id="docs"></a>

## 文档与更新

<a id="changelog"></a>

[更新日志](CHANGELOG.md) · [GitHub Releases](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases)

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
