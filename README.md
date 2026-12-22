<div align="center">

# ComfyUI-MiniMaxH3-PrefixStream

**MiniMax H3 长视频续写与媒体库工作台套件**

生成第一个镜头后，逐段续写画面和声音。想试试另一种走向时，可以从镜头中途分叉，保留原来的版本。最后在镜头树中选定路线，连续解码并导出。

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.7.2-blue.svg)](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/tag/v2.7.2)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-green.svg)]()
[![Model](https://img.shields.io/badge/model-MiniMax--H3-orange.svg)]()

[English](README_EN.md) · **[English Node Guide](docs/USER_GUIDE_EN.md)** · **[中文节点指南](docs/USER_GUIDE_CN.md)**

[演示视频](#-演示视频) · [核心功能](#-核心功能) · [遮罩重绘](#mask-edit) · [首尾闭环](#tail-context) · [导入视频](#import-video) · [双端重生成](#two-sided-retake) · [核心节点](#-核心节点) · [安装与验证](#-安装与验证) · [更新日志](#-更新日志)

</div>

## 🎬 演示视频

### 黄蓉讲桃花岛的故事 · 50 秒有声口播

https://github.com/user-attachments/assets/52a7095d-1d66-4232-9cb3-2bd0e4bc36d7

[下载原片（MP4，24.8 MB）](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/download/v2.7.0/HuangRong_50s.mp4) · [查看动作截图](assets/readme/talking-head-50s.jpg)

这条 AI 生成视频从首段开始连续续写，共 10 段。**31 秒**开始摇头，**36 秒**抬手托腮，**41 秒**跨段保持托腮再放下手，**46 秒**转身回望。

**复现设置**　608 × 832，24 fps，DMAD LoRA 0.8，Euler / simple 6+1 步，每窗 158 帧，重叠 39 帧。沿镜头树连续解码后截取前 1,200 帧。[口播设置与适用范围](docs/USER_GUIDE_CN.md#talking-head)

<details>
<summary>工作流动图与往期一镜到底演示</summary>

![生成首个镜头、逐段续写、分叉并导出](assets/readme/overview-zh.gif)

动图展示真实插件界面，帆船的生成和导出过程为模拟。下方为往期导出视频。

https://github.com/user-attachments/assets/6366a7d1-8607-4f9c-bf29-95c7ac4cd92b

![MiniMax H3 2D Canvas 故事板树谱](assets/readme/storyboard-tree-zh.jpg)

</details>

<details>
<summary>v2.7.0 / v2.7.1 / v2.7.2（纯 3D-RGB 光度根锚定）50 秒面部对比</summary>

![50 秒 10 段面部时间轴对比（v2.7.0 vs v2.7.1 vs v2.7.2）](assets/ref2v/talk50-3way-faces.jpg)

同首段、同提示词与同种子对照（第 2 / 4 / 6 / 8 / 10 段中点）。`v2.7.2` 第 2–10 段全局亮度 `Y` 稳定在 `137.47–138.29`（`v2.7.1` 第 10 段降至 `128.83`）。完整指标与接缝对比见 [Ref2V-Latent 与光度根锚定实测](docs/REF2V_LATENT_REFRESH_CN.md)。

</details>

---

## ✨ 核心功能

| ⚡ 长链续写与防劣化 | 🌿 2D Canvas 故事板 |
| :--- | :--- |
| 基于 Native Masked AV 逐段续写音画，除 Off 外各模式会在 `minimax_refs` 末尾追加一小段场景首段视频潜变量（`Ref2V-Latent`）作为非时间轴外观参考，配合光影层权重与 DiT 特征护盾减缓长链劣化。 | 关系树 / 卡片流双视图，支持切镜新场景、中段截断分叉、虚拟占位预览、片段原地改名、双端重生成、指定尾部上下文与遮罩重绘。 |
| **🧩 组合 Latent 连续解码** | **🎛️ Studio 续写配置** |
| 先在 AV Latent 空间拼接，再执行单次连续视频 VAE 解码 + BigVGAN 分块 Halo 音频解码，避免分段解码导致的段首模糊、亮色台阶与音频爆音。 | `MiniMax H3 续写配置` 紧凑卡片：场景预设胶囊 + 重叠帧数选择 + 折叠音画高级抽屉，随 ComfyUI 自动切换简体中文 / English。 |

<a id="mask-edit"></a>

### 🎨 遮罩重绘（实验）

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

### 🔗 指定尾部上下文（首尾接续 / 无缝循环 / 尾锁新片头）

在续写、分叉或生成独立新片头时，可以把即将生成的片段**片尾锁定到媒体库中任意镜头的片头**，在 **Native Masked AV** 模式下一次采样完成双端或尾端衔接：

![指定尾部上下文：跨支线首尾接续、首尾闭环循环与尾部固定新片头操作演示](assets/readme/tail-context-zh.gif)

- **常见用法**：
  1. **无缝循环视频（首尾闭环）**：把右侧端口拖回首段片头，让尾段自然过渡回第一帧，适合**动态壁纸、舞台/直播背景、商品展示或氛围循环短片**（导出单遍循环时 `VHS_VideoCombine` 的 `loop_count` 保持 `0`；闭环导出自动启用首尾 Halo 连续解码）。
  2. **跨支线串联两个满意镜头**：两条支线各有一段满意镜头（如 Shot 201 与 Shot 17）时，从前者连到后者，自动生成中间过渡桥段并跨支线连续导出。
  3. **倒推开场与前传（尾部固定新片头 / 新场景）**：切到 **独立新片头** 或 **切镜新场景**，把右侧端口连到既有镜头片头，在零左端上下文下生成平滑落位到该镜头的开场。
  4. **中段截断直连**：可与「中段截断分叉」叠加，从某段中途剪开并直接桥接到另一段镜头片头。
- **操作方式**：在关系树画布**直接拖线磁吸**（边缘自动滚屏）、点击右侧端口进入**画布点选模式**（`Esc` 取消），或在侧边栏 **「🔗 尾部上下文 (首尾接续)」** 下拉框中选择与取消（关系树 / 卡片流通用）。

<a id="import-video"></a>

### 📥 将已有视频导入为镜头

在 **MiniMax H3 Clip Bin Tree Picker** 中选择外部视频，点击 **确认入库**。插件分块编码画面和声音，保存为**一个镜头**并自动选中，随后即可直接续写、分叉或闭环接回。

![在镜头树左侧栏导入视频，拖动 IN 选择片段，入库后双击镜头查看分辨率](assets/readme/import-video-zh.gif)

*动图使用示例项目演示实际镜头库界面，编码进度为模拟数据。*

**首次接线**　将支持编码的 H3 视频 VAE 接到 `video_vae`，音频 VAE 接到 `audio_vae`（可复用工作流里的加载器；即使无声素材也需连接音频 VAE）。环境中需安装 `ffmpeg` 和 `ffprobe`。

1. **选择镜头位置。** 滚动到镜头库左侧栏底部，点击「＋ 导入视频」创建独立镜头；要接在已有镜头后，右键目标镜头按切镜关系导入。
2. **选择文件和区间。** 拖入或选择视频文件。浏览器支持预览时可拖动 **IN / OUT** 截取片段；按需修改镜头名或取消「保留原声」（无声/静音素材自动编码静音音轨）。
3. **确认并查看。** 点击「确认入库」。导入任务单独排队，不触发采样器。完成后双击树中的镜头，在详情右栏查看「视频分辨率」。

- **时长对齐说明**：画面转为 24 fps 后，会从选区开头裁去最多 16 帧以对齐 H3 时间网格并保留片尾（至少需要 5 帧）。例如 10 秒 / 240 帧选区对齐后保留 226 帧（约 9.42 秒）。
- **分辨率与自动裁切**：默认自动匹配父镜头或项目已有的 H3 镜头，也可选「原片尺寸」、常用长边或自定义长边。长宽比差异较小（裁切损失 ≤ 10%，如 32 像素对齐）时自动等比铺满并居中裁切，避免引入黑边；差异较大（如横竖屏混用）时自动补黑边保留完整构图。整链导出建议保持各段尺寸一致。
- **存储位置**：原片保存在 ComfyUI 的 `input/minimax_import`，镜头库另存选区预览与音视频 Latent。

<a id="two-sided-retake"></a>

### 🔁 中段分叉与双端重生成

中间某段需要重做时，可以保留原版，让新版同时锁住前一段片尾与后一段片头，无缝接回同一个后续镜头：

![Shot 9 的重生成入口与两条虚线，分别连接 Shot 8 片尾和 Shot 10 片头](assets/readme/two-sided-retake.png)

1. 在关系树里把鼠标移到目标镜头（如 **Shot 9**）卡片上，点击 **「重生成」**；有多个可接回镜头时，在侧栏选好目标并确认。
2. 两条虚线表示采样时锁定的音视频上下文（前段片尾 + 后段片头）。保持 **Native Masked AV** 模式，修改提示词后正常排队。
3. 保存后，直接点击 **「原版」** 或 **「新版」** 卡片切换导出路线，确认蓝线经过目标版本后点 **「仅导出」**。

此外还支持 **[从片段中间裁剪接续](docs/USER_GUIDE_CN.md#从片段中间裁剪接续)**、**切镜新场景（Scene Cut）**、**片段原地改名** 与 **详情窗调整切镜串联顺序**。

---

## 🧠 工作原理

<details>
<summary><b>为什么「组合 Latent 连续解码」能消除大部分接缝劣化？</b></summary>

> 特别感谢 [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) 在 [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 中提出的架构建议，促成了 v2.0 的连续解码重构。

在分段续写中，**许多肉眼可见的劣化（段首模糊、色偏跳变、细节漂移、音频接缝爆音）来自「逐段独立 VAE 解码」**：

- **因果 3D 视频 VAE 的冷启动边界效应**：MiniMax H3 视频 VAE 依赖前序时间步的因果上下文。每段单独从零状态解码时，段首若干帧重建偏软、亮色易偏移，拼接后形成周期性接缝。
- **BigVGAN 音频 VAE 的切片断层**：独立解码音频容易在接缝处出现相位不连续或轻微爆音。

**解法——先在 Latent 空间组合，再连续解码：**

1. **整链 / 区间组合连续导出（`Clip Bin Lineage Decode`）**：自动识别每段真实重叠帧（兼容 `5 / 22 / 39f` 混合链），在 AV Latent 空间无损拼接后执行**单次连续视频 VAE 解码** + **BigVGAN 分块 Halo 音频解码**（`256 core + 32 halo` ticks + 全局峰值归一化）；闭环导出自动补入首尾缓冲帧再裁切。
2. **单段带上下文预览解码（`Context AV VAE Decode`）**：实时预览时自动拼接完整上一段 Latent 合并解码，再精准裁切出新增音画。

</details>

<details>
<summary><b>长链防劣化机制与续写预设说明</b></summary>

- **防劣化组件（零额外 NFE）**：
  - **频谱与光度根锚定（`spectral_clamp_strength`，默认 `0.0`，长链/闭环可按需开启）**：采用与 `sigma_shift_video` 解耦的归一化步进窗（末步跳过），结合按实测 `minimax_h3_video_vae_fp16` 响应建立的 24ch→3D RGB 线性子空间与跨周期连续线性插值，锚定高光与阴影底同时抑制 17 帧周期轻闪；真实切景自动绕行。
  - **接缝护盾光影层注意力权重（`ref_lighting_balance`，默认 `x1.6`）**：在 H3 光影/肤质层（blocks 31–47）保护接缝首步不跳切，其余新生成帧守恒迁回清晰参考（`ref_img` / 桥接右端目标）。
  - **DiT 隐层特征护盾（`dit_feature_guard`，默认 `0.55`）**：在 blocks 26–47 对继承前缀施加渐进高频阻尼，并在桥接模式下逐相位对齐目标端特征。
  - **桥接/闭环末端校准**：同相位（0..4）9 通道光度 + 末端全 24 通道全局对齐 + 宽核宏观 2D 光照场 + 结构/运动双门控中尺度局部色差收敛，配合短前缀左缝护栏。
- **三个开箱预设**：
  - **⚡ 一镜到底 ★** 点击预设启用[智能刷新](docs/USER_GUIDE_CN.md#one-take)。当历史出现持续漂移、构图与首段接近且接缝运动平稳时，才借用首段外观。已有 `Off` 工作流保持常规续写。
  - **🌊 无图 60s+（`Deep Sink`）**：适合无 `ref_img` / `ref_video` 的纯文生视频长续写，从首段抽取多景别干净帧以恒定 `51f` 相对 RoPE 间距挂接（含外部 `ref_video` 时自动跳过静态 FL2VA `cond` 注入以防末尾姿态吸附）。
  - **🎯 口播模式** 适合单人近景。自动从 Clip Bin 当前场景首段恢复外观，按采样调度保护接缝。推荐 Euler 和 39 帧重叠。旧 Keystone 工作流继续沿用原逻辑。[口播模式说明](docs/REFRESH_V2_CN.md)

</details>

---

## 🔀 工作流一览

![生成与仅导出两条流程](assets/readme/workflow-zh.svg)

---

## 🧩 核心节点

### 续写与归档

下图以从 Shot 9 续写 Shot 10 为例。**预览**只显示新增的 85 帧，**归档**保留含 39 帧重叠的完整采样结果。

![六个核心节点的输入和输出，从选择上一段、设置重叠到预览、归档和导出](assets/readme/core-nodes-zh.svg)

[查看接线图解与端口表](docs/USER_GUIDE_CN.md#核心节点与接线)

<details>
<summary>查看节点英文名称和分类</summary>

| 节点 | 分类 | 用途 |
| :--- | :--- | :--- |
| **`MiniMax H3 Continuation Config`** | `MiniMaxH3/PrefixStream` | 选择续写预设，设置与上一段重叠的帧数。 |
| **`MiniMax H3 Continuation Applier`** | `MiniMaxH3/PrefixStream` | 用上一段的结尾引导下一段生成。 |
| **`MiniMax H3 Context AV VAE Decode`** | `MiniMaxH3/PrefixStream` | 预览本次新增的画面和声音。 |
| **`MiniMax H3 Clip Bin Tree Picker`** | `MiniMaxH3/ClipBin` | [导入视频](#import-video)，选择要续写、重拍或导出的片段。 |
| **`MiniMax H3 Clip Bin Saver (PrefixStream)`** | `MiniMaxH3/ClipBin` | 将片段和它在故事板中的位置保存到项目。 |
| **`MiniMax H3 Clip Bin Lineage Decode`** | `MiniMaxH3/ClipBin` | 按所选路线合并片段，将画面和声音送到视频输出节点。 |

</details>

### 自定义媒体库目录（配置文件）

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

---

## 📂 示例工作流

| 工作流 | 说明 |
| :--- | :--- |
| [`MiniMaxH3_PrefixStream_v1.0.json`](examples/MiniMaxH3_PrefixStream_v1.0.json) | **完整续写 + 一键导出（推荐）** |
| [`MiniMaxH3_Mask_Edit_SAM31.json`](examples/MiniMaxH3_Mask_Edit_SAM31.json) | **遮罩重绘（SAM 3.1 追踪 + H3 局部重绘 + 自动切回续写）** |
| [`MiniMaxH3_LatentChain_ContinuousDecode.json`](examples/MiniMaxH3_LatentChain_ContinuousDecode.json) | 轻量独立全量导出（无 DiT） |
| [中文节点指南](docs/USER_GUIDE_CN.md) · [English Node Guide](docs/USER_GUIDE_EN.md) | 图解续写、重拍、导出和节点接线 |
| [Ref2V-Latent 首段潜变量参考](docs/REF2V_LATENT_REFRESH_CN.md) · [Refresh V2](docs/REFRESH_V2_CN.md) · [劣化分析](docs/DEGRADATION_ANALYSIS_CN.md) | 作用、实现、适用边界与黄蓉 50 秒对照数据 |

---

## 🚀 安装与验证

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git
cd ComfyUI-MiniMaxH3-PrefixStream
pip install -r requirements.txt
```

重启 ComfyUI 后即可使用。

<details>
<summary><b>本地单元测试</b></summary>

```bash
python -m unittest discover -s tests -p "test_*.py" -v
node tests/test_clip_bin_frontend.cjs
node tests/test_continuation_ui.mjs
```

</details>

---

## 📋 更新日志

### v2.7.2 · 纯 3D-RGB 光度根锚定（防渐进变暗）

- 新增 [`pipeline/root_photo_anchor.py`](pipeline/root_photo_anchor.py)（`OUTER_SAMPLE` 包装器）：仅在实测 `minimax_h3_video_vae_fp16` 的 3D 线性 RGB 子空间内按相位（`p0` / `p1..4`）对齐场景首段低频亮度与对比度，并通过岭回归伪逆回投，21D 正交纹理/结构/运动子空间零扰动，受保护前缀比特级不变。
- 内置双保护机制：同号高光保护（仅在中位数 `q50` 与高光 `q90` 同向偏移时施加限幅移位/缩放，避免大拉远景别过曝发灰）与大亮度差/切镜线性衰减（`mean(|q50_v - q50_r|)` 在 `0.35 → 0.60` 间衰减至 0），接缝处施加 10 步余弦平滑过渡。
- 除 `Off (Default)` 外随 `Ref2V-Latent` 自动启用；当 `spectral_clamp_strength > 0`、接入外部 `ref_video` 或无场景首段时自动跳过。50 秒 10 段口播闭环中，第 2–10 段全局亮度 `Y` 稳定在 `137.47–138.29`（`v2.7.1` 第 10 段为 `128.83`）。[实现与三方对照](docs/REF2V_LATENT_REFRESH_CN.md#34-v272-纯-3d-rgb-光度根锚定防渐进变暗)

### v2.7.1 · One-Take 智能刷新、Ref2V-Latent 与全局音画对齐

- 新增 **一镜到底（One-Take）** 预设与门控刷新模式：采样前比较场景首段与交接历史，仅在漂移、构图和运动满足阈值时按噪声调度刷新较早历史，保留末两步与父段音频。
- 全模式（除 `Off (Default)`）接入 **Ref2V-Latent**：在文本编码后直接复用 Clip Bin 首段视频潜变量（`target_t <= 42` 取 12 步、`target_t > 42` 取 7 步），追加至 `minimax_refs` 末尾作为非时间轴外观参考；外部 `ref_video`、遮罩重绘、桥接与头部裁切首段自动跳过。[实现与实测](docs/REF2V_LATENT_REFRESH_CN.md)
- 新增 **全局精确 Audio Tick 网格与亚 tick 音频 RoPE 补偿**：续写按全局视频帧区间分配整数音频 tick（按需调整目标 `audio_t` ±1 tick 并对 `audio` / `cond_audio` 施加 `-1/3 / 0 / +1/3` RoPE 相位偏移），消除 `158f/39f`、`141f/56f` 等组合在长链续写中的累积音画漂移；对未携带新元数据的旧存档，连续解码时自动启用分段连续微重采样兜底。

### v2.7.0 · 口播模式与自适应历史刷新

- 在续写配置中选 **口播模式**。应用器沿镜头树找到当前场景首段，保留父段接缝附近的动作和声音。旧版固定机位工作流继续使用 Keystone。
- Auto 读取实际采样调度和重叠长度，Euler 可按预测稳定性校正漂移。其他采样器仅刷新历史。已用 DMAD 4 步、6+1 步和 Ref2V Turbo 8 步验证。
- 新增独立实验节点 `MiniMax H3 Refresh V2`，可选择窗口、时间间隔与 Legacy 7。[技术说明与实测](docs/REFRESH_V2_CN.md)

### v2.6.0 · 遮罩重绘（实验）与 SAM 3.1 示例工作流

- 新增[遮罩重绘（实验）](#mask-edit)：在故事板树谱切至 **遮罩重绘** 模式，仅需增加两根线（`video_frames → images`、`MASK → mask`）即可对已有镜头做局部音画保留重绘，切回 **自动续写** 时服务端自动跳过私有遮罩分支，无需断线。
- 支持自动局部裁剪、像素/时间扩张、Latent 空间内向羽化、反选（缺帧自动保护）以及上下文解码器与归档器的完整画幅自动回贴。
- 待重绘卡片支持独立的**锁前 / 锁后**邻接镜头锁定，重绘新版可作为独立版本另存并无损接回后续镜头。
- 新增开箱即用的 SAM 3.1 遮罩重绘示例工作流 [`examples/MiniMaxH3_Mask_Edit_SAM31.json`](examples/MiniMaxH3_Mask_Edit_SAM31.json)。

### v2.5.2 · 自动居中裁切导入、去周期闪烁与闭环接缝修复

- 视频导入改为自动适配：小幅比例差（裁切损失 ≤ 10%，如 32 像素对齐）自动居中裁切不引入黑边；大比例差自动补黑边保留构图。
- 尾接续/闭环校准升级为同相位（0..4）9 通道光度 + 末端全 24 通道全局对齐 + 宏观 2D 光照场与结构/运动双门控中尺度局部色差收敛，并补齐左缝护栏。
- 根锚定光度校准改为跨周期步进连续线性插值且 `p0` 跟随相邻 `p1..4`，减少开启 `spectral_clamp_strength` 时的 17 帧周期亮度轻闪。
- 含外部 `ref_video`（`ref2va`）的续写镜头启用 `Deep Sink` 时自动跳过 FL2VA `cond` 静态关键帧注入，避免末尾姿态吸附回首段参考帧。

### v2.5.1 · 修复接续亮色漂移与闭环接缝

- 按实测 `minimax_h3_video_vae_fp16` 响应修正了 H3 视频色彩通道权重，并去除纯参考图模式下的全局背景色均值偏移。
- 尾接续/闭环模式挂载防劣化、目标端光影权重与端点亮色渐变校准；`Fixed Shot Keystone` 补齐采样后根锚定光度校准。
- 尾接续右侧锁定上下文上限从 22 帧提升至 39 帧，闭环导出自动补入首尾缓冲帧一起解码再裁切。
- `spectral_clamp_strength` 默认值调整为 `0.0`（按需开启）。

<details>
<summary><b>查看早期版本（v2.5.0 – v2.2.0）</b></summary>

- **v2.5.0**：新增[外部视频导入为镜头](#import-video)（支持 IN/OUT 选区、24fps 网格对齐与自动分辨率匹配）。
- **v2.4.0**：新增[指定尾部上下文](#tail-context)（首尾闭环循环、跨支线桥接、尾锁新片头与中段截断直连）。
- **v2.3.1**：支持片段原地改名、详情窗左右分栏、提示词直复制与切镜串联顺序调整/重置。
- **v2.3.0**：支持通过 `clip_bin_config.json` 或 `MINIMAX_CLIP_BIN_DIR` 自定义媒体库根目录，收紧本地路径校验。
- **v2.2.0**：新增[双端重生成](#two-sided-retake)，允许重拍中段镜头并保留原版、接回同一后续镜头。

</details>

---

## 🙏 致谢与许可证

特别感谢以下贡献者与开源项目的启发和参考：

- [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) — 在 [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 中精准指出分段 VAE 解码接缝与冗余模块问题，并提出**多窗口 Latent 拼接后单次连续解码**的核心优化思路
- [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)（H3 时空周期网格对齐与 5/3 音画比例）
- [Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite)（Native Masked AV 原生双流遮罩思路）
- [sfumato-ai/tela](https://github.com/sfumato-ai/tela)（多窗口连续解码与 BigVGAN 分块 Halo 音频解码参考）
- [ComfyUI-NKD-Basic-Tools](https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools)（AV Latent 遮罩封装与局部裁剪回贴重绘思路及 `NKDAVLatent` 音轨兼容参考）

本项目基于 [MIT 许可证](LICENSE) 开源。
