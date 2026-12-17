# ComfyUI-MiniMaxH3-PrefixStream 中文使用指南（v2.0）

本插件用于将 **MiniMax H3** 的多段生成组织为高效、无接缝的长视频续写工作台。每次生成后，片段会自动归档到可视化 **Clip Bin** 媒体库；你可以在 **2D Canvas 故事板树谱**中自由切换项目、挑选任意历史镜头创建分支，并通过**组合 Latent 连续解码**一键导出完整无损长片。

默认续写方案为 **Native Masked AV**：将上一段音视频 Latent 的规范尾部复制到下一段开头，并用 ComfyUI 原生视频/音频去噪遮罩分别保护。`Safe Native` 仅作为短片段或旧版 ComfyUI 的兼容性备选。

---

## 一、安装与前提

1. 将本仓库放入 ComfyUI 的 `custom_nodes` 目录：

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git
   cd ComfyUI-MiniMaxH3-PrefixStream
   pip install -r requirements.txt
   ```

2. 使用包含 MiniMax H3 音视频遮罩支持的新版 ComfyUI（已兼容 ComfyUI 0.48.0+）。`Native Masked AV` 依赖 ComfyUI 原生 H3 AV-mask 实现；若运行时提示缺少支持，请更新 ComfyUI 并完全重启后端。
3. 重启 ComfyUI，并在浏览器中按 `Ctrl + F5` 强制刷新前端。节点位于 `MiniMaxH3/PrefixStream`、`MiniMaxH3/ClipBin` 和 `MiniMaxH3/VideoEdit` 分类。
4. **语言自动跟随**：所有节点名称、端口说明以及媒体库工作台界面均自动跟随 ComfyUI 设置中的语言（`Comfy.Locale`），无缝切换简体中文与 English。

---

## 二、核心架构与抗劣化原理

```text
Clip Bin Tree Picker (2D 故事板工作台：选项目 / 选分支 / 设导出起点)
   ├──► Continuation Config + Applier ──► 原生 H3 采样器
   │                                           │
   │                                           ▼
   ├──► Context AV VAE Decode (拼入完整上一段连续解码再裁切) ──► VHS 预览 & Clip Bin Saver 自动归档
   │
   └──► [点「🎬 仅导出」] ──► Clip Bin Lineage Decode (整链/区间组合 Latent 连续解码) ──► 无损成片 MP4
```

### 为什么 v2.0 的「组合 Latent 连续解码」能解决大部分劣化？

> 感谢 [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) 在 [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 中提出的深度代码审查与核心思路。

传统逐段独立 VAE 解码会导致 MiniMax H3 的因果 3D 视频 VAE 与 BigVGAN 音频 VAE 在每一段开头都处于「零状态冷启动」，从而引发段首模糊、亮度/色温跳变、细节漂移与音频接缝爆音。

v2.0 在两个环节同时消除冷启动边界：
- **实时预览阶段（`Context AV VAE Decode`）**：自动把**完整上一段 Latent** 拼在当前段之前合并解码，再精准裁切出当前段新增音画。
- **最终导出阶段（`Clip Bin Lineage Decode`）**：先在 **AV Latent 空间**无损拼接整条故事线或自定义区间（自动识别 `5 / 22 / 39f` 混合重叠），再执行**单次连续视频 VAE 解码** + **BigVGAN 分块 Halo 音频解码**（`256 core + 32 halo` ticks + 全局峰值归一化）。

---

## 三、核心节点详解

### 1. `MiniMax H3 Continuation Config`

集中配置续写策略与上下文窗口：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `cache_mode` | `Native Masked AV (Recommended)` | 默认方案，使用 ComfyUI 原生双流遮罩保护复制的前缀。`Safe Native (Fallback)` 为兼容回退。 |
| `continuation_frames` | `39` | 支持 `5 / 22 / 39 / 56 / ... / 192`（按 17 帧 H3 时空网格递增）。`22f` 对应 7 视频步 / 37 音频 tick，`39f` 对应 12 视频步 / 65 音频 tick。 |
| `audio_context_mode` | `Match Video Handover` | 音频前缀保护方式。默认与视频交接窗口对齐并完整保护。 |
| `audio_feather_ticks` | `0` | 音频羽化长度。保持 `0` 可避免交接处音频被重绘导致音质下降。 |
| `video_context_denoise` | `0.0` | 高级对照参数。`0.0` 表示硬冻结视频前缀；仅在排查纹理漂移对照实验时调大（详见 [画质与劣化分析](DEGRADATION_ANALYSIS_CN.md)）。 |

### 2. `MiniMax H3 Continuation Applier`

插入原生 H3 的模型、条件和采样 Latent 链路中：

| 输入 | 说明 |
| :--- | :--- |
| `model` | 原生 H3 模型输出。 |
| `conditioning` | 原生正向条件输出（如 `MiniMaxH3ReferenceToVideo` 的正向条件）。 |
| `cache_config` | 连接 `MiniMax H3 Continuation Config`。 |
| `context_latent` | 上一段完整联合 AV Latent；首段留空，通常连接 `Clip Bin Tree Picker` 的 `latent`。 |
| `target_latent` | 新一段原生 H3 目标 Latent。 |
| `continuation_model` | 可选。仅在续写段生效的模型（例如挂载纠偏 LoRA 的模型）；首段仍使用 `model`。 |
| `identity_latent` | 可选。显式补充固定外观参考（原始参考图经 H3 VAE 编码的 Latent）。 |

- 输出：`model`、`conditioning`、`masked_latent`（接采样器）以及 `session`（接 `Context AV VAE Decode` 或 `Cache Monitor`）。
- 首段无 `context_latent` 时直接透传目标 Latent；原生图片参考组（`minimax_refs`）会自动随 Latent 与媒体库完整保留，无需每轮手动重复构造。

### 3. `MiniMax H3 Context AV VAE Decode`

实时采样单段音视频一体解码节点，**一个节点替代旧版的 `VAEDecode + VAEDecodeAudio + TrimPrefix`**：

| 输入 | 说明 |
| :--- | :--- |
| `video_vae` / `audio_vae` | MiniMax H3 视频与音频 VAE。 |
| `samples` | 采样器输出的当前段完整 AV Latent。 |
| `session` | 连接 `Continuation Applier` 的 `session`，自动获取真实前缀裁切帧数。 |
| `clip_context` | 连接 `Clip Bin Tree Picker` 的 `clip_context` 总线，自动拼入完整上一段 Latent 合并解码再精准裁切。 |
| `prev_latent` | 可选。脱离媒体库使用时手动接入上一段 Latent。 |

### 4. `MiniMax H3 Clip Bin Tree Picker (Lineage Graph)`

v2.0 核心 2D Canvas 故事板工作台（兼容卡片流 `Deck` 视图）：

- **左侧控制栏**：
  - **项目切换器**：一键切换或新建项目库，实时显示镜头总数。
  - **续写模式**：`⚡ 自动续写`（空库自动首段，有素材自动接力最新）、`✦ 全新首段`（无历史上下文开辟新支线）、`⛓ 严格接力`（必须从选中镜头接力）。
  - **视图与筛选**：切换 `关系树 / 卡片流`、按标签/提示词实时搜索、星级筛选、`仅看当前主线` 过滤。
  - **导出卡片与「🎬 仅导出」**：实时展示当前选中主线/区间的镜头数与预估时长；点击 **「🎬 仅导出」** 会自动隔离提交下游 `Clip Bin Lineage Decode` 导出子图，**绝不触发采样器**。
- **右侧 2D Canvas 故事板画布**：
  - **丝滑交互**：支持 iOS 级阻尼惯性拖拽、边缘回弹、隐藏泳道磁吸、以悬停卡片为锚点的平滑缩放，大图自动浮现左下角小地图。
  - **树结构稳定不跳动**：按时间序固定排布，点击任意叶子节点不会打乱位置，并通过蓝色高亮路径 + 支线光波脉冲 + 顶部微提示确认选中；悬停任意分支即时预览其祖先主线。
  - **原地静音预览与详情弹窗**：鼠标悬停卡片直接静音播放视频；点击卡片底部 `详情` 或双击卡片打开带声音播放、星级评分、完整提示词与血缘信息的详情弹窗；点击 `起点` 可自定义区间导出起点。
  - **快捷键**：画布聚焦时支持 `← / → / ↑ / ↓` 在父子与兄弟镜头间切换，`Space / Enter` 打开详情，`F` 居中聚焦当前镜头。
- **输出端口**：`latent`、`tail_frame`、`first_frame`、`prompt`、`clip_id`、`lineage`（接 `Clip Bin Lineage Decode`）、`clip_context`（接 `Context AV VAE Decode` 与 `Clip Bin Saver`）。

### 5. `MiniMax H3 Clip Bin Saver (PrefixStream)`

极简 5 端口归档节点：

- 仅需连接 `latent`（采样器完整 AV Latent）、`clip_context`（来自 Picker，自动同步项目名与父镜头 ID）、`images`（预览画面）、`video_file_name`（来自 `VHS_VideoCombine`，自动复制成品 MP4）和 `prompt`。
- 若未连接 `clip_context`，节点底部会自动显示独立项目切换栏。

### 6. `MiniMax H3 Clip Bin Lineage Decode`

一键无缝导出整条故事线、自定义区间或单段：

- 仅需连接 `video_vae`、`audio_vae` 和来自 `Clip Bin Tree Picker` 的 `lineage`。
- **整链 / 区间导出**：在 AV Latent 空间自动识别并去除每段重叠，执行单次连续视频解码 + BigVGAN 分块 Halo 音频解码，输出无接缝的 `images`、`audio`、`total_frames` 与 `decode_report`。
- **单段导出**：当仅选中单段或自定义起点等于终点时，自动携带前后相邻片段作为上下文 Halo 合并解码后再精准裁切，同样避免边界劣化。

### 7. `MiniMax Video Chunk Slicer` & `MiniMax Video Patch Reassembler`

用于长视频（>15 秒至数分钟）的零显存流式切片重绘与无缝回填：

- **`MiniMax Video Chunk Slicer`**：按需懒加载切片，输出 `chunk_images`、`chunk_audio`、`slice_context`、`video_info`、`timeline_preview`，并提供四组跨片段参考输出：
  - `prev_last_frame` / `prev_ref_frames`：智能优先取上段已编辑成果，未编辑时回退原片；
  - `prev_edited_last_frame` / `prev_edited_ref_frames`：严格取上段大模型处理后的成果尾帧/序列，适合 I2V 与风格连续接力；
  - `prev_orig_last_frame` / `prev_orig_ref_frames`：严格取原视频上段尾帧/序列，适合 ControlNet/姿态/光流参考。
- **`MiniMax Video Patch Reassembler`**：按 `slice_context` 将编辑后的切片画面与音频按接缝融合帧平滑回填为完整长片。

### 8. 兼容与辅助节点

以下节点继续保留以兼容旧版工作流与独立调试：
- `MiniMax H3 Trim Prefix`：像素/波形/Latent 前缀裁切（v2.0 推荐优先使用 `Context AV VAE Decode`）。
- `MiniMax H3 Long Video Stitcher` / `MiniMax H3 Disk Video Stream`：像素/磁盘域长视频拼接（v2.0 推荐优先使用 `Clip Bin Lineage Decode`）。
- `MiniMax H3 Cache Telemetry Monitor`：查看会话模式、步数与实际保护帧数。
- `MiniMax H3 Save AV Latent` / `Load AV Latent` / `Safe VAE Decode (Video / Audio)`。

---

## 四、推荐工作流

推荐直接拖入内置示例：
- **完整续写 + 一键导出**：[`examples/MiniMaxH3_PrefixStream_v1.0.json`](../examples/MiniMaxH3_PrefixStream_v1.0.json)
- **轻量独立导出（无需加载 DiT）**：[`examples/MiniMaxH3_LatentChain_ContinuousDecode.json`](../examples/MiniMaxH3_LatentChain_ContinuousDecode.json)
- **长视频切片与自动缝合**：[`examples/MiniMaxH3_LongVideo_Slicer_Reassembler_Template.json`](../examples/MiniMaxH3_LongVideo_Slicer_Reassembler_Template.json)

### 日常创作步骤

1. **生成首段**：在 `Clip Bin Tree Picker` 选择或新建项目（空库时 `⚡ 自动续写` 自动作为首段），直接运行生成；`Context AV VAE Decode` 解码预览，`Clip Bin Saver` 自动归档 `Shot 1`。
2. **连续续写 / 创建分支**：保持 `⚡ 自动续写` 可一直沿最新镜头续写；点击树谱中任意历史卡片即可从该镜头分叉创作新支线。
3. **一键导出整片或区间**：在树谱中选中目标终点（如需部分导出，悬停起点卡片点击 `起点`），直接点击左侧栏 **「🎬 仅导出」**，即可只运行 `Clip Bin Lineage Decode` 导出完整无损 MP4，无需等待采样器。

---

## 五、常见问题

### 已经续写到片尾，怎样只重做第 2 段？

1. 在关系树上把鼠标移到旧第 2 段的小卡片，点击「重生成」。卡片流也有「双端重生成」按钮。若有多个可接回的片段，在侧栏选好第 3 段，再点击「使用两端上下文」。关系树的待生成卡会用两条虚线连接第 1 段片尾和第 3 段片头。
2. 使用 **Native Masked AV** 模式，调整第 2 段提示词并正常排队。设置会锁定第 1 段片尾和第 3 段真实片头的音视频 Latent。片头取约 22 帧，具体取决于 H3 时间网格和归档长度。新第 2 段按原路线的切点保持时长。
3. 保存后，直接点「原版」或「新版」卡片，蓝线会显示经过所选版本的完整路线。已有接回后的终点时，切换版本保留该终点。准备好后点击「仅导出」。

示例工作流已连接所需节点。自定义工作流请将媒体库选择器的 `latent` 接到续写应用器的 `context_latent`，将 `masked_latent` 接到采样器。采样输出直接接入「上下文 AV VAE 解码」和媒体库保存节点。两端都需要同规格 H3 音视频归档与可对齐的续写边界。

### 点击「🎬 仅导出」会触发采样器吗？
不会。点击「🎬 仅导出」时，前端会自动临时屏蔽采样分支，仅将 `Tree Picker → Clip Bin Lineage Decode → 导出节点`（及所需 VAE）提交到队列，并在提交后立即恢复原画布状态。

### 为什么 Native Masked AV 报缺少支持？
请更新 ComfyUI 至包含 MiniMax H3 AV-mask 支持的版本（已兼容 ComfyUI 0.48.0+），完全重启后端并按 `Ctrl + F5` 刷新浏览器。

### 为什么不需要分别连接视频和音频 Latent？
MiniMax H3 在 ComfyUI 中使用联合 AV `LATENT`（NestedTensor）封装视频和音频。本插件所有核心节点均在内部自动拆分、对齐并重新封装。

### 更新插件后界面没有变化怎么办？
重启 ComfyUI 后，在浏览器中按 `Ctrl + F5` 强制刷新前端缓存。

---

## 六、致谢与参考

- **[@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini)** — [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 深入指出分段 VAE 接缝问题并提出多窗口 Latent 组合连续解码的核心思路。
- **[ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)** — H3 时空周期网格对齐与 5/3 音画比例参考。
- **[Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite)** — Native Masked AV 双流遮罩思路参考。
- **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)** — 多窗口连续解码与 BigVGAN 分块 Halo 音频解码参考。
