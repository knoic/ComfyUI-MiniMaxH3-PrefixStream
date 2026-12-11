# ComfyUI-MiniMaxH3-PrefixStream

[![GitHub License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.0.0-blue.svg)]()
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-green.svg)]()
[![Model](https://img.shields.io/badge/model-MiniMax--H3-orange.svg)]()

[English](README_EN.md) | 简体中文

面向 **MiniMax H3 长视频生成** 的 ComfyUI 节点套件。它把一段段短片组织成可管理、可分支、可无缝连续解码的长视频工作台：生成片段、归档到素材箱、在 2D Canvas 故事板树谱中挑选要承接的镜头，再继续生成或一键无损导出整条故事线。

它以低侵入方式接入现有的原生 MiniMax H3 工作流：保留你的模型、提示词与采样器链路，只在续写与解码处接入精简后的专用节点。默认的 **Native Masked AV** 路径参考了 [Herrgott's H3 Infinite Continuation Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite)，多窗口连续分块音视频 VAE 解码思路参考了 [sfumato-ai/tela](https://github.com/sfumato-ai/tela)。

---

## v2.0.0 核心升级

- 🚀 **多窗口 Latent 拼接 + 单次连续 Chunked AV VAE 解码（零接缝 / 零音画劣化）**
  - 新增 **`MiniMax H3 Clip Bin Lineage Decode`**（一键无缝导出）：自动检测相邻镜头真实重叠帧数（兼容 `5f / 22f / 39f` 混合链路），在 Latent 空间拼接完整主线或任意子区间后，执行单次连续视频解码 + 分块 Halo BigVGAN 音频解码（`256 core + 32 halo` ticks）与全局响度归一化，彻底消除分段解码带来的首尾模糊、亮度跳变与音频接缝爆音。
- 🎬 **单片段自带完整上一段上下文无损解码（`MiniMaxContextAVVAEDecode`）**
  - 实时采样阶段自动将**完整上一段 Latent** 拼在当前段之前合并解码再精准裁切，替代原有 `VAEDecode + VAEDecodeAudio + TrimPrefix` 三节点组合，实时预览与单段归档同样避免边界画质与音量劣化。
- 🎨 **全新 2D Canvas 故事板媒体库工作台（`MiniMaxClipBinTreePicker`）**
  - **高对比扁平化双栏设计**：左侧独立控制台 + 右侧 100% 通高 HiDPI 2D `<canvas>` 画布，彻底告别杂乱下拉框与样式冲突。
  - **iOS 级物理交互手感**：帧率无关的 `dt` 指数惯性滑行 + 双曲橡皮筋边缘阻尼 + 临界阻尼弹簧磁吸 + 卡片中心锚定液态缩放。
  - **效率工具齐备**：选中支线脉冲闪烁确认、悬停支线血缘预演、原地静音悬停视频播放、大图自动小地图（Minimap）、键盘方向键导航（`← / → / ↑ / ↓ / Space / F`）与顶部微提示 Toast。
- ⚡ **「🎬 仅导出」子图隔离触发 + `clip_context` 单线总线**
  - 媒体库内直接点击 **「🎬 仅导出」**，自动仅提交 `LineageDecode → VHS` 导出子图，**绝对不触发采样器**；`clip_context` 总线自动同步当前项目名、父镜头 ID 与上一段 Latent，大幅精简节点连线。
- 🧹 **架构与稳定性清理**
  - 移除历史冗余 KV/RoPE 与 `reference_noise` 模块；为 Picker 补充 `IS_CHANGED` 索引变更感知修复 ComfyUI 缓存陷阱；修复媒体库 API 并发锁顺序；提供防冲突节点 ID（`PrefixStreamClipBinSaver` / `PrefixStreamClipBinPicker`）。

---

## 核心特性

- 🎬 **为长视频续写而生**：每一段既是成片，也是下一段可复用的上下文；支持单段上下文合并解码与整条故事线单次连续解码，稳定累积为长视频。
- 🧩 **低侵入地兼容原生 H3 工作流**：不改动 ComfyUI 源码，也不 monkey-patch H3 DiT block。沿用原有模型、提示词与采样器。
- 🛡️ **默认使用 Native Masked AV**：将上一段干净的视频/音频 latent 直接写入下一段开头，并用 ComfyUI 原生遮罩保护；视频、音频各自独立控制。`Safe Native` 保留为兼容性备选。
- 🗂️ **可视化接力素材箱**：自动归档高清尾帧海报、预览视频、评分、提示词及前后镜头血缘；在 2D 故事板树谱中按画面和分支选择任意历史镜头直接接力或导出。
- 🎯 **准确且可控的上下文**：支持 H3 的 `5 / 22 / 39 / 56 / ... / 192` 帧网格。22 帧对应 7 个视频 latent 和 37 个音频 tick；默认 39 帧对应 12 和 65。
- 🔒 **减少续写冲突**：移除受保护开头内的关键帧，避免第 0 帧引导与复制的 latent 上下文相互冲突；后续端点和参考条件仍可正常使用。
- 🖼️ **保留整组原生图片参考**：随片段保存用户提供的图片参考，续写时缺失才恢复；当前参考优先，不自动将生成首帧或关键帧转换成新参考。

---

## 快速浏览

```text
Clip Bin Tree Picker (2D 故事板工作台，输出 latent + clip_context + lineage)
         │
         ├──► Continuation Config / Applier ──► 原生 H3 采样器
         │                                            │
         │                                            ▼
         ├──► Context AV VAE Decode (带完整上一段上下文无损解码) ──► VHS 预览 & Clip Bin Saver 自动归档
         │
         └──► [点树谱「🎬 仅导出」] ──► Clip Bin Lineage Decode (整链/区间连续解码) ──► 最终无损成片 MP4
```

### 一个节点选择续写方案

`MiniMax H3 Continuation Config` 只保留必要的核心选择：普通续写使用 **Native Masked AV (Recommended)**；只有工作流需要兼容方案时才切换为 **Safe Native**。`continuation_frames` 用于选择 H3 帧网格上的受保护重叠长度。

![MiniMax H3 续写配置节点](assets/readme/continuation-config.png)

### 从素材箱浏览并继续镜头

`MiniMax H3 Clip Bin Picker` 将已保存的片段以可视化画廊呈现。选择上一镜头、按评分筛选，并将其 latent 与尾帧作为下一段的续写上下文，无需在输出目录中翻找文件。

![MiniMax H3 素材箱画廊选择器](assets/readme/clip-bin-picker-gallery.png)

---

## 工作原理

```text
上一段完整音视频 latent ──► 选择规范的 5/22/39/56/... 帧尾部
                                      │
目标空音视频 latent ───────────────────┼──► 将尾部复制到目标开头
                                      └──► noise_mask =（视频遮罩，音频遮罩）
                                                        │
                                                        ▼
                                      ComfyUI 原生 MiniMax H3 采样
```

---

## 自定义节点

| 节点名称 | 分类 | 说明 |
| :--- | :--- | :--- |
| **`MiniMax Video Chunk Slicer`** | `MiniMaxH3/VideoEdit` | 🎬 长视频智能切片器（零显存流式加载）：直接按需提取长视频片段，支持自动网格/自由区间切片，**支持直接输出上一片段末帧（单帧图片参考）与尾部序列（多帧视频参考）**，自动优先提取已编辑成果，为下游图生视频/视频延续提供无缝参考。 |
| **`MiniMax Video Patch Reassembler`** | `MiniMaxH3/VideoEdit` | 🧩 长视频无缝回填缝合器：自动将生成的片段内存替换进母带时间轴，支持余弦微融合消除缝合线，可视化追踪全片完成度并一键导出最终成品 MP4。 |
| **`MiniMax H3 Continuation Config`** | `MiniMaxH3/PrefixStream` | 选择默认的 `Native Masked AV` 或备选的 `Safe Native`，并设置用户可见的视频上下文长度。 |
| **`MiniMax H3 Continuation Applier`** | `MiniMaxH3/PrefixStream` | 构建原生视频/音频遮罩并输出 `masked_latent`；在备选模式下应用避免冲突的关键帧条件。 |
| **`MiniMax H3 Context AV VAE Decode`** | `MiniMaxH3/PrefixStream` | 🎬 **v2.0 新增**：实时采样单片段解码节点，自动拼入完整上一段 Latent 做连续音视频解码后精准裁切，消除开头劣化并替代三节点解码链路。 |
| **`MiniMax H3 Clip Bin Lineage Decode`** | `MiniMaxH3/ClipBin` | 🎬 **v2.0 新增**：一键无缝导出整条故事线、自定义区间或单段（含前后完整上下文 Halo），执行单次连续视频 + 分块 BigVGAN 音频解码。 |
| **`MiniMax H3 Clip Bin Tree Picker`** | `MiniMaxH3/ClipBin` | 🎨 **v2.0 全面重构**：HiDPI 2D Canvas 故事板树谱工作台，支持分支血缘可视化、原地悬停静音播放、小地图、键盘导航、区间起点设定与「🎬 仅导出」隔离提交。 |
| **`MiniMax H3 Clip Bin Saver (PrefixStream)`** | `MiniMaxH3/ClipBin` | 极简 5 端口媒体库归档节点，接上 `clip_context` 自动同步项目名与父镜头血缘并归档高清尾帧与 MP4。 |
| **`MiniMax H3 Clip Bin Picker (PrefixStream)`** | `MiniMaxH3/ClipBin` | 卡片流 / 树谱双视图素材选择器，输出 `latent`、尾帧、首帧、提示词、`clip_id`、`lineage` 与 `clip_context` 总线。 |
| **`MiniMax Trim Prefix`** | `MiniMaxH3/PrefixStream` | 在像素和音频波形空间裁切开头的重叠帧（兼容旧工作流）。 |
| **`MiniMax Long Video Stitcher`** | `MiniMaxH3/PrefixStream` | 在像素和音频波形空间无缝拼接长视频与新片段（兼容旧工作流）。 |
| **`MiniMax Save AV Latent`** | `MiniMaxH3/PrefixStream` | 独立地将联合音视频 latent 保存为 safetensors，无外部依赖。 |
| **`MiniMax Load AV Latent`** | `MiniMaxH3/PrefixStream` | 独立加载带有元数据的联合音视频 latent，用于多片段连续流式生成。 |
| **`MiniMax Cache Telemetry Monitor`**| `MiniMaxH3/PrefixStream` | 显示当前续写模式、受保护上下文几何信息和会话进度。 |

---

## 音频接续模式

接续帧下拉首选项和后端默认值均为 **39**。5 帧在 24 FPS 下只有约 0.208 秒，复制的音频按 40 Hz 取整为 8 个 tick（0.2 秒）；39 帧则提供 1.625 秒 / 65 个 tick，音画时长精确对齐。5 帧给声音续写的历史很短，且冻结音频结束与视频裁切位置有约 8.3 毫秒差异；这些是代码层面可确认的限制，具体失真来源仍需真实模型对照试听。5 帧下若 `audio_feather_ticks >= 8`，整个继承音频区均可被重生成；排查时建议先用 39 帧、feather 为 0 和 `Match Video Handover`。目标过短时实际上下文仍会向下选择可用档位。

Continuation Config 的 `audio_continuation_mode` 默认为 `Masked Prefix`，保留原有音频前缀冻结方式。若接续段生成的音频持续失真，可对照测试 `Native Audio Guide`：它把同一段历史音频送入 H3 原生音频引导条件，仅冻结视频前缀，音频正常生成。该模式忽略 `audio_feather_ticks`，仍需裁掉重叠前缀；生成的重叠音频不会与原段逐样本相同。当前仅验证了条件、遮罩和时序传递，尚未验证真实生成听感。


素材箱的 **全新首段（根节点）** 使用 `clip_selection=initial`：Auto 模式下即使库里已有片段，也输出空历史上下文；该选择会保持到手动切换。**Auto / 自动最新** 使用 `latest`，继续自动接续最新片段。卡片流和关系树均提供这两个独立入口。Strict Chaining 模式选择 `initial` 会提示切换模式；填写有效 `custom_clip_path` 时仍优先使用路径覆盖。

## 安装

将仓库克隆到 ComfyUI 的 `custom_nodes` 目录：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git
cd ComfyUI-MiniMaxH3-PrefixStream
pip install -r requirements.txt
```

重启 ComfyUI 后，节点会出现在 `MiniMaxH3/PrefixStream` 与 `MiniMaxH3/VideoEdit` 分类下。

---

## 运行单元测试

可通过以下命令进行本地验证：

```bash
python -m unittest discover -s tests -v
node tests/test_clip_bin_frontend.cjs
```

---

## 低内存长视频输出

新增 `MiniMax H3 Disk Video Stream`：逐片段写入磁盘，最后合成 MP4，无需在内存中累计全部画面。需要 FFmpeg，采用硬切拼接；原拼接节点继续提供亮度匹配和接缝淡化。连接与导出步骤见[中文指南](docs/USER_GUIDE_CN.md#磁盘分段长视频低内存)。

## 示例工作流与文档

- 📄 **PrefixStream 完整续写 + 一键无缝导出工作流（v2.0 精简版）**：[`examples/MiniMaxH3_PrefixStream_v1.0.json`](examples/MiniMaxH3_PrefixStream_v1.0.json)
  - 集成 `MiniMaxClipBinTreePicker` 2D 故事板、`MiniMaxContextAVVAEDecode` 单段上下文无损解码、`PrefixStreamClipBinSaver` 自动归档与默认静音的 `MiniMaxClipBinLineageDecode` 导出分支（点树谱「🎬 仅导出」即可零采样出片）。
- 📄 **独立全量连续解码导出工作流（无 DiT / 轻量导出）**：[`examples/MiniMaxH3_LatentChain_ContinuousDecode.json`](examples/MiniMaxH3_LatentChain_ContinuousDecode.json)
  - 仅加载 Video/Audio VAE 与媒体库树谱，专为大项目随时一键导出整条故事线或任意子区间打造。
- 📄 **长视频切片与自动缝合工作流**：[`examples/MiniMaxH3_LongVideo_Slicer_Reassembler_Template.json`](examples/MiniMaxH3_LongVideo_Slicer_Reassembler_Template.json)
  - 专为长视频重绘与连续接力打造的轻量工作流，包含智能切片器、上一段参考帧连线、VHS 规格读取与自动回填缝合。
- 📖 **中文详细使用指南**：[`docs/USER_GUIDE_CN.md`](docs/USER_GUIDE_CN.md)
  - 包含长视频切片器、参考帧输出连线、硬件建议、参数调节与常见问题。

---

## 致谢与参考项目

本项目的诞生与时空续写设计深受以下开源项目与作者的启发，特此致以诚挚的感谢与敬意：

1. **[ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)** by **[@NikoDemon80](https://github.com/NikoDemon80)**
   - 感谢 NikoDemon80 在 MiniMax H3 关键帧锚定算法、VAE 时空周期相位网格对齐公式（Snap to Run Grid）、音视频头部裁切及 5/3 音视频时间缩放比例方面的先驱性数学探索与启发。

2. **[Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite)** by **[@HerrgottMargott](https://github.com/HerrgottMargott)**
   - 感谢 Native Masked AV 的原生分流遮罩、精确 AV 上下文边界及独立音频保护方案。

3. **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)**
   - 感谢在多窗口 Latent 拼接后单次连续解码及 BigVGAN 分块 Halo 音频解码（`256 core + 32 halo` ticks + 全局归一化）方案上的工程参考。

---

## 许可证

本项目采用 [MIT 许可证](LICENSE) 发布。
