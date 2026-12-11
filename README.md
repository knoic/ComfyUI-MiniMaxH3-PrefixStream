# ComfyUI-MiniMaxH3-PrefixStream

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.0.0-blue.svg)]()
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-green.svg)]()
[![Model](https://img.shields.io/badge/model-MiniMax--H3-orange.svg)]()

[English](README_EN.md) | 简体中文

面向 **MiniMax H3** 的长视频续写与媒体库工作台套件：用原生分流遮罩（Native Masked AV）低侵入接力生成，配合 **2D Canvas 故事板树谱** 与 **多窗口连续音视频 VAE 解码**，让分段创作像剪辑软件一样直观、无接缝。

---

## 核心亮点（v2.0）

- **单次连续 AV Latent 解码**：`Clip Bin Lineage Decode` 自动识别每段真实重叠帧（兼容 `5 / 22 / 39f` 混合链），在 Latent 空间拼接整条主线或自定义区间后执行单次连续视频解码 + 分块 Halo 音频解码（`256 core + 32 halo` ticks + 全局归一化），消除分段解码导致的边界模糊、亮度跳变与音频爆音。
- **单段自带完整上文无损解码**：`Context AV VAE Decode` 在实时采样阶段自动拼入完整上一段 Latent 合并解码再精准裁切，一个节点替代 `VAEDecode + VAEDecodeAudio + TrimPrefix`。
- **2D Canvas 故事板工作台**：`Clip Bin Tree Picker` 采用高对比扁平双栏界面 + HiDPI 2D 画布，支持 iOS 级惯性拖拽与磁吸缩放、选中支线脉冲确认、悬停支线预演、原地静音视频预览、大图自动小地图、键盘导航（`← / → / ↑ / ↓ / Space / F`）以及 **「🎬 仅导出」**（独立提交导出子图，绝不触发采样器）。
- **极简总线接线**：`clip_context` 单线总线自动同步项目名、父镜头 ID 与上一段 Latent，并内置 `IS_CHANGED` 缓存刷新与防命名冲突节点 ID。

---

## 工作流一览

```text
Clip Bin Tree Picker (2D 故事板：选项目 / 选分支 / 设导出起点)
   ├──► Continuation Config + Applier ──► 原生 H3 采样器
   │                                           │
   │                                           ▼
   ├──► Context AV VAE Decode (合并上一段无损解码) ──► VHS 预览 & Clip Bin Saver 自动归档
   │
   └──► [点「🎬 仅导出」] ──► Clip Bin Lineage Decode (整链/区间连续解码) ──► 无损成片 MP4
```

---

## 核心节点

| 节点 | 分类 | 用途 |
| :--- | :--- | :--- |
| **`MiniMax H3 Continuation Config`** | `MiniMaxH3/PrefixStream` | 选择 `Native Masked AV`（推荐）或 `Safe Native`，设置 `5 / 22 / 39 / ... / 192` 帧续写上下文与音频接续模式。 |
| **`MiniMax H3 Continuation Applier`** | `MiniMaxH3/PrefixStream` | 写入上一段干净音视频前缀并生成原生双流 `noise_mask`，同时保留人物参考图与时序状态。 |
| **`MiniMax H3 Context AV VAE Decode`** | `MiniMaxH3/PrefixStream` | 实时采样单段解码：自动合并完整上一段 Latent 连续解码并裁切出本段新增音画。 |
| **`MiniMax H3 Clip Bin Tree Picker`** | `MiniMaxH3/ClipBin` | 2D Canvas 故事板树谱 / 卡片流选择器，输出 `latent`、`lineage` 与 `clip_context` 总线，内置「🎬 仅导出」。 |
| **`MiniMax H3 Clip Bin Saver (PrefixStream)`** | `MiniMaxH3/ClipBin` | 极简 5 端口归档节点，接上 `clip_context` 自动同步项目与血缘，保存 Latent、高清尾帧与 MP4。 |
| **`MiniMax H3 Clip Bin Lineage Decode`** | `MiniMaxH3/ClipBin` | 一键无缝导出整条故事线、自定义区间或单段（自动携带前后上下文 Halo）。 |
| **`MiniMax Video Chunk Slicer` / `Patch Reassembler`** | `MiniMaxH3/VideoEdit` | 长视频零显存流式切片与生成片段无缝回填缝合。 |

> 兼容旧工作流的 `MiniMax Trim Prefix`、`MiniMax Long Video Stitcher`、`MiniMax Disk Video Stream` 与独立 `Save/Load AV Latent` 节点均保持保留。

---

## 示例工作流

- **完整续写 + 一键导出（推荐）**：[`examples/MiniMaxH3_PrefixStream_v1.0.json`](examples/MiniMaxH3_PrefixStream_v1.0.json)
- **轻量独立全量导出（无 DiT）**：[`examples/MiniMaxH3_LatentChain_ContinuousDecode.json`](examples/MiniMaxH3_LatentChain_ContinuousDecode.json)
- **长视频切片与自动缝合**：[`examples/MiniMaxH3_LongVideo_Slicer_Reassembler_Template.json`](examples/MiniMaxH3_LongVideo_Slicer_Reassembler_Template.json)
- **详细中文指南**：[`docs/USER_GUIDE_CN.md`](docs/USER_GUIDE_CN.md)

---

## 安装与验证

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git
cd ComfyUI-MiniMaxH3-PrefixStream
pip install -r requirements.txt
```

重启 ComfyUI 后即可使用。本地运行单元测试：

```bash
python -m unittest tests/test_latent_stitcher.py tests/test_nodes_and_pipeline.py tests/test_clip_bin.py tests/test_clip_bin_api.py -v
node tests/test_clip_bin_frontend.cjs
```

---

## 致谢与许可证

感谢以下开源项目的启发与参考：
- [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)（H3 时空周期网格对齐与 5/3 音画比例）
- [Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite)（Native Masked AV 原生双流遮罩思路）
- [sfumato-ai/tela](https://github.com/sfumato-ai/tela)（多窗口连续解码与 BigVGAN 分块 Halo 音频解码参考）

本项目基于 [MIT 许可证](LICENSE) 开源。
