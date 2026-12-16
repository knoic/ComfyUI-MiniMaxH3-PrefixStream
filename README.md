# ComfyUI-MiniMaxH3-PrefixStream

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.0.5-blue.svg)]()
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-green.svg)]()
[![Model](https://img.shields.io/badge/model-MiniMax--H3-orange.svg)]()

[English](README_EN.md) | 简体中文

面向 **MiniMax H3** 的长视频续写与媒体库工作台套件：用原生分流遮罩（Native Masked AV）低侵入接力生成，配合 **2D Canvas 故事板树谱** 与 **多窗口组合 Latent 连续解码**，从根源上解决分段续写的画质与音质劣化问题。

![MiniMax H3 2D Canvas 故事板树谱](assets/readme/storyboard-tree-zh.jpg)

---

## 为什么「组合 Latent 连续解码」能解决大部分劣化？

> 特别感谢 [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) 在 [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 中提出的深刻洞见与核心架构建议，直接促成了 v2.0 的连续解码重构。

在传统长视频分段续写中，**大部分肉眼可见的劣化（段首模糊、色偏跳变、细节漂移、背景呼吸感、音频衔接爆音）并非完全来自 DiT 采样本身，而是来自「逐段独立 VAE 解码」**：

- **因果 3D 视频 VAE 的冷启动边界效应**：MiniMax H3 的视频 VAE 依赖前序时间步的因果卷积特征缓存。每段单独从零状态解码时，段首若干帧缺少真实历史上下文，重建质量明显偏软、亮度/色温易偏移，拼接后形成周期性接缝。
- **BigVGAN 音频 VAE 的切片断层**：独立解码音频片段会在接缝处产生相位不连续、能量台阶或轻度爆音。

**v2.0 的核心解法——先在 Latent 空间组合，再连续解码：**

1. **整链 / 区间组合连续导出（`Clip Bin Lineage Decode`）**：自动识别每段真实重叠帧（兼容 `5 / 22 / 39f` 混合链），先在 **AV Latent 空间**将整条故事线或选定区间无损拼接成一条完整连续的 Latent，再执行**单次连续视频 VAE 解码** + **BigVGAN 分块 Halo 音频解码**（`256 core + 32 halo` ticks + 全局峰值归一化）。视频 VAE 全程保持连续因果状态，段与段之间不再有冷启动接缝。
2. **实时采样单段合并解码（`Context AV VAE Decode`）**：即使在逐段创作预览阶段，也自动把**完整上一段 Latent**拼在当前段之前合并解码，再精准裁切出当前段新增音画——让实时预览与最终成片同样摆脱首帧冷启动劣化。

---

## 核心亮点（v2.0.5 新增）

- **CFG=1 原生三件套防劣化（默认开箱启用，固定机位与自由运镜通用）**：
  - **去噪环内 $\hat{x}_0$ 单向频谱限幅 (`spectral_clamp_strength`，默认 `0.55`)**：零额外 NFE，按 H3 5-step 周期相位对比第 1 段干净基线，仅在中段去噪步对平坦区域（皮肤/纯色背景）超出基线的高频过冲施加 C1 软膝盖回拉，并自动跳过最后一步由 DiT 自然重建细节；
  - **DiT 隐层质感护盾 (`dit_feature_guard`，默认 `0.55`)**：通过 `double_block` 在中后层（blocks 26–47）对历史前缀隐特征施加渐进空间高频阻尼（并在固定机位 `slot 0` 下配合单向对比度上限），零额外 SDPA 且无跨构图色偏；
  - **参考图光影层注意力倾斜 (`ref_lighting_balance`，默认 `x1.5`)**：在 H3 光影/肤质层（blocks 31–47）仅对新生成视频帧 Query（`q_gen`）将注意力权重从历史前缀守恒迁回原始高清 `ref_img`（无参考图时回退到 `Origin 1f` 锚点），不锁机位、不稀释文本提示词与音频同步；
  - 三个快捷预设（固定机位 / 运镜锚点 / 原生标准）与默认节点参数均已内置该组合，老工作流更新后自动继承且支持随时手动调回 `0.0 / 0.0 / 1.0` 关闭。
- **首段锚点体系（v2.0.4）**：
  - **固定机位首帧锁定 (`Fixed Shot Keystone`，防劣化效果最显著)**：适合人物与构图相对稳定的固定机位/小幅运镜长接力——采样时以第 1 段干净首帧临时替身 Slot 0（采样后无损还原）、后半程自动外挂第 1 段首帧作 **Late Lock Tail Capstone** 尾部锁定（采样后自动裁除），并联动 H3 光影/肤色层注意力偏置与采样后 5-step 同相位 Join Match 校平，有效抑制多段续写后的肤质粗糙、斑纹与色温偏暖；
  - **运镜锚点 1f (`Origin 1f (Global RoPE)`)**：适合大运镜或画面切换较多的镜头，保留第 1 段首帧锚点并在 15s 原生 RoPE 跨度内映射全局坐标，缓解人物与背景随接力逐步走形；
  - **尾巴条件轻加噪 (`tail_noise_aug`)**：沿流匹配轨迹加入微量阶梯前缀扰动（固定机位预设默认 `0.08`，并自动跳过 Slot 0），弱化上一段尾部高频斑纹累积同时兼顾动作衔接。
- **2D Canvas 故事板工作台**：
  - **✂️ 切镜新场景（Scene Cut）**：点击即在前镜之后零画面继承开拍新场景，拍完自动切回「⚡ 自动续写」；详情弹窗支持事后调整前后串联顺序，一键导出全片时按 `scene_cut` 自动分场景连续 VAE 解码并执行 0 帧硬切 + 2ms 音频微淡入拼接；
  - **🌿 中段截断分叉（Mid-Clip Branching）**：拖拽左栏滑块或弹窗指定时间点，按 H3 周期网格在任意位置截断旧片并分叉出新支线（导出自动按分支切点精准截断上一段）；
  - **⏳ 即将生成虚拟占位**：关系树与卡片流同步显示虚线占位卡与连线（`续写 / 分叉 / 切镜 / 新片头 / 拦截` 五态），切换模式自动平滑居中聚焦。
- **可视化 Studio 续写配置面板**：`MiniMax H3 续写配置` 重构为「场景预设胶囊 + 帧数筹码 + 折叠音画抽屉」紧凑卡片；全面支持 **简体中文 / English** 跟随 ComfyUI 自动切换。
- **组合 Latent 连续解码（v2.0 基石）**：通过 `Clip Bin Lineage Decode`（整链/区间组合解码）与 `Context AV VAE Decode`（单段自带完整上文合并解码），消除冷启动边界模糊、亮度跳变、细节漂移与音频爆音。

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
| **`MiniMax H3 Continuation Config`** | `MiniMaxH3/PrefixStream` | 可视化 Studio 卡片：一键切换「固定机位 / 运镜锚点 / 原生标准」，配置 `5~192f` 重叠上下文、尾巴轻加噪与音画接续模式。 |
| **`MiniMax H3 Continuation Applier`** | `MiniMaxH3/PrefixStream` | 写入上一段干净音视频前缀并生成原生双流 `noise_mask`，同时保留人物参考图与时序状态。 |
| **`MiniMax H3 Context AV VAE Decode`** | `MiniMaxH3/PrefixStream` | 实时采样单段解码：自动合并完整上一段 Latent 连续解码并裁切出本段新增音画。 |
| **`MiniMax H3 Clip Bin Tree Picker`** | `MiniMaxH3/ClipBin` | 2D Canvas 故事板树谱 / 卡片流工作台：支持中段分叉、切镜新场景、即将生成虚拟占位预览与「🎬 仅导出」。 |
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
python -m unittest tests/test_anchor_sink.py tests/test_h3_grid.py tests/test_latent_stitcher.py tests/test_nodes_and_pipeline.py tests/test_clip_bin.py tests/test_clip_bin_api.py tests/test_regressions.py -v
node tests/test_clip_bin_frontend.cjs
```

---

## 致谢与许可证

特别感谢以下贡献者与开源项目的启发和参考：
- [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) — 在 [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 中精准指出分段 VAE 解码接缝与冗余模块问题，并提出**多窗口 Latent 拼接后单次连续解码**的核心优化思路
- [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)（H3 时空周期网格对齐与 5/3 音画比例）
- [Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite)（Native Masked AV 原生双流遮罩思路）
- [sfumato-ai/tela](https://github.com/sfumato-ai/tela)（多窗口连续解码与 BigVGAN 分块 Halo 音频解码参考）

本项目基于 [MIT 许可证](LICENSE) 开源。
