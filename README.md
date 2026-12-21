<div align="center">

# ComfyUI-MiniMaxH3-PrefixStream

**MiniMax H3 长视频续写与媒体库工作台套件**

生成第一个镜头后，逐段续写画面和声音。想试试另一种走向时，可以从镜头中途分叉，保留原来的版本。最后在镜头树中选定路线，连续解码并导出。

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.5.2-blue.svg)]()
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-green.svg)]()
[![Model](https://img.shields.io/badge/model-MiniMax--H3-orange.svg)]()

[English](README_EN.md) · **[English Node Guide](docs/USER_GUIDE_EN.md)** · **[中文节点指南](docs/USER_GUIDE_CN.md)**

[演示视频](#-演示视频) · [导入视频](#import-video) · [核心特性](#-核心特性) · [最新更新](#-最新更新) · [核心节点](#-核心节点) · [安装与验证](#-安装与验证)

![PrefixStream 工作流总览：生成首个镜头、设置续写参数、逐段续写音画、从中途分叉并导出选中路线](assets/readme/overview-zh.gif)

*动图展示插件实际界面。帆船动画与镜头分支为演示素材，生成及导出过程经过模拟。[查看实际导出视频](#-演示视频)*

</div>

---

## 🎬 演示视频

▶ 一镜到底无缝续写导出：

https://github.com/user-attachments/assets/6366a7d1-8607-4f9c-bf29-95c7ac4cd92b

![MiniMax H3 2D Canvas 故事板树谱](assets/readme/storyboard-tree-zh.jpg)

---

## ✨ 核心特性

| ⚡ 一镜到底 60s+ | 🌿 2D Canvas 故事板 |
| :--- | :--- |
| 默认开箱启用的防劣化引擎：Shift 免疫频谱限幅、3D RGB 白点/阴影锚定、光影层注意力倾斜与 DiT 隐层质感护盾，接缝跳变较外部锚点降低约 6 倍，零切镜风险、无额外 NFE。 | 关系树 / 卡片流双视图，支持切镜新场景、中段截断分叉、即将生成虚拟占位、双端重生成与指定尾部上下文（首尾接续 / 闭环 / 尾锁新片头）。 |
| **🧩 组合 Latent 连续解码** | **🎛️ Studio 续写配置** |
| 先在 AV Latent 空间拼接，再执行单次连续视频 VAE 解码 + BigVGAN 分块 Halo 音频解码，消除段首冷启动模糊、亮度跳变、细节漂移与音频爆音。 | `MiniMax H3 续写配置` 紧凑卡片：场景预设胶囊 + 帧数筹码 + 折叠音画抽屉，全面支持简体中文 / English 跟随 ComfyUI 自动切换。 |

---

## 📦 最新更新

<a id="import-video"></a>

### v2.5.2 · 自动居中裁切导入、去周期闪烁与闭环接缝修复

- 视频导入改为自动适配：32 像素对齐等小幅比例差（裁切损失 ≤ 10%）自动等比铺满并居中裁切，不再引入黑边导致后续续写和闭环尺度跳变；大比例差（如横竖屏混用）自动补黑边保留构图。
- 尾接续/闭环校准改为严格同相位（0..4）9 通道光度 + 末端全 24 通道全局对齐，以及宏观 2D 光照场和结构/运动双门控的中尺度局部色差收敛；同时收紧左缝保护（短前缀禁用左端加噪、光影与特征护盾从左缝平滑起坡），避免桥接首尾发色、主体亮度与动作跳变。
- 频谱/光度根锚定校准改为跨周期步进连续线性插值，单步 `p0` 帧跟随相邻 `p1..4` 修正曲线，减少开启 `spectral_clamp_strength` 时的 17 帧周期亮度轻闪。
- 含外部参考视频（`ref_video` / `ref2va`）的续写镜头启用 `Deep Sink` 时，自动跳过 FL2VA `cond` 静态关键帧注入（保留频谱限幅、DiT 护盾与尾噪增强），避免镜头末尾姿态吸附回首段参考帧。

### v2.5.1 · 修复接续亮色漂移与闭环接缝

- 按实测 `minimax_h3_video_vae_fp16` 响应修正了 H3 视频色彩通道权重，并去除纯参考图模式下的全局背景色均值偏移。
- 尾接续/闭环模式现在会正常挂载防劣化、目标端光影权重与端点亮色渐变校准；`Fixed Shot Keystone` 补上了采样后的根锚定光度校准。
- 尾接续右侧锁定上下文上限从 22 帧提升至 39 帧（不超过目标片段可用长度），闭环导出时自动补入首尾缓冲帧一起解码再裁切。
- `spectral_clamp_strength` 默认值调整为 `0.0`（可按需开启）。

### v2.5.0 · 将已有视频导入为镜头

在 **MiniMax H3 Clip Bin Tree Picker** 中选择视频，点击 **确认入库**。默认选择整段视频。插件分块编码画面和声音，最终保存为**一个镜头**，自动选中后即可续写。

![在镜头树左侧栏导入视频，拖动 IN 选择片段，入库后双击镜头查看分辨率](assets/readme/import-video-zh.gif)

*动图使用示例项目演示实际镜头库界面，编码进度为模拟数据。*

**首次接线**　将支持编码的 H3 视频 VAE 接到 `video_vae`，音频 VAE 接到 `audio_vae`。可以复用工作流里的加载器。即使素材无声，也要连接音频 VAE。请确保环境中有 `ffmpeg` 和 `ffprobe`。

1. **选择镜头位置。** 滚动到镜头库左侧栏底部，点击「＋ 导入视频」创建独立镜头。要接在已有镜头后面，右键点击树中的目标镜头，按切镜关系导入。
2. **选择文件和区间。** 拖入或选择文件。浏览器能预览时，可拖动 **IN / OUT** 只取一段。检查预计入库区间，按需修改镜头名称或取消「保留原声」。无声或静音素材会编码为静音音轨。
3. **确认并查看。** 点击「确认入库」。导入任务单独排队，不触发采样器。完成后双击镜头树中的新镜头画面，在详情右栏查看「视频分辨率」。

**为什么入库时长可能略短？** 画面转为 24 fps 后，插件从选区开头裁去最多 16 帧，让帧数符合 H3 时间网格并保留片尾。动图中选取 12 秒视频的最后 10 秒，240 帧对齐后保留 226 帧，约 9.42 秒。选区至少需要 5 帧。

**分辨率** 默认自动匹配父镜头或项目已有的 H3 镜头。也可以选「原片尺寸」、常用长边或自定义长边，短边按原比例计算。画面完整保留，按需居中补黑边。例如 16∶9 素材选择长边 1280，画面为 1280 × 720，补边对齐后入库为 1280 × 736。整链导出建议保持各段入库尺寸一致。

完整原片保存在 ComfyUI 的 `input/minimax_import`，镜头库另存选区预览和音视频 Latent。

### v2.4.0 · 指定尾部上下文（首尾接续 / 闭环 / 尾锁新片头）

在续写、分叉或生成独立新片头时，可以直接把即将生成的片段**片尾锁定到媒体库中任意镜头的片头**，在 **Native Masked AV** 模式下一次采样实现双端或尾端无缝衔接：

![指定尾部上下文：跨支线首尾接续、首尾闭环循环与尾部固定新片头操作演示](assets/readme/tail-context-zh.gif)

- **典型应用场景**：
  1. **创建无缝循环视频（首尾闭环）**：把右侧端口拖回当前镜头片头，让生成片段从片尾自然过渡回第一帧，轻松做出可直接循环播放的**动态壁纸、直播/舞台背景、商品展示或氛围短片**（注：导出循环 1 遍时 `VHS_VideoCombine` 的 `loop_count` 请保持 `0`）。
  2. **跨支线串联两个满意镜头**：两条不同支线各拍出一段高光画面（如 Shot 201 与 Shot 17）时，直接从前者连到后者，自动生成中间的运镜/动作过渡桥段，完成后可跨支线一键连续导出。
  3. **倒推开场与前传（尾部固定新片头 / 新场景）**：先抽到了满意的高潮或定格画面，却想在它前面补一段「铺垫开场」或「切镜转场」？切到 **独立新片头** 或 **切镜新场景**，把右侧端口连到该镜头片头，即可零左端上下文、让新开篇自然落位到既有镜头。
  4. **中段截断直连**：可与「中段截断分叉」叠加使用——从某段镜头中途剪开，直接无缝接向另一段镜头，跳过不满意的后半段。
- **三种交互方式**：支持在关系树画布**直接拖线磁吸**（边缘自动滚屏）、点击右侧端口进入**画布点选模式**（`Esc` 取消），或在侧边栏 **「🔗 尾部上下文 (首尾接续)」** 下拉框中直接选择与取消（关系树 / 卡片流通用）。

### v2.3.1 · 片段命名与剪辑串联

- 在卡片流或关系树中点击片段名称即可改名。搜索支持新名称和原标签，旧工作流仍可沿用原标签定位片段。
- 详情窗采用左侧视频、右侧信息的布局，提示词可直接查看和复制。「剪辑串联」固定在右栏顶部，切镜顺序支持重置到首次手动调整前的位置。无缝续写片段会显示生成时的前置镜头。

### v2.3.0 · 可配置媒体库目录

- 媒体库根目录可通过插件目录下的 [`clip_bin_config.json`](clip_bin_config.json) 配置：留空沿用默认 `Output/minimax_h3_bins`，支持绝对/相对路径，Windows 单反斜杠自动兼容，Linux 使用 POSIX 路径；
- 目录切换只通过本地配置文件完成，不暴露网页/HTTP 修改入口，并收紧资源读取、镜头删除与时间线视频校验；
- 修复项目选择器长项目名溢出、面板超高与「+ 新建」按钮样式缺失。

### v2.2.0 · 双端重生成

中间某段需要重做时，可以保留原版，让新版接回同一个后续镜头。

![Shot 9 的重生成入口与两条虚线，分别连接 Shot 8 片尾和 Shot 10 片头](assets/readme/two-sided-retake.png)

1. 在关系树里把鼠标移到 **Shot 9** 的小卡片上，点击 **「重生成」**。如果有多个可接回的镜头，在侧栏选好目标并确认。
2. 两条虚线表示采样时锁定的音视频上下文，即 **Shot 8 的片尾**和 **Shot 10 的片头**。保持 **Native Masked AV** 模式，改好 Shot 9 的提示词后正常排队。
3. 保存后，直接点 **「原版」** 或 **「新版」** 卡片。蓝线会经过所选版本，从同一个 Shot 10 接到末段。确认路线后点 **「仅导出」**。

---

## 🧠 工作原理

<details>
<summary><b>为什么「组合 Latent 连续解码」能解决大部分劣化？</b></summary>

> 特别感谢 [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) 在 [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 中提出的深刻洞见与核心架构建议，直接促成了 v2.0 的连续解码重构。

在传统长视频分段续写中，**大部分肉眼可见的劣化（段首模糊、色偏跳变、细节漂移、背景呼吸感、音频衔接爆音）并非完全来自 DiT 采样本身，而是来自「逐段独立 VAE 解码」**：

- **因果 3D 视频 VAE 的冷启动边界效应**：MiniMax H3 的视频 VAE 依赖前序时间步的因果卷积特征缓存。每段单独从零状态解码时，段首若干帧缺少真实历史上下文，重建质量明显偏软、亮度/色温易偏移，拼接后形成周期性接缝。
- **BigVGAN 音频 VAE 的切片断层**：独立解码音频片段会在接缝处产生相位不连续、能量台阶或轻度爆音。

**v2.0 的核心解法——先在 Latent 空间组合，再连续解码：**

1. **整链 / 区间组合连续导出（`Clip Bin Lineage Decode`）**：自动识别每段真实重叠帧（兼容 `5 / 22 / 39f` 混合链），先在 **AV Latent 空间**将整条故事线或选定区间无损拼接成一条完整连续的 Latent，再执行**单次连续视频 VAE 解码** + **BigVGAN 分块 Halo 音频解码**（`256 core + 32 halo` ticks + 全局峰值归一化）。视频 VAE 全程保持连续因果状态，段与段之间不再有冷启动接缝。
2. **实时采样单段合并解码（`Context AV VAE Decode`）**：即使在逐段创作预览阶段，也自动把**完整上一段 Latent**拼在当前段之前合并解码，再精准裁切出当前段新增音画——让实时预览与最终成片同样摆脱首帧冷启动劣化。

</details>

<details>
<summary><b>v2.1.0 核心亮点：60s+ 防劣化引擎与锚点预设</b></summary>

- **一镜到底 60s+ 防劣化引擎（默认开箱启用，零切镜风险、无额外 NFE）**：
  - **Shift 免疫双尺度频谱限幅 + 3D RGB `p95/p15` 白点/阴影锚定 (`spectral_clamp_strength`，默认 `0.0`)**：将去噪窗改为与 `sigma_shift_video`（如 `12.0`）解耦的归一化步进窗（末步严格跳过），新增 `3×3 + 5×5` 双尺度平坦区高频限幅；同时按实测 `minimax_h3_video_vae_fp16` 响应建立的 24ch→3D RGB 线性子空间伪逆在环内与 `OUTER_SAMPLE` 锚定高光 `p95` 白点与单向阴影底 `y_p15`（不动其余 21 维几何/纹理通道、不触碰发丝五官，真实切景自动绕行）；
  - **接缝护盾光影层注意力倾斜 (`ref_lighting_balance`，默认 `x1.6`)**：在 H3 光影/肤质层（blocks 31–47）自动保护接缝首步（前 4 帧 100% 锁定前段构图与运动轨迹防跳切），其余新生成视频帧 Query 守恒迁回高清 `ref_img`（及 `Deep Sink` 锚点），不稀释文本与音频；
  - **DiT 隐层质感护盾 (`dit_feature_guard`，默认 `0.55`)**：在 blocks 26–47 对继承前缀隐特征施加渐进空间高频阻尼，柔化历史微斑且无跨构图色偏；
  - **实测表现（12 段 / 61.1s 一镜到底连续续写，`shift=12`、`CFG=1`）**：在测试配置（`Off + aug 0.0 + 0.55 / 0.55 / x1.6`）下接缝跳变较外部锚点降低约 6 倍（`seam ≈ 0.010–0.017`）、单段速度提升 ~15%，第 12 段（61.1s）白背景 `BG_RGB=(0.917,0.917,0.909)` 与背景斑驳 `0.00155` 均持平或优于首段，老 Clip Bin 项目自动向上追溯首段补齐基线。
- **首段锚点体系与三个开箱预设**：
  - **⚡ 一镜到底 ★（默认推荐）**：`Off` + `aug 0.0` + `0.0 / 0.55 / x1.6`，适合一镜到底及带 `ref_img` 的 60s+ 续写；
  - **🌊 无图 60s+ (`Deep Sink (60s+ 相对锚定)`)**：面向无 `ref_img` 的纯文生视频长续写，自动从首段抽取 4 点远/中/近景干净帧、按接缝帧 `8×8` 低频轮廓相似度匹配同景别锚点，以恒定 `51f` 相对 RoPE 间距挂接（永不触碰 362f 上限），配合每步独立随机的阶梯加噪 `0.05`；
  - **🎯 固定机位 (`Fixed Shot Keystone`)**：适合三脚架固定机位长接力（Slot 0 替身 + 后半程 Late Lock Tail Capstone + 光影层平衡 + 5-step Join Match + `aug 0.08`）；`Origin 1f (Global RoPE)` 保留供 15s 内全局坐标运镜选用。
- **2D Canvas 故事板工作台**：
  - **✂️ 切镜新场景（Scene Cut）**：点击即在前镜之后零画面继承开拍新场景，拍完自动切回「⚡ 自动续写」；详情弹窗支持事后调整前后串联顺序，一键导出全片时按 `scene_cut` 自动分场景连续 VAE 解码并执行 0 帧硬切 + 2ms 音频微淡入拼接；
  - **[从片段中间裁剪接续](docs/USER_GUIDE_CN.md#从片段中间裁剪接续)**。拖动左栏滑块或在预览中选切点，保留前半段，生成新结尾。原片完整保留。
  - **⏳ 即将生成虚拟占位**：关系树与卡片流同步显示虚线占位卡与连线（`续写 / 分叉 / 切镜 / 新片头 / 拦截` 五态），切换模式自动平滑居中聚焦。
- **可视化 Studio 续写配置面板**：`MiniMax H3 续写配置` 重构为「场景预设胶囊 + 帧数筹码 + 折叠音画抽屉」紧凑卡片；全面支持 **简体中文 / English** 跟随 ComfyUI 自动切换。
- **组合 Latent 连续解码（v2.0 基石）**：通过 `Clip Bin Lineage Decode`（整链/区间组合解码）与 `Context AV VAE Decode`（单段自带完整上文合并解码），消除冷启动边界模糊、亮度跳变、细节漂移与音频爆音。

</details>

---

## 🔀 工作流一览

![生成与仅导出两条流程](assets/readme/workflow-zh.svg)

---

## 🧩 核心节点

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
| [`MiniMaxH3_LatentChain_ContinuousDecode.json`](examples/MiniMaxH3_LatentChain_ContinuousDecode.json) | 轻量独立全量导出（无 DiT） |
| [中文节点指南](docs/USER_GUIDE_CN.md) · [English Node Guide](docs/USER_GUIDE_EN.md) | 图解续写、重拍、导出和节点接线 |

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
python -m unittest tests/test_anchor_sink.py tests/test_h3_grid.py tests/test_latent_stitcher.py tests/test_nodes_and_pipeline.py tests/test_clip_bin.py tests/test_clip_bin_api.py tests/test_clip_bin_storage.py tests/test_regressions.py -v
node tests/test_clip_bin_frontend.cjs
```

</details>

---

## 🙏 致谢与许可证

特别感谢以下贡献者与开源项目的启发和参考：

- [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) — 在 [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 中精准指出分段 VAE 解码接缝与冗余模块问题，并提出**多窗口 Latent 拼接后单次连续解码**的核心优化思路
- [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)（H3 时空周期网格对齐与 5/3 音画比例）
- [Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite)（Native Masked AV 原生双流遮罩思路）
- [sfumato-ai/tela](https://github.com/sfumato-ai/tela)（多窗口连续解码与 BigVGAN 分块 Halo 音频解码参考）

本项目基于 [MIT 许可证](LICENSE) 开源。
