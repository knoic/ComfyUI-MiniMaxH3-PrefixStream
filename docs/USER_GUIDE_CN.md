# MiniMax H3 续写图解 · v2.8.0

[English](USER_GUIDE_EN.md) · [提示词指南](PROMPT_GUIDE_CN.md) · [安装](../README.md#-安装与验证) · [生成第一段](#生成第一段) · [选镜头](#选镜头) · [裁剪接续](#从片段中间裁剪接续) · [重拍](#重拍中间一段) · [导出](#导出成片) · [核心节点与接线](#核心节点与接线)

**生成新片段**用 ComfyUI 的排队按钮。**把已有片段合成视频**，点故事板左下角的「仅导出」。

![生成时由采样器生成新片段，分别预览和归档。仅导出时直接合并所选片段。](../assets/readme/workflow-zh.svg)

## 生成第一段

将[完整工作流](../examples/MiniMaxH3_PrefixStream_v1.0.json)拖进 ComfyUI，选好 H3 模型、文本编码器、视频 VAE 和音频 VAE。示例还用到了 VideoHelperSuite、KJNodes 和 LayerStyle。

1. 在故事板左上角新建项目，选**自动续写**。
2. 在续写配置中选**一镜到底**，重叠帧数先用 **39**。写好开场提示词，排队一次。
3. 第一张卡片出现后，选中它，写下一步动作，再排队一次。两张卡片之间会出现连线。

**怎么选预设？** 新建续写配置节点默认选中 **一镜到底（One-Take）**（旧工作流保留已保存的模式）：

| 预设 | 适用场景 | v2.8.0 防劣化组合 |
| :--- | :--- | :--- |
| **一镜到底（默认推荐）** | 普通运镜、多场景长镜或带参考图续写 | 门控 `RefreshV2` + `Ref2V-Latent` + 采样内 `Uni21D` + 闭环 21D + `3D-RGB (1.0, ramp=4)` |
| **无图 60s+（Deep Sink）** | 无参考图纯文生视频长链续写 | 恒定 `51f` 相对 RoPE + `Ref2V-Latent` + 闭环 21D + `3D-RGB (1.0, ramp=4)`（`tail_noise_aug=0` 时启用 `Uni21D`） |
| **口播模式（Talking Head）** | 单人近景讲话（建议重叠 39 帧） | 静默窗 `RefreshV2` + `PhaseDrift C` + `Ref2V-MultiKey` + `Uni21D` + 闭环 21D + `3D-RGB (1.0, ramp=4)` |
| **轻量模式（Off / Light Guard）** | 完全保留父段历史、追求零额外显存/Token | 零开销闭环 21D + `3D-RGB (1.0, ramp=4)`（无 `RefreshV2` / `Ref2V` / `Uni21D`） |

无需再额外接 Refresh 节点。当接入外部 `ref_video` 或手动开启 `spectral_clamp_strength > 0` 时，自动跳过上述闭环 21D / `3D-RGB` 根锚定（`Ref2V-Latent` 也会在接入外部 `ref_video` 时跳过）。[口播与刷新说明](REFRESH_V2_CN.md) · [Ref2V-Latent 与闭环 21D 锚定](REF2V_LATENT_REFRESH_CN.md)

<a id="one-take"></a>

## 一镜到底 · 智能刷新（新节点默认）

新建配置节点默认启用「一镜到底」（或在首段防劣化策略中选「智能刷新」）。用 Picker 选择真实父段，建议先用 39 帧重叠。之前保存为「关闭（Off）」的流程不会自动切换预设，但仍会自动获得零开销的闭环 21D + 3D-RGB 光度根锚定保护。

每段采样前，应用器比较当前场景首段和实际交接历史。只有通道偏移足够大、多个时间位置的变化方向一致、构图接近且近期运动平稳，才按噪声调度刷新较早的历史。末两步和音频仍取自父段。此模式不做口播的预测漂移校正，也不额外调用生成模型，同时叠加 `Ref2V-Latent`、`Uni21D` 与 v2.8.0 闭环 21D + `3D-RGB (1.0, ramp=4)`（大拉远景别触发双保护自动衰减旁路）。

有视频参考、重叠不足 22 帧、首段太短或缺失、历史加噪、频谱校正或上下文去噪开启时，跳过时间轴内的智能刷新；其中外部参考视频也会同时跳过末尾 `Ref2V-Latent` 追加（`target_t <= 42` 时追加 12 步、`target_t > 42` 时追加 7 步干净首段潜变量）。闭环、双端重生成、遮罩编辑沿用各自路径。切镜时请明确创建新场景。判断只读取已生成画面，无法预知下一段提示词里的转场。

控制台 `[One-Take] refresh=True` 表示选中刷新。当前试验阈值为漂移 RMS ≥ 0.15、方向相似度 ≥ 0.80、构图相似度 ≥ 0.90、近端同相位相似度 ≥ 0.93。阈值按少量 H3 素材校准，无法保证识别所有运镜。若要完全保留父段历史，选「关闭」。

<a id="talking-head"></a>

## 口播模式

[下载黄蓉 50 秒演示视频](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/download/v2.7.0/HuangRong_50s.mp4)。想检查跨段动作，可以从 36 秒开始看，手掌会贴着脸颊跨过下一处接缝。

1. 更新插件、重启 ComfyUI 并刷新浏览器。用原来的 Clip Bin 工作流，在续写配置选「口播模式」，重叠选 39 帧。已有固定机位配置会保留旧逻辑，需要手动切换。
2. 首段照常生成。续写时在 Picker 选中要接的父段，写下一句台词和动作。应用器自动沿当前分支查找场景首段。若要跨段保持姿势，在下一段提示词里接着描述这个姿势。
3. 每次只生成下一段。完成后选末段，连接音视频 VAE，用「仅导出」连续解码。演示每窗 158 帧，从第二段起每次增加 119 帧，十段共 1,229 帧，截取前 1,200 帧即 50 秒。

**兼容范围**　Euler 支持自适应漂移校正，其他采样器仅刷新历史。只有 5 帧重叠、找不到场景首段或首段头部已裁切时跳过刷新。独立的 Refresh V2 节点供高级调试使用，勿与口播预设叠加。大幅运镜或换人时建议切镜或改用「一镜到底」。

**口播开头/尾部防胡话建议**　v2.8.0 已在 `Talking Head` / `One-Take` 的 `Auto` 音频模式（无外部 `ref_audio`）下默认尊重 `audio_feather_ticks = 0`（取消隐式 4 tick / 100ms 边界重绘），并为 `RefreshV2` 自动启用静默首段窗口择优（`select_quiet_window`），降低视频前缀替换与父段人声音频前缀的唇音冲突。写提示词时仍建议让台词长度匹配新增时长（119 新增帧约 5 秒）；若某段台词偏短，请在句尾显式写明「自然闭嘴停顿/保持安静」，避免模型在尾部空白处自行填充胡话。更多写法模板与实测范例见[接续提示词编写指南](PROMPT_GUIDE_CN.md)。

## 选镜头

![故事板中蓝线连接 Shot 2 和 Shot 8，左下角显示仅导出 2 段](../assets/readme/storyboard-tree-zh.jpg)

图中选中了 **Shot 8**。蓝线表示当前路线 **Shot 2 → Shot 8**。此时点击「仅导出」会得到这两段。虚线框表示下次排队会在哪里生成新片段。

| 想做什么 | 怎么操作 |
| --- | --- |
| 试另一个结尾 | 选中较早的卡片，改提示词再排队。原分支会保留。 |
| 保留前半段，换个结尾 | [从片段中间裁剪接续](#从片段中间裁剪接续)，原片完整保留。 |
| 从全景切到特写 | 选中全景，点「切镜新场景」再排队。新镜头紧接全景，画面和声音重新生成。 |
| 另起一条故事线 | 选「独立新片头」。新片段与原路线分开。 |
| 给镜头改名 | 点击片名，输入 `S02_SH03_A`，按 **Enter**。清空后保存可恢复原名。 |
| 调整切镜顺序 | 双击卡片，在「剪辑串联」里选择前一个镜头。无缝续写段的前一个镜头固定。 |

## 从片段中间裁剪接续

比如人物转身后动作走样了，就从转身前一刻接着拍。**原片完整保留，只有新分支会跳过旧结尾。**

![在约 3 秒处接续，原片保留全部 124 帧，新分支保留前 73 帧并接上新内容](../assets/readme/mid-clip-zh.svg)

1. **选切点**。选中卡片，拖动左栏「下一段从哪接续」滑块。也可以双击卡片，暂停在想保留的位置，点击「从 3.0s 处续写」。按钮上的时间会对齐到最近的可用切点。
2. **生成新分支**。确认左栏显示的接续时间，修改提示词，正常排队。排队前想取消裁剪，点「回到片尾」。
3. **导出新结尾**。选中新生成的卡片作为终点，确保导出范围包含原片，再点「仅导出」。原片的画面和声音都会在切点接上新段。

## 重拍中间一段

![重拍 Shot 9 时，两条虚线分别连到 Shot 8 的片尾和 Shot 10 的片头](../assets/readme/two-sided-retake.png)

1. 鼠标移到 **Shot 9**，点「重生成」。如需选择接回的片段，选 **Shot 10**，点「使用两端上下文」。
2. 确认两条虚线连到 **Shot 8** 和 **Shot 10**。使用 **Native Masked AV**，改写 Shot 9 的提示词后排队。
3. 保存后点「原版」或「新版」切换，确认蓝线经过想保留的版本。

## 二采（放大精修 / 分段采样）

![MiniMax H3 二采三种模式、双文件隔离续写、叠卡对比与一键补二采演示](../assets/readme/two-pass-zh.gif)

支持零冗余多模式接法，旧版单采工作流完全兼容：

- **同分辨率二采（零新增节点）**：复用现有 `Continuation Applier`，将调度用 `SplitSigmas` 拆分为一采/二采两段即可；所有 `OUTER_SAMPLE` 锚点仅在 `sigma_end = 0` 的终采阶段执行，避免中段误校正。
- **二采 3 种模式示例工作流（均采用单总线 + 单归档器 5 区布局）**：
  1. **模式 1（默认推荐）[`MiniMaxH3_PrefixStream_TwoPass.json`](../examples/MiniMaxH3_PrefixStream_TwoPass.json)**：完整一采 `1→0` + 超分重加噪二采。`MiniMaxSecondPassPrepare` 自动落库干净一采 `latent.safetensors`，`Auto` 锁音频专注细化画面；支持左侧 `1采草稿 / 1+2采高清 / 补跑2采` 切换。
  2. **模式 2（LBH / Spark-H3 极速截断超分）[`MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json`](../examples/MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json)**：`BasicScheduler(8步)+SplitSigmas(4)` 取 `denoised_output`（干净 `x0` 预测）超分后接 `ManualSigmas (0.9035→0.0)` 重加噪音画联合精修。自动跳过半成品落库，最终由归档器同时保存高清 `pass2_latent.safetensors` 并派生收敛后的低清 `latent.safetensors`。
  3. **模式 3（严格连续切分 / Warmup 换模）[`MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json`](../examples/MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json)**：`SplitSigmas` 切分 `1→0.x` 与 `0.x→0`，二采接 `DisableNoise` 同分（`upscale_factor=1.0`）续跑并可挂 `pass2_model` 换模。自动跳过带噪中间态落库，并禁用 `pass1_only / pass2_only` 强拆以防解码纯噪点。
- **二采清晰度调度建议（`ManualSigmas`）**：
  - H3 默认 `shift=12`，`BasicScheduler(simple, 4, 0.45)` 实际输出 `[0.9231, 0.8780, 0.8000, 0.6316, 0.0]`，低噪细节段只剩 1 步易偏软发糊。
  - 推荐改用 `ManualSigmas` 补出低噪步：`0.9035, 0.8000, 0.6316, 0.3158, 0.0000`（1.5× 放大同耗时）或 `0.8500, 0.6800, 0.4200, 0.2000, 0.0000`（偏保构图提锐）。
- **双端口三方兼容**：媒体库 `Latent`（槽位 0）严格输出纯净一采，`二采 Latent`（普通 Picker 槽位 7、TreePicker 槽位 8）输出二采高清（无二采自动回退一采），方便单独接给任意三方节点。
- **卡片叠层翻转、按需对比与一键「↑ 补2采」**：
  - 左侧自动显示 **`1采草稿` / `1+2采高清` / `补跑2采`**、卡片 `1采 / 2采 HD` 角标与筛选。
  - `2采 HD` 卡片为叠卡显示，点击右下 **`⇄`** 或左上露边即可翻转查看底卡，点右上角标直接进入卷帘/并排对比（一采默认仅存 Latent 省磁盘，详情页支持一键按需解码）。
  - **一键补二采**：当工作流中存在活跃的 `MiniMaxSecondPassPrepare` 且非遮罩模式、非 `split_warmup` 镜头时，**悬停任意仅 `1采` 卡片右上角角标即变为青绿色「↑ 补2采」按钮，单击直接切换为 `补跑2采` 并锁定该镜头（排队即原地升级，无需去左栏切换；再次点击取消并恢复 `1+2采高清`）**。
- **音频策略 `Auto`**：一采已收尾到 `sigma = 0` 时自动锁定全部一采音频专注细化画面；`SplitSigmas` 中段分拆时继续音画联合去噪。

## 导出成片

已有项目也可以直接打开[独立导出工作流](../examples/MiniMaxH3_LatentChain_ContinuousDecode.json)，选好项目和两个 VAE。先选终点，再按需设置起点。

| 想导出的片段 | 选中 | 起点操作 |
| --- | --- | --- |
| Shot 2 → 8 → 9 → 10 | Shot 10 | 如设过起点，点「恢复全链」 |
| Shot 8 → 9 → 10 | Shot 10 | 在 Shot 8 上点「起点」 |
| 仅 Shot 9 | Shot 9 | 在 Shot 9 上点「起点」 |

核对左下角的片段数，点**仅导出**。示例中的 Video Combine 会按 24 fps 保存 MP4，整个过程无需重新采样。新续写会自动按全局整数 Audio Tick 网格与亚 tick RoPE 相位对齐音画；旧项目连续导出时若检测到累积漂移，会自动做分段微重采样对齐。

## 无缝闭环与 v2.11.0 兼容性补充

- **`loop_mode`（`MiniMaxPrefixCacheConfig` 末尾新增可选参数）**：同场景首尾闭环默认使用 `Seamless Loop`（单次原生 K-steering，不影响旧工作流预设参数）；`Original` 保留旧版路径，`Mask` / `Mask + Keyframe` 冻结片头并可选锚定精确回环帧。
- **`repair_loop_seam`（`MiniMaxClipBinLineageDecode` 末尾新增可选参数）**：默认开启，仅对完整同场景闭环执行光流/光度首尾平滑与局部切片 WSOLA 音频收尾（非闭环自动跳过）。
- **新增节点**：`MiniMaxLoopTakeSelector`（在裁切前结合画面与音频潜空间接缝误差择优 2–4 个闭环末段）；`MiniMaxClipBinLoopRefineDecode`（非破坏性双端环缝重绘导出，无音轨闭环自动安全占位）。
- **注意力后端与时间轴**：全部注意力钩子统一经 `optimized_attention_override` 链式接入（详参 [ATTENTION_COMPAT_CN.md](ATTENTION_COMPAT_CN.md)）；`v2.11.0` 冻结防劣化算法与默认参数（沿用 `v2.10.0`），并加固时间轴并发锁、原子 MP4 导出、前端 `Map` 连线兼容与 `disk_stream` Windows `ffmpeg` 回退。

<details>
<summary>更换媒体库目录</summary>

媒体库默认在 ComfyUI 输出目录的 `minimax_h3_bins` 下。要保留旧项目，先将目录内容复制到新位置。在插件的 [clip_bin_config.json](../clip_bin_config.json) 中填入新路径并刷新媒体库。

```json
{ "clip_bin_dir": "D:/MiniMaxMedia" }
```

成片的保存位置在 Video Combine 中设置。

</details>

## 核心节点与接线

假设从 Shot 9 续写 Shot 10，目标 124 帧，其中 39 帧沿用上一段。采样器的完整输出同时接到 **④ 解码器**和 **⑤ 归档器**。解码器只预览新增的 85 帧，归档器保留完整结果，供下次续写和导出。

![六个核心节点的输入和输出，从选中 Shot 9、设置重叠到预览、保存 Shot 10，再导出 Shot 8 到 10](../assets/readme/core-nodes-zh.svg)

图中只标出主要端口。示例已接好线。自建工作流时，① 也可以换成默认显示卡片流的「媒体库选择器」。

<details>
<summary>展开查看端口对照表</summary>

| 来源 | 接到 |
| --- | --- |
| H3 模型、`MiniMaxH3ReferenceToVideo` 的 `positive` 和 `LATENT` | 续写应用器的 `model`、`conditioning` 和 `target_latent`，依次对应 |
| 续写配置的 `cache_config` | 续写应用器的 `cache_config` |
| 媒体库选择器的 `latent` | 续写应用器的 `context_latent` |
| 续写应用器的 `model` 和 `conditioning` | BasicGuider 的同名输入，模型也接 BasicScheduler |
| 续写应用器的 `masked_latent` | SamplerCustomAdvanced 的 `latent_image` |
| 采样器的 `output` | 同时接上下文音视频解码的 `curr_latent` 和媒体库归档器的 `latent` |
| 选择器的 `clip_context` | 同时接上下文音视频解码和归档器的 `clip_context` |
| 上下文音视频解码的 `images` 和 `audio` | 预览用的 Video Combine，同时把 `images` 接到归档器的 `images` |
| 预览 Video Combine 的 `Filenames`、本段提示词文本 | 分别接归档器的 `video_file_name` 和 `prompt` |
| 选择器的 `lineage` | 媒体库主线一键无缝导出的 `lineage` |
| 主线导出的 `images` 和 `audio` | 另一个负责保存成片的 Video Combine 或其他视频输出节点 |

预览和导出都要有声音时，给两个解码器都接上 `video_vae` 和 `audio_vae`。归档器的 `latent` 直接接采样器的完整输出。

</details>

<details>
<summary>致谢与参考</summary>

- **[@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini)** — [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 深入指出分段 VAE 接缝问题并提出多窗口 Latent 组合连续解码的核心思路。
- **[ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)** — H3 时空周期网格对齐与 5/3 音画比例参考。
- **[Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite)** — Native Masked AV 双流遮罩思路参考。
- **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)** — 多窗口连续解码与 BigVGAN 分块 Halo 音频解码参考。

</details>
