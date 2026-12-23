# 长视频续写劣化分析：从 VAE 连续解码到闭环 21D 锚定（v2.0 – v2.8.0）

[English](DEGRADATION_ANALYSIS_EN.md)

在 MiniMax H3 长视频续写中，常见的画质与音质劣化可分为两类：
1. **解码边界劣化（v2.0 已大幅解决）**：段首画面模糊、亮度/色温跳变、背景呼吸感、音频衔接爆音。
2. **生成反馈漂移（DiT 采样侧）**：多轮续写后皮肤出现斑点、纯色背景出现斑纹或细节逐渐变粗。

本文记录两类问题的根因、v2.0 的核心解决方案以及针对 DiT 侧纹理漂移的排查路径。

---

## 一、v2.0 核心突破：组合 Latent 连续解码消除大部分劣化

> 特别感谢 [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) 在 [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) 中对分段 VAE 接缝问题的指出，以及 [sfumato-ai/tela](https://github.com/sfumato-ai/tela) 在多窗口连续解码与 BigVGAN 分块 Halo 解码上的参考。

### 为什么逐段独立解码会产生严重劣化？

- **视频侧（因果 3D VAE 冷启动）**：MiniMax H3 视频 VAE 依赖前序时间步的因果卷积特征状态。每段单独从零状态解码时，段首若干帧缺少历史时间上下文，重建细节偏软、亮度/色调易漂移，多段拼接后在每个接缝处形成明显断层。
- **音频侧（BigVGAN 切片断层）**：每段独立解码音频并在波形域拼接，容易在接缝处产生相位跳变、能量台阶或轻度爆音。

### v2.0 的两层组合解码方案

1. **整链 / 区间组合连续导出（`MiniMax H3 Clip Bin Lineage Decode`）**：
   - 自动识别故事线中每段的真实重叠步数（兼容 `5 / 22 / 39f` 混合链），先在 **AV Latent 空间**无损拼接成完整连续的长 Latent；
   - 视频侧执行**单次连续 VAE 解码**，因果卷积状态全程贯通，彻底消除段间冷启动边界；
   - 音频侧采用 **BigVGAN 分块 Halo 解码**（`256 core + 32 halo` ticks，裁掉边缘光晕后精确拼接，最后做全局峰值归一化），兼顾长音频显存可控与零接缝爆音；
   - 即使仅导出单段，也自动携带前后相邻片段作为上下文 Halo 合并解码再裁切。
2. **实时采样单段合并解码（`MiniMax H3 Context AV VAE Decode`）**：
   - 在每段采样完成后的预览环节，自动把**完整上一段 Latent** 拼在当前段之前合并解码，再按 `session` 精确裁切出本段新增音画，让实时预览也摆脱冷启动边界劣化。

---

## 二、DiT 采样侧的纹理漂移：误差怎样传播

消除 VAE 解码边界劣化后，若在超长链（5 段以上）中仍观察到皮肤斑点或纯色背景斑纹，则应重点排查 **DiT 采样侧的空间纹理误差反馈累积**。

可用局部近似 `下一段误差 ≈ A × 历史误差 + 本轮新误差` 理解：
- 在 Latent 空间直接复制上一段尾部避免了重复 VAE 编码，但复制的 Latent 本身可能已包含本轮采样的轻微高频纹理偏差；
- 原生硬遮罩保证前缀数值不被篡改，但不等于让模型识别并消除前缀中已有的微小斑纹；
- 固定原始图片参考（`minimax_refs` / `identity_latent`）主要维持长期身份与外观一致，不能保证逐像素消除生成反馈累积。

相关学术参考：[Self Forcing](https://arxiv.org/abs/2506.08009) 与 [Stable Video Infinity](https://arxiv.org/abs/2510.09212) 均指出“干净训练历史”与“有误差生成历史”之间的分布差异是自回归长视频漂移的核心原因。

---

## 三、逐项排查矩阵

| 候选原因 | 排查与区分方法 |
| :--- | :--- |
| **分段独立 VAE 解码（已可通过 v2.0 解决）** | 确认工作流已切换至 `Context AV VAE Decode`（预览）与 `Clip Bin Lineage Decode`（导出），避免旧版逐段 `VAEDecode + TrimPrefix` 拼接。 |
| **历史纹理误差反馈累积** | 从同一干净首段分支，观察 5 段以上的平坦纯色背景或同一部位皮肤是否逐轮变粗。 |
| **少步蒸馏 / Turbo LoRA 纹理偏差** | 固定源片段、参考图与种子，对照原生标准步数模型与加速 LoRA；不要混用不匹配的采样步数/CFG。 |
| **动作 / 深度参考时间错位** | 例如 124 帧片段 + 22 帧重叠时，下一轮参考窗口应从第 102 帧而非第 124 帧起算，保证 RGB / Depth / Audio 同一时间窗。 |
| **视频二次压缩或展示缩放** | 对比未压缩 PNG 与最终 MP4；若 PNG 本身已有斑纹，则与视频编码器无关。 |
| **量化精度影响** | 同参数下对比不同量化版本权重；注意本插件不启用 DiT KV 缓存，问题与 KV 量化无关。 |

---

## 四、内置的对照实验与诊断工具

### 1. 软前缀遮罩实验（`video_context_denoise`）

在 `MiniMax H3 Continuation Config` 中提供可选实验参数 `video_context_denoise`（默认 `0.0`，保持原生硬冻结）：
- `0.0`：视频前缀遮罩为 0，完全冻结；
- 大于 `0.0`（如 `0.03 / 0.06`）：对视频前缀施加轻量软遮罩，允许模型对继承历史做微幅修正（音频遮罩保持独立不受影响；H3 内部按 `1/256` 粒度量化遮罩）。

> 该参数仅作为单变量对照实验入口，过高的值可能削弱前后衔接连续性。

### 2. 续写段专用纠偏模型（`continuation_model`）

`MiniMax H3 Continuation Applier` 提供可选输入 `continuation_model`：首段仍使用主 `model`，仅在存在 `context_latent` 的续写段自动切换为 `continuation_model`。可通过原生 `LoraLoaderModelOnly` 挂载社区抗过烧/纠偏 LoRA（例如 [H3 Anti-Burn LoRA](https://huggingface.co/Imagineer13/H3-Anti-Burn-LoRA)）并做同源对照验证。

### 3. 局部频段漂移测量（`tools/analyze_texture_drift.py`）

读取原始导出的 PNG，测量相同 ROI 的亮度与色度空间频段能量（`2–8`、`8–32`、`32–128` 像素波长）：

```powershell
python tools/analyze_texture_drift.py clip1.png clip3.png clip5.png --roi 20 20 180 180
```

坐标顺序为 `LEFT TOP RIGHT BOTTOM`。建议选取静止、纯色背景或相近姿态/光照的皮肤区域，结合人工视觉检查判断细节变化。

---

## 五、已移除与暂不采用的方案

- **已移除 `reference_noise`（v2.0 清理）**：早期版本曾尝试在前缀像素空间注入渐变噪声再重新编码，但由于增加了额外 VAE 编解码开销、缺乏稳定画质收益，且可能通过联合音视频注意力影响音频质量，已在 v2.0 中正式移除。
- **不强制匹配首帧统计量**：Latent 通道包含混合语义而非 RGB，构图与光照变化本身就会改变统计分布，强行归一化容易引发异常色偏。
- **不默认对前缀做模糊/美颜后重编码**：会引入新的 VAE 往返失真并损失真实纹理。
- **不启用无根据的隐式首帧转 `ref_img`**：插件严格保留用户提供的全部原生 `minimax_refs` 图片参考组，不再擅自将生成帧伪装成外部图片参考注入条件。

---

## 六、音频失真排查建议

1. 保持默认 `audio_feather_ticks = 0` 与 `Match Video Handover`，避免羽化导致边界音频被重绘。
2. 导出时统一使用 `Clip Bin Lineage Decode` 的 BigVGAN 分块 Halo 解码，避免旧版像素/波形硬拼接导致的响度台阶与爆音。
3. 若单段直接解码（跳过拼接）即出现人声或音乐发糊，应对照 `Masked Prefix` 与 `Native Audio Guide` 以及基础模型 vs Turbo LoRA，隔离定位采样侧原因。
4. **口播开头/尾部出现胡话的排查与 v2.8.0 修复**：
   - **根因**：① `RefreshV2` 替换首段视频前缀时若默认尾部正处于高音量说话阶段，易与父段音频前缀形成唇音冲突；② `Auto` 音频模式在旧版中会隐式将 `audio_feather_ticks = 0` 覆盖为 `4`（约 100 ms 边界重绘），引发开头含糊；③ 提示词台词过短时，模型会在段尾空白帧自行补词。
   - **修复与建议**：v2.8.0 在 `Talking Head` 与 `One-Take` 的 `Auto` 音频模式（无外部 `ref_audio`）下默认尊重 `audio_feather_ticks = 0`；[`pipeline/refresh_v2.py`](../pipeline/refresh_v2.py) 新增 `select_quiet_window` 在首段默认尾部较响时自动改选更安静的 phase-0 窗口。写词时建议台词长度匹配新增时长（119 新增帧约 5 秒），若台词偏短则在句尾显式注明「自然闭嘴停顿/保持安静」。

---

## 七、后续演进：从被动滤波转向首段潜变量参考

后续对照实验（详见 [REFRESH_V2_CN.md](REFRESH_V2_CN.md) 与 [REF2V_LATENT_REFRESH_CN.md](REF2V_LATENT_REFRESH_CN.md)）记录了三点发现：

1. **被动历史滤波在当前样本上出现反弹**：在 `HR_Snap7` 四段对照中，静止纹理回退与中程去噪回退在第 4 段的纹理超限比例反而高于对照（`33.6% → 37.3% / 35.5%`），说明修改已有历史难以消除生成过程中的纹理偏移。
2. **时间轴内 `Refresh V2 + PhaseDrift C`**：保留第 1 步与近端 2 步父段历史，在后续步替换首段完整周期并做分相位漂移校正，将 Shot 5→6 双颊 8–32 px 能量从 `37.04` 降至 `15.05`。
3. **非时间轴 `Ref2V-Latent`（v2.7.1）与纯 3D-RGB 光度根锚定（v2.7.2）**：在 `Continuation Applier` 中直接复用 Clip Bin 首段潜变量（`target_t <= 42` 取 12 步，否则取 7 步），追加到 `minimax_refs` 末尾供 DiT 读取外观上下文，不改动提示词与时间轴前缀，也无需 VAE 编解码。50 秒 10 段同首段对照中，8 个有效匹配段双颊能量均值较 v2.7.0 降低约 15.1%（`13.60 → 11.55`），9 处接缝峰值比从 `2.328` 降至 `1.932`。`v2.7.2` 叠加 [`pipeline/root_photo_anchor.py`](../pipeline/root_photo_anchor.py) 后将第 2–10 段全局亮度 `Y` 均值由 `132.39` 稳定回 `138.86`。
4. **多关键帧 `Ref2V-MultiKey` 与采样内 `Uni21D` 频谱锚定（v2.7.3）**：口播模式引入多关键帧首段潜变量参考，并挂载 [`pipeline/uni21d_spectral_anchor.py`](../pipeline/uni21d_spectral_anchor.py) 在采样内抑制 21D 纹理子空间频谱膨胀。50 秒对照中 `full_exc` 由 `22.17%` 降至 `19.82%`，双颊 8–32 px 能量降至 `10.49`，`mean_L2` 由 `0.3158` 降至 `0.2285`。
5. **零开销闭环 21D 锚定与全模式覆盖（v2.8.0）**：新增 [`pipeline/closed_loop_21d_anchor.py`](../pipeline/closed_loop_21d_anchor.py)（`OUTER_SAMPLE` 包装器，`+0.0s` 零额外显存/Token/NFE），在严格正交 21D 子空间（`P21 = I - U_rgb @ U_rgb.T`）执行相位对齐均值收缩 + 单边小特征值协方差上限 + 三频段空间频谱锚定，配合 `root_photo_anchor(strength=1.0, ramp_steps=4)` 与双构图变化保护（大拉远自动衰减旁路）。除 `Fixed Shot Keystone` 沿用旧参数外，新建节点默认切至 `One-Take`，包括 `Off (Default)` 在内全部模式均默认接入。50 秒 10 段五方对照中，`v2.8.0` 将 `mean_L2` 压至 `0.0407`（较 `v2.7.0` -89.6%）、`ch16` 降至 `+0.0061`、`full_exc` 降至 `17.21%`（低于首段 `20.88%`）、全局亮度 `Y=140.22`、接缝光流比均值 `1.058`（峰值 `1.286`），详情见 [REF2V_LATENT_REFRESH_CN.md](REF2V_LATENT_REFRESH_CN.md#35-v273--v280-闭环-21d-锚定与-50-秒五方对照)。
