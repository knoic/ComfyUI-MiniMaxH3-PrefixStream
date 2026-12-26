# 更新日志 / Changelog

完整发布包与附件见 [GitHub Releases](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases)。

---

## v2.9.1 · 修复非 32 对齐分辨率续写 `patchify_video` 报错

- 复用 `long_video_director._pad_keyframe_spatial`（replicate 填充奇数 H/W 至偶数），修复 [pipeline/ref2v_latent_inject.py](pipeline/ref2v_latent_inject.py) 与 [pipeline/anchor_sink.py](pipeline/anchor_sink.py) 注入未填充参考/锚点潜变量导致 `16` 对齐但非 `32` 对齐片源（如 `1360×768` → `48×85`）在续写采样时触发 `patchify_video` `reshape` 崩溃的问题；同步更新 `latent_h`/`latent_w` 与 `PackedLayout` 对齐。
- 新增 `tests/test_ref2v_latent_inject.py::test_odd_spatial_dimensions_padded_for_patchify` 回归测试。

## v2.9.0 · 采样内/后多维防劣化、FastStream 注意力锚定、原生 `Ref2A` 根音色与 One-Take 双重门控

- **采样内 + 采样后防劣化栈升级**（`pipeline/closed_loop_21d_anchor.py`、`pipeline/v4_lab.py`、`pipeline/v5_lab.py`、`pipeline/v6_sthf_lab.py`）：采样内新增 `InLoop CORAL-v4`（Sigma 退火 `0.68 → 0.32`）、`SW-OT`、单边超额虚化保护（`apply_excess_bokeh_damp_21d`，避免干净镜与 Pullback 场景软化）、时空高频沸腾抑制（`ST-HF-CORAL-21D` + 零均值 `RGB3D` 高频沸腾抑制）及区域高频 `CORAL` 修复长链焦外/前景反相。
- **FastStream 兼容注意力锚定**（`pipeline/midblock_attn_sink.py`、`pipeline/anchor_sink.py`）：在 `blocks 18–30` 新增融合 CUDA LSE `MidBlock-AttnSink`（仅限口播模式，单步约 `2ms`）；`blocks 31–47` `Anchor Sink` 补齐 `H3-FastStream` `optimized_attention_override` 路由与分头角色加权（`head_forcing`）。
- **原生 On-Manifold 音频防劣化**（`pipeline/root_ref2a.py`、`pipeline/audio_stabilizer.py`、`pipeline/latent_stitcher.py`）：
  - 口播模式通过 H3 原生 `minimax_refs`（`kind="audio"`，提取首镜 2.0s 活跃语音，仅占 `160 tokens / 0.54%` 序列长度）注入干净根音色，规避 32D BigVGAN 潜空间改写带来的沙哑与金属声；
  - 升级停顿降噪为平滑 Studio 宽带下扩（最大 `-5.7 dB`）+ 温和 `>8.5kHz` 柔化，并在 `decode_audio_chunked` 已有 Halo 重叠区加入 `2ms`（64 样本）升余弦微交叉淡化。
- **One-Take 双重几何门控修复**（`pipeline/one_take.py`、`nodes.py`）：新增第 2 镜 `root_interior_framing_score` 修复 `framing == 1.0` 恒成立误触室内 `Ref2V[5:12]` 的问题，并补齐 `drift > 0.35 & framing < 0.85` 场景漂移门控，减少跨场景构图巧合误触 `ClosedLoop21D/RootPhoto`。
- **实测数据**（同种子/同提示词对比，详表见 [ANTI_DEGRADATION_V29_CN.md](docs/ANTI_DEGRADATION_V29_CN.md)）：
  - **50 秒 10 镜黄蓉口播**（对比 `v2.8.0`）：`21D 超限` `17.21% → 15.91%`、`corrD` `0.1041 → 0.0731`、`tdR` `1.070 → 1.032`、`f/bg` `1.548 → 1.648`、人声 `HNR` `6.36 → 7.04 dB`、底噪 `nf10` `0.00183 → 0.00096`（`-47.5%`）、削波 `c99 = 0`、9 处接缝未见爆音；
  - **3 分钟劣化尾段（`S33 → S36`）因果 A/B**（`Ref2A` 对比无 `Ref2A`）：`S35–S36` 3–8kHz 金属杂声 `Buz3-8k` `-52.4%`（`0.0144 → 0.0069`）、沙哑度 `SF1-5k` `-14.8%`、`HNR +0.51 dB`（`S36` 达 `8.46 dB`），MFCC 滑窗互相关 `0.86–0.96`，未见首镜词回声；
  - **Pullback 安全性（`S5`）**：`stdR=0.996`、`lap_center=141.9`，未见偏色或软化。

## v2.8.3 · One-Take 动态场景锚点滚转（Rolling Scene Anchor）

- **新增 `pipeline/rolling_scene_anchor.py` 并默认接入 `One-Take (智能刷新)`**：连续 2 段离开旧场景（`framing < 0.65`）、相邻帧停稳（`adj_framing >= 0.85`）且清晰度达标（`>= 0.70×` 旧锚点）时，自动将新场景稳定段晋升为局部 `scene_root`，挂载零额外 Token 的 `RefreshV2 + Uni21D + ClosedLoop21D + RootPhoto` 四层保护（不重复挂 `Ref2V-Latent`）。
- **新增 `same_scene_verified` 参数**：默认 `False`，仅在滚转后 `framing >= 0.90` 已确认同场景时保持保护全开，防止累积漂移超过 `0.38` 后提前关断。
- **单样本实测**（`896×576` 红走廊走入绿竹林停稳连拍 `S5–S8`，对比 `v2.8.2`）：`mean_L2` `1.3625 → 0.0496`、`ch16` `+0.9254 → -0.0002`、`21D` `13.86% → 4.66%`、亮度 `Y` 从 `91.07 → 83.47` 变为 `99.58 → 100.17`、`LapCtr` `107.2 → 136.3`，`S7/S8` 耗时 `80.3s → 80.7–80.8s`。

## v2.8.2 · One-Take 换景门控、防拉回与跨场景防偏色

- **`One-Take (智能刷新)` 补齐构图/换景门控**：复用 `history_scores()`，当 `framing < 0.90` 时自动跳过 `Ref2V-Latent` 与 `Uni21D`；当 `framing < 0.65` 时进一步跳过 `ClosedLoop21D` 与 `RootPhoto`。
- **修复跨场景紫红偏色与 `16×16 / 32×32` 解码块放大**：`pipeline/root_photo_anchor.py` 补齐 21D 换景衰减（`0.18 → 0.38`）、RGB 三通道同向偏移约束及 `chroma_gap` 衰减（`0.06 → 0.12`）。
- **采样内 `Uni21D` 补齐 21D 换景衰减**：`mean_d_rms` 在 `0.18 → 0.38` 间线性衰减至 0。

## v2.8.1 · 连续导入与切镜串联

- 支持从关系树虚线卡片右上角「导入」多选视频，按文件名自然排序批量入库。
- 默认保留完整区间；双击镜头查看借帧与尾部补帧，预览、遮罩重绘和导出仅使用正片区间。
- 支持拖拽橙色箭头建立/断开切镜串联关系；包含 RoPE 位置编码布局缓存修复。

## v2.8.0 · 闭环 21D 锚定、默认 One-Take、轻量模式防劣化与口播音频修复

- 新增 `pipeline/closed_loop_21d_anchor.py`（`OUTER_SAMPLE` 包装器，`+0.0s`）：在严格正交 21D 子空间（`P21 = I - U_rgb @ U_rgb.T`）执行相位对齐均值收缩、单边小特征值协方差上限与三频段空间频谱锚定，配合 4 步余弦接缝渐变与双构图变化保护，前缀比特级不变。
- `pipeline/root_photo_anchor.py` 默认调整为 `strength=1.0, ramp_steps=4`；同步整合采样内 `Uni21D` 与口播多关键帧 `Ref2V-MultiKey`。
- 新建续写配置节点默认切换为 `One-Take`；`Off (Default)` 升级为 Light Guard。
- 修复口播音频开头/尾部稳定性：`Auto` 音频模式尊重 `audio_feather_ticks=0`，`RefreshV2` 新增 `select_quiet_window`。
- 修复双端重生成（`bridge`）的 `p_idx` 相位偏移、右端锁定 39f 上限对齐及 `[Bridge Ref2V-Latent]`。

## v2.7.2 · 纯 3D-RGB 光度根锚定（防渐进变暗）

- 新增 `pipeline/root_photo_anchor.py`：在实测 `minimax_h3_video_vae_fp16` 的 3D 线性 RGB 子空间内按相位对齐场景首段低频亮度与对比度，内置同号高光保护、大亮度差衰减（`0.35 → 0.60`）与 10 步余弦过渡。

## v2.7.1 · One-Take 智能刷新、Ref2V-Latent 与全局音画对齐

- 新增 `One-Take` 门控刷新预设及非时间轴 `Ref2V-Latent` 首段潜变量参考。
- 新增全局精确 Audio Tick 网格与亚 tick 音频 RoPE 补偿（`-1/3 / 0 / +1/3` 偏移）。

## v2.7.0 · 口播模式与自适应历史刷新

- 新增 `Talking Head` 预设与独立实验节点 `MiniMax H3 Refresh V2`；Auto 读取实际采样调度和重叠长度，Euler 支持预测稳定性纠偏。

## v2.6.0 – v2.2.0

- **v2.6.0**：新增遮罩重绘（实验）与 SAM 3.1 示例工作流 `examples/MiniMaxH3_Mask_Edit_SAM31.json`。
- **v2.5.2**：视频导入支持自动居中裁切（裁切损失 ≤ 10% 不留黑边）；升级桥接/闭环末端校准；根锚定跨周期线性插值降低 17 帧轻闪；含外部 `ref_video` 时 `Deep Sink` 自动跳过静态 FL2VA 注入。
- **v2.5.1**：按实测 `minimax_h3_video_vae_fp16` 修正 RGB 通道权重；右端锁上下文上限提升至 39 帧并补齐闭环 Halo 解码；`spectral_clamp_strength` 默认设为 `0.0`。
- **v2.5.0**：新增外部视频导入为镜头（IN/OUT 选区、24 fps 网格对齐与自动分辨率匹配）。
- **v2.4.0**：新增指定尾部上下文（首尾闭环循环、跨支线桥接、尾锁新片头与中段截断直连）。
- **v2.3.1**：支持片段原地改名、详情窗左右分栏、提示词直复制与切镜串联顺序调整/重置。
- **v2.3.0**：支持通过 `clip_bin_config.json` 或 `MINIMAX_CLIP_BIN_DIR` 自定义媒体库根目录，收紧本地路径校验。
- **v2.2.0**：新增双端重生成，允许重拍中段镜头并保留原版、接回同一后续镜头。
