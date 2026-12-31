# 更新日志 / Changelog

完整发布包与附件见 [GitHub Releases](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases)。

---

## v2.11.2 · 修复 Root Photo Anchor 跨通道偏色放大并补充逐通道诊断日志

- **修复 Root Photo Anchor 在高光通道不对称与空间场校正下引入青绿偏色**（`pipeline/root_photo_anchor.py`）：
  - `chroma_gap` 保护同时检查 `d_mid`（`q50`）与 `d_hi`（`q90`），并将衰减区间收紧至 `[0.04, 0.08]`，防止中灰均衡但高光通道失衡时直接放行。
  - 对 `raw_shift`（相对均值钳制 `±0.008`）、`raw_scale`（相对均值钳制 `±0.03`）以及 `3×2` 粗空间场（相对每格亮度均值钳制 `±0.008`）约束色度残差，在保留亮度/曝光稳定校正的同时阻断分通道偏色放大。
  - 日志补充 `mean_dRGB=(R,G,B)` 逐通道偏移输出（`apply_pure_3d_rgb_photo_anchor` 与 `apply_pass2_exposure_preserve` 返回 `mean_drgb_vec`）。
- **测试与验证**（`tests/test_root_photo_anchor.py`）：
  - 新增 `test_d_hi_asymmetry_and_spatial_field_do_not_inject_cyan_cast` 回归测试，覆盖轻度高光通道不对称钳制、大色偏衰减跳过与 `3×2` 空间场色度有界性；全量 `unittest` **438 项通过（`skipped=1`）**。
  - 同配置同种子（`2026123113`）ComfyUI 在线 A/B 实测（`Shot 4` 旋转镜头）：`[Root Photo Anchor] mean_dRGB` 从 `+0.0703`（`max_d24=0.4245`）收敛至 `+0.0426 (+0.0369, +0.0476, +0.0434)`（`max_d24=0.1376`，**`-67.6%`**），纯夜空 `delta (R-G)` 从 `-1.60` 降至 **`-0.39`（`4.1×` 改善）**，latent 夜空 `R-G` 从 `-0.2915` 回落至 `-0.2583`（贴合 `Root` `-0.2622`）。

---

## v2.11.1 · 修复 Clip Bin 左侧栏模式与采样阶段按钮样式溢出

- **修复英文及非中文界面下「生成模式」按钮溢出重叠**（`web/clip_bin_picker.css`、`web/clip_bin_picker.js`，#14）：按 `getComfyLocale() === "zh"` 切换布局——中文保持 2 列紧凑网格，英文及其他非中文语言自动切为 `.minimax-rail-mode-list.is-stacked` 竖排全宽列表，并补齐 `min-width: 0; overflow: hidden; text-overflow: ellipsis;` 防止极端窄列溢出。
- **修复「采样阶段」（一采 / 1+2采高清 / 补跑2采）按钮样式溢出**（`web/clip_bin_picker.css`）：将 `.minimax-rail-stage-grid` 从 3 等分窄列（每列约 `62px`）改为带深色圆角底座的竖排全宽列表，统一按钮高度与左对齐，消除中英文标签截断或溢出。
- **验证**：`node --check web/clip_bin_picker.js`、`node tests/test_clip_bin_frontend.cjs` 与 `node tests/test_continuation_ui.mjs`（2/2）全部通过。

---

## v2.11.0 · 无缝循环升级、注意力后端通用兼容、性能优化与时间轴稳定性加固

- **注意力后端通用兼容层**（`pipeline/attn_compat.py`、`pipeline/anchor_sink.py`、`pipeline/midblock_attn_sink.py`、`pipeline/one_take_guard.py`、`pipeline/loop_guidance.py`、`pipeline/av_decouple_attn.py`）：
  - 全部生产注意力钩子统一经 `optimized_attention_override` 链式接入（零 `blocks.{b}.attn.forward` `object_patches`），兼容 Comfy Kitchen（`--use-ck-attention`、`ModelAttentionBackend`、`preferred_attention`）、SageAttention / SageAttention3、ComfyUI-sol-attn（绝不绕过无 `.container_function` 的上层 override）、ComfyUI-H3-FastStream（透传 `.is_dense_step` 并保留 `_extract_lighting_override` 所需的 4 个直接闭包变量）、FlashAttention、xFormers 与 PyTorch SDPA。
  - 修复 Comfy Kitchen `.container_function` 包装的张量生命周期：`_container_override` 不再保留 `q_raw/k_raw/v_raw` 局部变量，替换容器时立即 `take()` + `del` 旧容器，保证 `prequantize_int8_attention` 在 INT8 计算前释放原始 Q/K/V。
  - `pipeline/loop_guidance.py` 复用共享 `make_kv_steering_override` / `apply_span_gains` 并清理废弃 SDPA 死代码；`pipeline/av_decouple_attn.py` 在 `alpha==0` (`key_drop`) 优先走原生后端。
- **精确 LSE FlashAttention2 快路径与防移位校验**（`pipeline/anchor_sink.py`、`pipeline/midblock_attn_sink.py`、`pipeline/one_take_guard.py`）：
  - 保留既有查询作用域 LSE 逻辑，确保负 `Q·K` 下锚点增强方向单调不反转、`text`/`audio`/`prefix`/接缝步比特级隔离及外部 `ref_img` 纯 AC 去直流（`dc_retain=0.0`）。
  - CUDA `bf16`/`fp16` 下优先调用内置 `_scaled_dot_product_flash_attention` 返回 LSE（失败回退 `_scaled_dot_product_efficient_attention`），RTX 4080 实测提速 **`1.69×–1.73×`**（`mean_abs_diff <= 2e-5`）。
  - 在递增 `block_idx` 前校验 `layout` 与 `seq_len`，避免 `TokenRefiner` 短文本调用偏移块索引。
- **无缝闭环与审阅修复**（`pipeline/loop_guidance.py`、`pipeline/loop_seam.py`、`pipeline/loop_ring_refine.py`、`pipeline/tail_overshoot_filter.py`、`pipeline/latent_stitcher.py`、`engine/continuation_state.py`、`nodes.py`）：
  - `Seamless Loop` 默认仅限同场景回环，升级为单次原生 K-steering + 可选环缝双端重绘节点 `MiniMaxClipBinLoopRefineDecode`、候选择优节点 `MiniMaxLoopTakeSelector` 与 Clip Bin 补跑二采状态恢复；修复尾部预测指纹/源长度往返与非根片段闭环前导 Halo 对齐。
  - `loop_seam.py` 的 WSOLA 插值改为局部 `cand` 切片（避免全片 FP32 拷贝）；`loop_ring_refine.py` 修复无音轨闭环 `NestedTensor` 占位与 batch 维展开，并透传 OOM / 中断异常；`nodes.py` Pass 1 `Seamless Loop` 同步按 `lead_ticks` 裁切 `left_audio`；`engine/clip_frames.py` 在 `pass1_only` 桥接路由中保留 `MiniMaxLoopTakeSelector`；修正 `MiniMaxLoopTakeSelector` 中文描述。
- **时间轴、磁盘导出与兼容性加固**（`engine/timeline_session_manager.py`、`engine/clip_bin_api.py`、`web/video_timeline.js`、`web/config_studio.js`、`pipeline/disk_stream.py`、`engine/continuation_state.py`、`engine/clip_bin_manager.py`、`pipeline/attn_compat.py`、`pipeline/continuation_orchestrator.py`）：
  - `TimelineSession` 增加 `RLock` 与 `get_meta_snapshot()` 保护并发读写；`/minimax/timeline/probe_video` 增加参数校验与 `fps` 变更检测；修复短 FFmpeg 解码长度适配、奇数分辨率/RGBA 导出、`seam_blend_frames=2` 开区间余弦混合、空输入校验、回退 `is_edited=False`、原子临时 MP4/`-shortest`/UUID 临时 WAV 导出、子进程超时清理、音频 8 字节对齐与失败探测不入缓存，并移除零调用废弃补丁方法。
  - `web/video_timeline.js` 修复 `Map` 型 `graph.links` 解析、空白项目名/`chunk_length<16` 无限探测循环、`<video>` `isSeeking` 死锁与 `play()` 异常、`edits` 对齐吸附、`onRemoved` 媒体释放、自动跳转非阻塞提示、HTML 转义与 `is_fully_assembled` 判断；`web/config_studio.js` 补齐 `loop_mode` 默认回退。
  - `pipeline/disk_stream.py` 增加 `fps` 合法性与 4D 检查、`created_segment` 移入 `try` 清理路径，并补齐 Windows `get_ffmpeg_path()` 回退。
  - 新增 `unwrap_all_prefixstream_overrides` 统一清理任意顺序叠放的 PrefixStream override，首段与续写路径同步调用清理；补齐 `anchor_sink`/`midblock`/`one_take_guard` 短 `q`/`k` 边界校验、`lse_disabled` 锁存与停用 `seam_set` 跳过；`av_decouple_attn` 接入 `resolve_block_index_and_check_seq`、`.reshape()` 与 OOM 透传；清理 `anchor_sink.py` 废弃死代码。
  - 修复 `minimax_tail_overshoot` 在 Clip Bin `decode_state` / `ClipMeta` 的持久化往返，`SplitSigmas` 中段跳过录制及 `video_context_denoise > 0` 跳过前缀恢复；`loop_guidance` 兼容只读 `model_options` 并补齐 `pos_ids` 越界检查。
- **保守说明与实测回归**（详表见 [ATTENTION_COMPAT_CN.md](docs/ATTENTION_COMPAT_CN.md)）：
  - 本版**冻结防劣化算法与默认参数**（与 `v2.10.0` 一致），定位为功能升级与稳定性版本，不宣称未经额外受控实验验证的新增画质收益。
  - Stage 1（RTX 4080）：Comfy Kitchen INT8 `[1,24,24576,128]` 容器峰值显存 `648.6 MB`（`0.0 MB` 额外开销）；`ComfyUI-H3-FastStream` 正确识别 `ref_img` / `bridge_target` / `slot0`（`dense_int8=37, ext_attn=13, fallback=0`）。
  - Stage 2（ComfyUI 在线 `576×576` / `73f` / `4 steps`）：`ComfyKitchen` / `SageAttention` / `SolAttn` / `H3FastStream` 全部 8/8 通过；隔离 A/B 复测 `ComfyKitchen` `Seamless Loop` `18.97–19.07 s`、`Original` `18.48 s`、`SageAttention` `19.10 s`。
  - **黄蓉 50 秒口播稳定性回归重跑与同底模 `S02` 受控 A/B**（`Prod_v211_TH50`，`minimax_h3_ref2va_int8_convrot` / `608×832` / `10` 镜 / `H3-FastStream SOL Top 12%`）：全程无错误、`fallback=0`、`max_prefix_err=0.0`，连续导出 `1229` 帧 / `51.21 s`（含 `32 kHz` 音轨，耗时 `84.15 s`）。因历史留档 `Prod_v210r2_TH50` 使用 `PRISM_int8` 底模（不可跨底模比较画质/音质），另在同底模 `minimax_h3_ref2va_int8_convrot` 下完成 `S02` `2×2` 受控 A/B（`main`/`dev` × 原生 SDPA / `H3-FastStream SOL`）：原生后端下 `dev` 与 `main` 音频与视频指标一致（`a_body_std 0.5108` vs `0.5117`、`v_std 1.0649` vs `1.0649`、`corrD 0.0422` vs `0.0421`、`mean_L2 0.0358` vs `0.0358`、`rms_b 0.11176` vs `0.11056`、`sf15_b 0.07887` vs `0.07734`）；相对 `Prod_v210r2_TH50` 的音频差异（`a_body_std 0.5406 → 0.5092–0.5117`）在未改动的 `v2.10.0` `main` 上完整复现，确认源自底模差异而非 `v2.11.0` 代码退化。同时实测 `H3-FastStream` 在 `v2.11.0` 下正常保住 24 个原生 INT8 块（`ext_attn=26`，`~14.3 s/step`），而 `v2.10.0` `main` 全部走 `ext_attn=50`（`~20.4 s/step`）。
  - 自动化测试：`unittest` `437` 项通过（`skipped=1`）、顶层 `def test_*` `45/45` 通过、前端 JS 测试全部通过、27 个节点与 7 套示例工作流审计通过。

---

## v2.10.0 · 深层 Split-Anchor Joint-AV 注意力、v7 全轨迹流形闭环、静音啸叫陷波与 One-Take 场景无关守护

- **精确索引 Split-Anchor Joint-AV 注意力**（`pipeline/midblock_attn_sink.py`、`pipeline/anchor_sink.py`）：改用精确 `transformer_options["block_index"]` 修复 `TokenRefiner` 导致的 `+2` 偏移（覆盖 blocks `10,12,14,16`、`18,21,24,27,30` 及 `31–47`）；分离同景 `Ref2V`（`dc_retain=1.0`）与外部 `char_sheet`（`dc_retain=0.0`），接入分头角色尾段衰减、正文流形内 `V_tail → V_ref2v` 清洗与原生 `Ref2A` 注意力增强（口播专用）。
- **v7 全轨迹流形闭环**（`pipeline/v7_manifold_closure.py`、`pipeline/closed_loop_21d_anchor.py`、`pipeline/root_photo_anchor.py`）：`steps 1–5` 在 `v6 CORAL-v4` 后仅启用纯下限特征值托底（`eigen_upper_cap=False`，消除二次上界收缩）、跨子空间 `3D-RGB × 21D` 回归斜率对齐、五相位 `p0..p4` 方差平衡与护栏化 `Cb/Cr` 色度恢复（全链路精确伪逆 `torch.linalg.pinv(f_mat)`，`dY` 泄漏 `< 5e-10`）；末步仅执行零软化边保真算子。
- **双通道 + 保中位数静音啸叫陷波**（`pipeline/audio_stabilizer.py`）：升级 `suppress_quiet_tonal_whine` 为 `45ms` 快速静音包络、双 PSD（帧归一化 + 能量加权）检测 `>800 Hz` 持续窄带共振峰（`-33.6 ~ -34.5 dB`），并新增极强漂移载波钳位（`>60×` 帧中位数仅钳位至 `4×`，不拉低底噪中位数），语音内区与纯白噪声静音段误差精确为 `0.0`。
- **One-Take 场景无关防劣化与二级滑行锚点**（`pipeline/one_take_guard.py`、`pipeline/root_ref2a.py`、`pipeline/rolling_scene_anchor.py`）：新增无钳位中位特征值尺度不变 HF-21D + 二阶差分沸腾守护（`0.4×–4.0×` 纹理复杂度零误软化）、中后层外观块 `DEFAULT_OT_ID_BLOCKS=(22,26,30,31..47)` 的 `char_sheet` 纯 AC 身份增强（`1.35`）、语音门控 1.5s `Ref2A`（`has_active_speech`）及二级滑行环境锚点（`DEFAULT_GLIDE_MAX_DRIFT=0.60`）。
- **原生二采放大精修与媒体库双阶段管理**（`pipeline/two_pass.py`、`pipeline/h3_latent_upscaler.py`、`pipeline/continuation_orchestrator.py`、`nodes.py`、`engine/clip_bin_manager.py`、`engine/clip_bin_api.py`、`engine/clip_frames.py`、`web/clip_bin_picker.js`、`web/config_studio.js`）：新增 `MiniMaxSecondPassPrepare` 单总线 + 单归档器架构及 `MiniMaxH3LatentUpscaleLoader`（2D/3D 放大与锐度档位），完整覆盖模式 1（完整 `1→0` + 超分重加噪自动落库）、模式 2（`SplitSigmas(4)` `denoised_output` + `ManualSigmas` 截断超分）与模式 3（`SplitSigmas` + `DisableNoise` 同分连续切分/换模，禁用强拆保护）；提供 3 套 5 区无重叠示例工作流（`TwoPass.json` / `TwoPass_TruncatedX0.json` / `TwoPass_SplitWarmup.json`，已接齐 `TreePicker` 双 VAE 连线）；媒体库保留双端口（`latent` / `pass2_latent`）兼容三方节点，新增 Studio 卡片式 `MiniMaxSecondPassPrepare` UI、叠卡一/二采切换动画、真实角标与 1 采角标一键切换「补跑2采」（`↑ 补2采` / `↑ P2`）、一采/二采双列详情卡、卷帘/并排同步对比（含逐帧步进、2× 联动缩放与快捷键）、缓存防旧 `v=` 参数及 `torch.inference_mode` + 队列忙拦截 + `decode_tiled` 防爆显存一采按需解码预览。
- **二采/桥接曝光锚定与相位稳定性修复**（`pipeline/root_photo_anchor.py`、`pipeline/continuation_orchestrator.py`、`pipeline/latent_stitcher.py`、`engine/clip_bin_manager.py`、`nodes.py`）：
  - 解耦 `RootPhotoAnchor` 与外部 `ref_video`/RefMods，新增 `apply_pass2_exposure_preserve` / `attach_pass2_exposure_preserve_wrapper`（3D-RGB 分段线性色调锚定，21D 正交零扰动），并在完整一采后的二采阶段收敛 `ref_lighting_balance=1.0`、`dit_feature_guard=0.0`（桥接 `<=1.15`）；
  - 新增接缝自适应余弦斜坡（`_apply_seam_adaptive_ramp`）消除接缝 V 型亮度凹陷，并修复 `_talking_head_root_pass1` 在 Picker 剥离 `PASS1_VIDEO_KEY` 时从磁盘恢复原生 P1；
  - 新增 `build_bridge_exposure_ref` 保留真实 H3 5-step 相位并改用双遍评估 `shared_eff_str=min(...)`（补齐 `luma_gap` 切镜保护与 `spectral_clamp` 互斥），消除桥接拼接后的 17 帧周期频闪；
  - 修复 `tail_connect` 左端原生 P1 磁盘回退、补齐 `right_skip_steps`/`right_phase`/`has_pass2` 透传防止混 pass 桥接平均，并在 `_build_pass2_ctx_from_clip` 保留 `bridge_rejoin_clip_id` 以支持桥接镜头原地补跑二采；同时修复一采预览 `meta_dict` 泄漏 `Tensor` 的 JSON 序列化报错。
- **实测数据**（同种子/同提示词，详表见 [ANTI_DEGRADATION_V210_CN.md](docs/ANTI_DEGRADATION_V210_CN.md)）：
  - **50 秒 10 镜口播**（`Prod_v210r2_TH50` 对比 `v2.9.0`，`140.9s/镜`，`prefix_max_err=0.0`）：`corrD` `0.0731 → 0.0701`、`mean_L2` `0.0473 → 0.0465`、`seam_lat` `1.0143 → 1.0107`、`fSimC` `0.9691 → 0.9696`、`HNR` `7.04 → 7.28 dB`、`nf10` `0.00096 → 0.00074`（`-22.9%`）、`qTonHi` `179.3 → 8.9`（`-95.0%`）、`pk2` `0.905 → 0.844`（`c99_2 = 0`）；
  - **61.1 秒 12 镜 Steadicam 一镜到底**（`Prod_v210r2_OneTake_60s` 完整 `1467` 帧对比 `v2.9.0`，`121.8s/镜`，`max_prefix_err=1.19e-7`）：`S2–S12` 均值 `LapPx` `157.9 → 179.6`（`+13.7%`；`S04=229.6`、`S05=130.2`、`S06=117.6`、`S08 +48.0%`、`S10 +53.8%`、`S12=143.5`）、完整导出 `qTonHi` `449.6 → 21.8`（`-95.2%`）、说话镜均值 `qTonHi` `2219.9 → 192.3`（`-91.3%`，`S12` 降至 `49.4`）、`c99_2=0`（注：含 `3` 处同景别切换 `S08 off=29 / S09 off=0 / S12 off=0`，`S12` 切镜 `L1 62.0→52.3`）；
  - **3 分钟尾段（`S33` / `Prod_v210r2_3minTail S34–S36`）与 Pullback**：`S33` `lap_f` `212.6 → 231.2`、`f/bg` `1.352 → 1.444`、`21lamMn` `0.528 → 0.608`、`aud_snr` `8.75 → 10.67 dB`；`S34–S36` `corrD` `0.0461 → 0.0430`、`21lamMn` `0.608 → 0.637`、`HNR` `7.23 → 7.26 dB`、`nf10` `0.00169 → 0.00099`（`-41.4%`）、`qTonHi` `1534.7 → 97.2`（`-93.7%`，`S36` `4091.2 → 176.4`）；Pullback `S5 lap_center` `141.9 → 181.5`（`stdR=0.995`）。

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
