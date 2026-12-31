# 注意力后端通用兼容架构与实测（`pipeline/attn_compat.py`）

PrefixStream 的全部注意力钩子统一通过 `optimized_attention_override` 链式接入（**零 `blocks.{b}.attn.forward` `object_patches`**），确保与 ComfyUI 主线及常见第三方注意力加速插件互不冲突。

## 1. 支持的注意力后端与兼容保证

| 后端 / 插件 | 接入方式 | 兼容机制 |
| :--- | :--- | :--- |
| **Comfy Kitchen** | `--use-ck-attention`、`ModelAttentionBackend("comfy kitchen attention")`、checkpoint `preferred_attention`（`comfy_kitchen_int8` / `sol` / `spark`） | 保留 `.container_function` 分派；`_container_override` 不驻留 `q_raw` / `k_raw` / `v_raw` 局部变量，替换容器时立即 `take()` + `del` 旧容器，保证 `prequantize_int8_attention` 在 INT8 计算前释放原始 Q/K/V 显存 |
| **SageAttention / SageAttention3** | `--use-sage-attention` | 无多余 `.container_function` 属性，非目标块直通原生 Sage 内核 |
| **ComfyUI-sol-attn** | `prev_override`（无 `.container_function`） | 当 `prev_override` 不带 `.container_function` 时绝不暴露该属性，防止 ComfyUI `wrap_attn` 绕过 Sol-Attn |
| **ComfyUI-H3-FastStream / SLA** | `prev_override`（含 `.is_dense_step`）与 block patch | 透传 `.is_dense_step`；`_make_lighting_attn_override` 保留 `_minimax_h3_lighting_override`、`_minimax_prev_override` 及直接闭包变量 `active_blocks` / `active_key` / `block_cache` / `lse_disabled`，使 37 个非光影块继续走 FastStream 原生 `dense_int8` |
| **FlashAttention / xFormers / PyTorch SDPA** | 全局 `optimized_attention` | 标准回退与 `preferred_attention` 优先级严格对齐 ComfyUI `wrap_attn` |

## 2. 为何按模块区分「精确 LSE」与「单次 K-steering」

1. **防劣化 / 身份 / 接缝模块保留精确 query 作用域 LSE**（`pipeline/anchor_sink.py`、`pipeline/midblock_attn_sink.py`、`pipeline/one_take_guard.py`）：
   - 当 `Q·K < 0` 时，直接放大 `K` 会把负分数推得更负，导致参考增强反转为衰减；精确 LSE 对概率质量重加权，符号与方向始终单调正确。
   - 严格保持 `text`、`audio`、`prefix` 及接缝保护步与基线比特级一致，并保留外部 `ref_img`（如白底人物卡）的逐帧去直流纯 AC 约束（`dc_retain=0.0`）。
   - CUDA `bf16` / `fp16` 下优先调用 PyTorch 内置 `_scaled_dot_product_flash_attention` 返回 LSE，失败（非 OOM）时回退 `_scaled_dot_product_efficient_attention`。
   - 先校验 `layout` / `seq_len` 再递增 `block_idx`，防止 `TokenRefiner` 短文本调用造成块索引偏移。
2. **无缝回环引导采用单次原生 K-steering**（`pipeline/loop_guidance.py`）：
   - `Seamless Loop` 仅在结构层 `blocks[8:30]` 与 13 个光影块上按余弦 sigma 权重缩放连续锚点切片，经 `.container_function` 原地（CUDA 推理态）或新容器（CPU / 可求导）直达原生后端，单次前向完成。
3. **音画解耦 `key_drop` 优先走原生后端**（`pipeline/av_decouple_attn.py`）：
   - `alpha == 0` 时优先经原生后端（非 FastStream 稀疏态走 `_fallback`）执行，仅在后端不支持不等长 `q_len != k_len` 抛出异常时回退 `F.scaled_dot_product_attention`。

## 3. 共享辅助 API（`pipeline/attn_compat.py`）

- `call_attention_fallback`：按 `prev_override` → `preferred_attention.function` → 全局 `func` 顺序委派。
- `resolve_container_dispatch` / `attach_override_compat_attrs`：仅在安全时挂载 `.container_function`（绝不置为 `None`，因为 `wrap_attn` 使用 `hasattr` 判断）。
- `apply_span_gains` / `resolve_block_index_and_check_seq` / `make_kv_steering_override`：统一处理切片缩放、序列长度防移位校验与零驻留容器解包。

## 4. RTX 4080 实测数据

### Stage 1：CUDA 内核峰值显存与 LSE 加速

| 测试项 | 规格 | 结果 |
| :--- | :--- | :--- |
| Comfy Kitchen INT8 容器峰值显存 | BF16 `[1, 24, 24576, 128]` | 直调 / `loop_noop` / `loop_steered` / `lighting_noop` / `midblock_noop` 全部 **`648.6 MB`**（**`0.0 MB`** 额外峰值显存） |
| 保留 `q_raw/k_raw/v_raw` 对照组 | BF16 `[1, 24, 24576, 128]` | `792.6 MB`（`+144.0 MB` 额外峰值显存，修复后已消除） |
| `_balanced_attention_group` LSE | BF16 `[1, 6, 24576, 128]` | Efficient `24.94 ms` → FlashAttn2 **`14.74 ms`**（**`1.69×`**，`mean_abs_diff=2e-5`） |
| `_sdpa_with_lse` LSE | BF16 `[1, 6, 24576, 128]` | Efficient `22.47 ms` → FlashAttn2 **`13.00 ms`**（**`1.73×`**，`mean_abs_diff=1.9e-5`） |
| `ComfyUI-H3-FastStream` 识别 | `ref_img` / `bridge_target` / `slot0` | 全部 `detected=True`、`block10=False`、`block31=True`、零 `.attn.forward` 补丁 |
| 4 后端 GPU 冒烟 | `comfy_kitchen_int8` / `sol` / `sage` / `pytorch` | 全部 `all_finite=True`、`neg_qk_ok=True` |

### Stage 2：ComfyUI 真实 H3 端到端矩阵（`minimax_h3_ref2va_int8_convrot`, `576×576`, `73f`, `4 steps`）

| 模式 | 后端 | `exec_s` | `wall_s` | `vram_free` | 关键日志 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `normal_cont` (`S=12253`) | `ComfyKitchen` | **`22.18 s`** | `26.19 s` | `14.42 GB` | 13 个精确 LSE 光影块生效 |
| `normal_cont` (`S=12253`) | `SageAttention` | `22.80 s` | `26.32 s` | `14.43 GB` | 13 个精确 LSE 光影块生效 |
| `normal_cont` (`S=12253`) | `SolAttn` | `34.28 s` | `38.21 s` | `14.43 GB` | `[Sol-Attn] active`（未绕过） |
| `normal_cont` (`S=12253`) | `H3FastStream` | `39.52 s` | `42.68 s` | `14.44 GB` | `[lighting=sage] dense_int8=37 ext_attn=13 fallback=0` |
| `seamless_loop` (`S=12723`) | `H3FastStream` | **`21.28 s`** | `24.20 s` | `14.58 GB` | Step 2–4 `4.20–4.42s/step`，`ext_attn=50 fallback=0` |
| `seamless_loop` (`S=12723`) | `SageAttention` | `22.50 s` | `24.99 s` | `14.58 GB` | `Native K-steering [8:30] + 13` |
| `seamless_loop` (`S=12723`) | `SolAttn` | `26.91 s` | `28.96 s` | `14.58 GB` | `[Sol-Attn] active`（未绕过） |
| `seamless_loop` (`S=12723`) | `ComfyKitchen`（隔离复测） | **`18.97–19.07 s`** | `21.16–22.28 s` | `14.58 GB` | `graph breaks: 7, rogues: 0`（紧跟 FastStream `aimdo_trimmed=True` 曾出现单次 `91.60 s` 动态显存抖动） |

隔离 A/B 复测（不同 seed，无 FastStream 预运行）：`SageAttention` `19.10 s`、`ComfyKitchen` `Seamless Loop` `19.07 s / 18.97 s`、`ComfyKitchen` `Original` 桥接（13 个光影块）`18.48 s`。非连续 `qkv.split` 布局微基准（`S=12723`）：直调 `9.56 ms`、K-steering 原地 `9.48 ms`、contiguous clone `9.40 ms`。

## 5. 回归验证

- `python -m unittest discover -s tests -p "test_*.py"`：`437` 项通过（`skipped=1`）。
- 顶层 `def test_*` 函数：`45` 项通过、`0` 失败。
- 前端 JS 测试（`test_clip_bin_frontend.cjs`、`test_continuation_ui.mjs` 与 `node --check web/*.js`）：全部通过。
- 关键回归覆盖：`tests/test_attn_compat.py` 验证负 `Q·K` 方向单调性、query 作用域隔离与外部参考纯 AC 去直流、FastStream 闭包契约、弱引用容器提前释放（含 `loop_steered`）、叠放 override 统一清理、`TokenRefiner` 防偏移、`lse_disabled` 锁存与 `av_decouple` 原生后端 `key_drop`。
