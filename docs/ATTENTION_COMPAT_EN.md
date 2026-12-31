# Universal Attention Backend Compatibility & Benchmarks (`pipeline/attn_compat.py`)

Every attention hook in PrefixStream chains through `optimized_attention_override` (**zero `blocks.{b}.attn.forward` `object_patches`**), keeping ComfyUI core and third-party attention accelerators working side by side.

## 1. Supported Backends & Guarantees

| Backend / Plugin | Wiring | Compatibility Guarantee |
| :--- | :--- | :--- |
| **Comfy Kitchen** | `--use-ck-attention`, `ModelAttentionBackend("comfy kitchen attention")`, checkpoint `preferred_attention` (`comfy_kitchen_int8` / `sol` / `spark`) | Preserves `.container_function` dispatch; `_container_override` keeps no lingering `q_raw` / `k_raw` / `v_raw` locals and immediately calls `take()` + `del` on replaced containers so `prequantize_int8_attention` frees original Q/K/V before INT8 compute |
| **SageAttention / SageAttention3** | `--use-sage-attention` | Never attaches a spurious `.container_function`; non-target blocks pass straight through |
| **ComfyUI-sol-attn** | `prev_override` without `.container_function` | Never exposes `.container_function` when `prev_override` lacks one, preventing ComfyUI `wrap_attn` from bypassing Sol-Attn |
| **ComfyUI-H3-FastStream / SLA** | `prev_override` (`.is_dense_step`) & block patches | Forwards `.is_dense_step`; `_make_lighting_attn_override` retains `_minimax_h3_lighting_override`, `_minimax_prev_override`, and direct closure vars (`active_blocks`, `active_key`, `block_cache`, `lse_disabled`) so all 37 non-lighting blocks stay on native `dense_int8` |
| **FlashAttention / xFormers / PyTorch SDPA** | Global `optimized_attention` | Fallback & `preferred_attention` precedence matches ComfyUI `wrap_attn` |

## 2. Why Exact LSE and K-Steering Are Scoped Differently

1. **Exact query-scoped LSE for anti-degradation, identity, and seam guards** (`pipeline/anchor_sink.py`, `pipeline/midblock_attn_sink.py`, `pipeline/one_take_guard.py`):
   - When `Q·K < 0`, scaling `K` upward pushes logits further negative and turns an anchor boost into suppression. Exact LSE reweighting keeps probability shifts strictly monotonic regardless of score sign.
   - Leaves `text`, `audio`, `prefix`, and seam-guard queries bit-exact with baseline, and preserves per-frame DC removal (`dc_retain=0.0`) for external `ref_img` character sheets.
   - Uses PyTorch's built-in `_scaled_dot_product_flash_attention` LSE fast-path on CUDA `bf16` / `fp16` with automatic fallback to `_scaled_dot_product_efficient_attention` (re-raising OOM).
   - Validates `layout` / `seq_len` before advancing `block_idx` so short `TokenRefiner` text sequences cannot shift block indices.
2. **Single-pass native K-steering for `Seamless Loop`** (`pipeline/loop_guidance.py`):
   - Scales contiguous right/left anchor slices on `blocks[8:30]` and the 13 lighting blocks with cosine sigma decay, dispatching straight through the user's native backend (including `.container_function`) in a single pass.
3. **Native backend `key_drop` for A/V decoupling** (`pipeline/av_decouple_attn.py`):
   - When `alpha == 0`, executes `q_sub` against `(k_keep, v_keep)` via the native backend (falling back to chunked `F.scaled_dot_product_attention` only if a backend raises on `q_len != k_len`).

## 3. Shared Helpers (`pipeline/attn_compat.py`)

- `call_attention_fallback`: delegates in `prev_override` → `preferred_attention.function` → global `func` order.
- `resolve_container_dispatch` / `attach_override_compat_attrs`: exposes `.container_function` only when safe (never assigns `None`, since `wrap_attn` checks `hasattr`).
- `apply_span_gains` / `resolve_block_index_and_check_seq` / `make_kv_steering_override`: shared slice scaling, sequence-length guard, and zero-retention container unwrapping.

## 4. RTX 4080 Benchmark Results

### Stage 1: CUDA Peak VRAM & LSE Speedup

| Benchmark | Tensor Spec | Measured Result |
| :--- | :--- | :--- |
| Comfy Kitchen INT8 container peak VRAM | BF16 `[1, 24, 24576, 128]` | Direct / `loop_noop` / `loop_steered` / `lighting_noop` / `midblock_noop`: all **`648.6 MB`** (**`0.0 MB`** overhead) |
| Retained `q_raw/k_raw/v_raw` control | BF16 `[1, 24, 24576, 128]` | `792.6 MB` (`+144.0 MB` extra peak VRAM, eliminated by fix) |
| `_balanced_attention_group` LSE | BF16 `[1, 6, 24576, 128]` | Efficient `24.94 ms` → FlashAttn2 **`14.74 ms`** (**`1.69×`**, `mean_abs_diff=2e-5`) |
| `_sdpa_with_lse` LSE | BF16 `[1, 6, 24576, 128]` | Efficient `22.47 ms` → FlashAttn2 **`13.00 ms`** (**`1.73×`**, `mean_abs_diff=1.9e-5`) |
| `ComfyUI-H3-FastStream` detection | `ref_img` / `bridge_target` / `slot0` | All `detected=True`, `block10=False`, `block31=True`, `0` `.attn.forward` patches |
| 4-backend GPU smoke test | `comfy_kitchen_int8` / `sol` / `sage` / `pytorch` | All `all_finite=True`, `neg_qk_ok=True` |

### Stage 2: Live ComfyUI H3 End-to-End Matrix (`minimax_h3_ref2va_int8_convrot`, `576×576`, `73f`, `4 steps`)

| Mode | Backend | `exec_s` | `wall_s` | `vram_free` | Log Verification |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `normal_cont` (`S=12253`) | `ComfyKitchen` | **`22.18 s`** | `26.19 s` | `14.42 GB` | 13 exact-LSE lighting blocks active |
| `normal_cont` (`S=12253`) | `SageAttention` | `22.80 s` | `26.32 s` | `14.43 GB` | 13 exact-LSE lighting blocks active |
| `normal_cont` (`S=12253`) | `SolAttn` | `34.28 s` | `38.21 s` | `14.43 GB` | `[Sol-Attn] active` (not bypassed) |
| `normal_cont` (`S=12253`) | `H3FastStream` | `39.52 s` | `42.68 s` | `14.44 GB` | `[lighting=sage] dense_int8=37 ext_attn=13 fallback=0` |
| `seamless_loop` (`S=12723`) | `H3FastStream` | **`21.28 s`** | `24.20 s` | `14.58 GB` | Steps 2–4 `4.20–4.42s/step`, `ext_attn=50 fallback=0` |
| `seamless_loop` (`S=12723`) | `SageAttention` | `22.50 s` | `24.99 s` | `14.58 GB` | `Native K-steering [8:30] + 13` |
| `seamless_loop` (`S=12723`) | `SolAttn` | `26.91 s` | `28.96 s` | `14.58 GB` | `[Sol-Attn] active` (not bypassed) |
| `seamless_loop` (`S=12723`) | `ComfyKitchen` (isolated A/B) | **`18.97–19.07 s`** | `21.16–22.28 s` | `14.58 GB` | `graph breaks: 7, rogues: 0` (single `91.60 s` transient spike observed right after FastStream `aimdo_trimmed=True`) |

Isolated A/B (distinct seeds, no preceding FastStream run): `SageAttention` `19.10 s`, `ComfyKitchen` `Seamless Loop` `19.07 s / 18.97 s`, `ComfyKitchen` `Original` bridge (13 lighting blocks) `18.48 s`. Non-contiguous `qkv.split` microbenchmark (`S=12723`): direct `9.56 ms`, in-place K-steering `9.48 ms`, contiguous clone `9.40 ms`.

## 5. Regression Verification

- `python -m unittest discover -s tests -p "test_*.py"`: `437` passed (`skipped=1`).
- Top-level `def test_*` functions: `45` passed, `0` failed.
- Frontend JS tests (`test_clip_bin_frontend.cjs`, `test_continuation_ui.mjs`, and `node --check web/*.js`): all passed.
- `tests/test_attn_compat.py` covers negative `Q·K` monotonicity, query-scope isolation & external-ref pure-AC DC removal, FastStream closure contract, weakref container early release (including `loop_steered`), unified stacked override unwrapping, `TokenRefiner` shift guards, `lse_disabled` latching, and native-backend `av_decouple` key-drop.
