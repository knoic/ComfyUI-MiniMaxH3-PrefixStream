"""Universal attention backend compatibility helpers for PrefixStream overrides.

Ensures every `optimized_attention_override` hook in this repository interoperates
cleanly with all ComfyUI & custom-node attention backends:
- SageAttention / SageAttention3 (`--use-sage-attention`, `attention_sage`)
- Comfy Kitchen (`--use-ck-attention`, `ModelAttentionBackend("comfy kitchen attention")`,
  and checkpoint-embedded `ComfyAttention` `preferred_attention` for
  `comfy_kitchen_int8` / `comfy_kitchen_sol` / `comfy_kitchen_spark`), including
  `.container_function` prequantization to save peak Q/K/V VRAM
- Sol-Attn (`ComfyUI-sol-attn`, `optimized_attention_override` without `.container_function`)
- H3-FastStream / SLA (`optimized_attention_override` with `.is_dense_step`)
- FlashAttention / xFormers / PyTorch SDPA
"""
from __future__ import annotations

import contextlib
from typing import Any, Callable, Dict, Optional, Sequence, Tuple


def pause_malloc_graph(sync: bool = False):
    """Pause ComfyUI's malloc_graph recorder around dynamic LSE/cache allocations."""
    try:
        from comfy.model_prefetch import pause_malloc_graph as _comfy_pause

        return _comfy_pause(sync=sync)
    except Exception:
        return contextlib.nullcontext()


def resolve_head_chunks(topts: Any, h_all: int, s_len: int) -> int:
    """Resolve head chunk count: honors explicit `minimax_head_chunks`, else VRAM-safe `min(4, h)`."""
    h = max(1, int(h_all))
    if isinstance(topts, dict):
        explicit = topts.get("minimax_head_chunks")
        if explicit:
            return max(1, min(int(explicit), h))
    return min(4, h)


def _resolve_diffusion_model(model_patcher: Any) -> Optional[Any]:
    if model_patcher is None:
        return None
    if hasattr(model_patcher, "get_model_object"):
        try:
            dm = model_patcher.get_model_object("diffusion_model")
            if dm is not None and hasattr(dm, "blocks"):
                return dm
        except Exception:
            pass
    inner = getattr(model_patcher, "model", None)
    if inner is not None:
        dm = getattr(inner, "diffusion_model", None)
        if dm is not None and hasattr(dm, "blocks"):
            return dm
    if hasattr(model_patcher, "blocks"):
        return model_patcher
    return None


def extract_block_preferred_attentions(model_patcher: Any) -> Dict[int, Callable]:
    """Return `{block_index: comfy_attention.function}` for blocks with checkpoint-preferred kernels."""
    dm = _resolve_diffusion_model(model_patcher)
    blocks = getattr(dm, "blocks", None) if dm is not None else None
    if blocks is None:
        return {}
    prefs: Dict[int, Callable] = {}
    for b_idx, blk in enumerate(blocks):
        attn = getattr(blk, "attn", None)
        comfy_attn = getattr(attn, "comfy_attention", None)
        fn = getattr(comfy_attn, "function", None)
        if callable(fn):
            prefs[int(b_idx)] = fn
    return prefs


def is_in_training() -> bool:
    try:
        import comfy.model_management as mm

        return bool(getattr(mm, "in_training", False))
    except Exception:
        return False


def get_global_optimized_attention() -> Optional[Callable]:
    try:
        import comfy.ldm.modules.attention as comfy_attn

        fn = getattr(comfy_attn, "optimized_attention", None)
        return fn if callable(fn) else None
    except Exception:
        return None


def get_global_container_function() -> Optional[Callable]:
    opt = get_global_optimized_attention()
    cf = getattr(opt, "container_function", None) if opt is not None else None
    return cf if callable(cf) else None


def _take_container(val: Any) -> Any:
    if hasattr(val, "take"):
        return val.take()
    return val


def _peek_container(val: Any) -> Any:
    if hasattr(val, "peek"):
        return val.peek()
    return val


def call_attention_fallback(
    func: Callable,
    q: Any,
    k: Any,
    v: Any,
    heads: int,
    *args: Any,
    prev_override: Optional[Callable] = None,
    block_prefs: Optional[Dict[int, Callable]] = None,
    b_idx: Optional[int] = None,
    **kwargs: Any,
) -> Any:
    """Delegate attention matching ComfyUI `wrap_attn` precedence.

    1. `prev_override` (e.g. `ModelAttentionBackend`, `Sol-Attn`, `FastStream`)
    2. Checkpoint `preferred_attention.function` for `b_idx` (inference only)
    3. Backend `func` (`optimized_attention`)
    """
    if prev_override is not None:
        return prev_override(func, q, k, v, heads, *args, **kwargs)
    if block_prefs and b_idx is not None and not is_in_training():
        pref_fn = block_prefs.get(int(b_idx))
        if callable(pref_fn):
            return pref_fn(q, k, v, heads, *args, **kwargs)
    return func(q, k, v, heads, *args, **kwargs)


def resolve_container_dispatch(
    prev_override: Optional[Callable],
    block_prefs: Optional[Dict[int, Callable]] = None,
) -> Optional[Callable]:
    """Return a container-aware dispatcher ONLY when safe to expose `.container_function`.

    When `prev_override` is present without `.container_function` (e.g. `Sol-Attn`,
    `FastStream`), returns `None` so `wrap_attn` unpacks containers and never bypasses
    `prev_override`.
    """
    if prev_override is not None:
        prev_cf = getattr(prev_override, "container_function", None)
        if not callable(prev_cf):
            return None

        def _prev_dispatch(q_c, k_c, v_c, heads, *args, b_idx: Optional[int] = None, **kwargs):
            return prev_cf(q_c, k_c, v_c, heads, *args, **kwargs)

        return _prev_dispatch

    global_cf = get_global_container_function()
    has_pref_cf = any(callable(getattr(fn, "container_function", None)) for fn in (block_prefs or {}).values())
    if not callable(global_cf) and not has_pref_cf:
        return None

    def _global_or_pref_dispatch(q_c, k_c, v_c, heads, *args, b_idx: Optional[int] = None, **kwargs):
        if block_prefs and b_idx is not None and not is_in_training():
            pref_fn = block_prefs.get(int(b_idx))
            if callable(pref_fn):
                pref_cf = getattr(pref_fn, "container_function", None)
                if callable(pref_cf):
                    return pref_cf(q_c, k_c, v_c, heads, *args, **kwargs)
                return pref_fn(
                    _take_container(q_c),
                    _take_container(k_c),
                    _take_container(v_c),
                    heads,
                    *args,
                    **kwargs,
                )
        if callable(global_cf):
            return global_cf(q_c, k_c, v_c, heads, *args, **kwargs)
        opt = get_global_optimized_attention()
        if opt is None:
            raise RuntimeError("No global optimized_attention backend available for container dispatch.")
        return opt(
            _take_container(q_c),
            _take_container(k_c),
            _take_container(v_c),
            heads,
            *args,
            **kwargs,
        )

    return _global_or_pref_dispatch


def attach_override_compat_attrs(
    override: Callable,
    prev_override: Optional[Callable],
    *,
    block_prefs: Optional[Dict[int, Callable]] = None,
    container_override: Optional[Callable] = None,
    passthrough_predicate: Optional[Callable[[Any, Any, Any, int, Dict[str, Any]], Tuple[bool, Optional[int]]]] = None,
) -> Callable:
    """Attach `.is_dense_step` and (only when safe) `.container_function` onto `override`.

    Never sets `.container_function = None`, because ComfyUI's `wrap_attn` tests
    `hasattr(optimized_attention_override, "container_function")` rather than truthiness.
    """
    if prev_override is not None and hasattr(prev_override, "is_dense_step"):
        override.is_dense_step = prev_override.is_dense_step  # type: ignore[attr-defined]

    if container_override is not None:
        if resolve_container_dispatch(prev_override, block_prefs) is not None:
            override.container_function = container_override  # type: ignore[attr-defined]
    elif passthrough_predicate is not None:
        dispatch = resolve_container_dispatch(prev_override, block_prefs)
        if dispatch is not None:
            def _passthrough_container_fn(q_c, k_c, v_c, heads, *args, **kwargs):
                pt, b_idx = passthrough_predicate(
                    _peek_container(q_c),
                    _peek_container(k_c),
                    _peek_container(v_c),
                    heads,
                    kwargs,
                )
                if pt:
                    return dispatch(q_c, k_c, v_c, heads, *args, b_idx=b_idx, **kwargs)
                raw_func = get_global_optimized_attention()
                return override(
                    raw_func,
                    _take_container(q_c),
                    _take_container(k_c),
                    _take_container(v_c),
                    heads,
                    *args,
                    **kwargs,
                )

            override.container_function = _passthrough_container_fn  # type: ignore[attr-defined]
    return override


def apply_span_gains(
    tensor: Any,
    span_gains: Sequence[Tuple[int, int, float]],
    seq_dim: int,
) -> Any:
    """Scale contiguous sequence slices of `tensor` by per-span gains.

    Performs zero-copy in-place `.mul_()` on CUDA inference tensors and clones
    on CPU or when `requires_grad=True` so caller inputs stay untouched.
    """
    if tensor is None or not span_gains:
        return tensor
    s_len = int(tensor.shape[seq_dim])
    valid = [
        (int(a), int(b), float(g))
        for a, b, g in span_gains
        if 0 <= int(a) < int(b) <= s_len and abs(float(g) - 1.0) >= 1e-5
    ]
    if not valid:
        return tensor
    if bool(getattr(tensor, "is_cuda", False)) and not bool(getattr(tensor, "requires_grad", False)):
        target = tensor
    else:
        target = tensor.clone()
    if seq_dim == 2:
        for a, b, g in valid:
            target[:, :, a:b].mul_(g)
    else:
        for a, b, g in valid:
            target[:, a:b].mul_(g)
    return target


def resolve_block_index_and_check_seq(
    topts: Any,
    call_state: Dict[str, Any],
    layout: Any,
    seq_len: int,
) -> Tuple[Optional[int], bool]:
    """Validate `seq_len` against `layout` before advancing `call_state["block_idx"]`.

    Prevents short `TokenRefiner` text-sequence calls from shifting block indices.
    """
    explicit_b = (
        int(topts["block_index"])
        if (isinstance(topts, dict) and topts.get("block_index") is not None)
        else None
    )
    if layout is None or not hasattr(layout, "segments") or not hasattr(layout, "signature"):
        return explicit_b, False
    layout_len = getattr(layout, "seq_len", None)
    if layout_len is not None and int(seq_len) != int(layout_len):
        return explicit_b, False
    video_seg = next((s for s in layout.segments if s[2] == "video"), None)
    if video_seg is None or int(video_seg[1]) > int(seq_len):
        return explicit_b, False
    if explicit_b is not None:
        return explicit_b, True
    b_idx = int(call_state.get("block_idx", 0))
    call_state["block_idx"] = b_idx + 1
    return b_idx, True


def is_anchor_lighting_override(ov: Any) -> bool:
    """True only for `anchor_sink._make_lighting_attn_override`, never sibling hooks sharing FastStream's marker."""
    if ov is None:
        return False
    if getattr(ov, "_minimax_h3_anchor_lighting_override", False):
        return True
    if not getattr(ov, "_minimax_h3_lighting_override", False):
        return False
    return not (
        getattr(ov, "_minimax_h3_loop_override", False)
        or getattr(ov, "_minimax_h3_midblock_override", False)
        or getattr(ov, "_minimax_h3_onetake_attn_override", False)
        or getattr(ov, "_minimax_h3_v2a_decouple", False)
    )


def unwrap_all_prefixstream_overrides(topts: Dict[str, Any]) -> bool:
    """Peel all outermost PrefixStream `optimized_attention_override` wrappers.

    Stops at the first non-PrefixStream override (e.g. FastStream, Sol-Attn,
    Comfy Kitchen) or removes the key if none remains.
    """
    if not isinstance(topts, dict):
        return False
    ov = topts.get("optimized_attention_override")
    changed = False
    while ov is not None:
        if getattr(ov, "_minimax_h3_loop_override", False):
            ov = getattr(ov, "_minimax_prev_loop_override", None)
            changed = True
        elif (
            getattr(ov, "_minimax_h3_anchor_lighting_override", False)
            or getattr(ov, "_minimax_h3_lighting_override", False)
            or getattr(ov, "_minimax_h3_midblock_override", False)
            or getattr(ov, "_minimax_h3_onetake_attn_override", False)
            or getattr(ov, "_minimax_h3_v2a_decouple", False)
        ):
            ov = getattr(ov, "_minimax_prev_override", None)
            changed = True
        else:
            break
    if changed:
        if ov is None:
            topts.pop("optimized_attention_override", None)
        else:
            topts["optimized_attention_override"] = ov
    return changed


def make_kv_steering_override(
    prev_override: Optional[Callable],
    block_prefs: Optional[Dict[int, Callable]],
    steer_fn: Callable[[Any, Any, Any, int, Dict[str, Any]], Tuple[Optional[Any], Optional[Any], Optional[int]]],
    *,
    faststream_active_blocks: Optional[Any] = None,
    faststream_active_key: Optional[str] = None,
    faststream_block_cache: Optional[Dict[int, Any]] = None,
    faststream_lse_disabled: Optional[Dict[str, Any]] = None,
) -> Callable:
    """Build a backend-agnostic `optimized_attention_override` around `steer_fn`.

    `steer_fn(q, k, v, heads, kwargs)` returns `(k_new, v_new, b_idx)` where `None`
    or identity means unmodified. When safe, attaches `.container_function` peeking
    raw tensors without consuming `q_c` so Comfy Kitchen INT8 prequantization keeps
    its peak-VRAM savings even on steered blocks. When `faststream_active_blocks`
    and `faststream_active_key` are supplied, exposes the closure variables and
    marker expected by `ComfyUI-H3-FastStream` so inactive blocks keep native
    sparse/dense INT8 fast paths.
    """
    active_blocks = faststream_active_blocks
    active_key = faststream_active_key
    block_cache = faststream_block_cache
    lse_disabled = faststream_lse_disabled

    def _override(func, q, k, v, heads, *args, **kwargs):
        if active_key == "":
            return block_cache, active_blocks, lse_disabled
        k_new, v_new, b_idx = steer_fn(q, k, v, heads, kwargs)
        return call_attention_fallback(
            func,
            q,
            k if k_new is None else k_new,
            v if v_new is None else v_new,
            heads,
            *args,
            prev_override=prev_override,
            block_prefs=block_prefs,
            b_idx=b_idx,
            **kwargs,
        )

    if isinstance(active_blocks, (set, frozenset)) and isinstance(active_key, str):
        _override._minimax_h3_lighting_override = True  # type: ignore[attr-defined]
        _override._minimax_prev_override = prev_override  # type: ignore[attr-defined]

    dispatch = resolve_container_dispatch(prev_override, block_prefs)
    container_override = None
    if dispatch is not None:

        def _container_override(q_c, k_c, v_c, heads, *args, **kwargs):
            k_new, v_new, b_idx = steer_fn(
                _peek_container(q_c),
                _peek_container(k_c),
                _peek_container(v_c),
                heads,
                kwargs,
            )
            if k_new is None or k_new is _peek_container(k_c):
                k_arg = k_c
            else:
                k_arg = type(k_c)(k_new) if hasattr(k_c, "peek") else k_new
                if hasattr(k_c, "take"):
                    k_c.take()
                del k_c
            if v_new is None or v_new is _peek_container(v_c):
                v_arg = v_c
            else:
                v_arg = type(v_c)(v_new) if hasattr(v_c, "peek") else v_new
                if hasattr(v_c, "take"):
                    v_c.take()
                del v_c
            del k_new, v_new
            return dispatch(q_c, k_arg, v_arg, heads, *args, b_idx=b_idx, **kwargs)

        container_override = _container_override

    return attach_override_compat_attrs(
        _override,
        prev_override,
        block_prefs=block_prefs,
        container_override=container_override,
    )
