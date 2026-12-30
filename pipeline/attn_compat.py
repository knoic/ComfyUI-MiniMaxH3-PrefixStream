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

from typing import Any, Callable, Dict, Optional, Tuple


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
