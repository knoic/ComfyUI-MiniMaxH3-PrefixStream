"""Unit tests for universal attention backend compatibility (`pipeline/attn_compat.py`).

Verifies every `optimized_attention_override` hook in PrefixStream interoperates cleanly
with:
- Comfy Kitchen (`--use-ck-attention` global, `ModelAttentionBackend` override, and
  checkpoint-embedded `preferred_attention` for `comfy_kitchen_int8` / `sol` / `spark`),
  including `.container_function` peak-VRAM preservation
- ComfyUI-sol-attn (`prev_override` without `.container_function` must NEVER be bypassed)
- H3-FastStream / SLA (`.is_dense_step` preserved)
- SageAttention / FlashAttention / xFormers / PyTorch SDPA (no spurious `.container_function`)
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.anchor_sink import _make_lighting_attn_override
from pipeline.av_decouple_attn import attach_v2a_decouple_wrapper
from pipeline.loop_guidance import (
    LOOP_CONVERGENCE_ACTIVE_KEY,
    LOOP_SIGMA_VALUE_KEY,
    attach_loop_convergence_wrapper,
    clear_loop_convergence_patches,
)
from pipeline.midblock_attn_sink import attach_midblock_attn_sink_wrapper
from pipeline.one_take_guard import attach_onetake_seam_identity_attn_wrapper


class _DummyContainer:
    __slots__ = ("tensor",)

    def __init__(self, tensor):
        self.tensor = tensor

    def peek(self):
        if self.tensor is None:
            raise RuntimeError("attention tensor container has already been consumed")
        return self.tensor

    def take(self):
        t = self.peek()
        self.tensor = None
        return t


class _DummyAttn(nn.Module):
    def __init__(self, hidden: int = 16, heads: int = 2, pref_fn=None):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.comfy_attention = types.SimpleNamespace(function=pref_fn)


class _DummyBlock(nn.Module):
    def __init__(self, hidden: int = 16, heads: int = 2, pref_fn=None):
        super().__init__()
        self.attn = _DummyAttn(hidden, heads, pref_fn=pref_fn)


class _FakeModelPatcher:
    def __init__(self, n_blocks: int = 48, block_prefs=None):
        prefs = block_prefs or {}
        dm = types.SimpleNamespace(
            blocks=nn.ModuleList([_DummyBlock(pref_fn=prefs.get(i)) for i in range(n_blocks)])
        )
        self.model = types.SimpleNamespace(diffusion_model=dm)
        self.model_options = {"transformer_options": {}}
        self.object_patches = {}
        self.wrappers = {}

    def clone(self):
        c = _FakeModelPatcher.__new__(_FakeModelPatcher)
        c.model = self.model
        c.model_options = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in self.model_options.items()
        }
        if "transformer_options" in c.model_options:
            c.model_options["transformer_options"] = dict(c.model_options["transformer_options"])
        c.object_patches = dict(self.object_patches)
        c.wrappers = {k: dict(v) for k, v in self.wrappers.items()}
        return c

    def get_model_object(self, name: str):
        if name == "diffusion_model":
            return self.model.diffusion_model
        raise KeyError(name)

    def add_wrapper_with_key(self, outer_key, key, fn):
        self.wrappers.setdefault(str(outer_key), {})[key] = fn

    def remove_wrappers_with_key(self, outer_key, key):
        self.wrappers.get(str(outer_key), {}).pop(key, None)


def _mock_comfy_attn(global_fn):
    attn_mod = types.SimpleNamespace(optimized_attention=global_fn)
    modules_mod = types.SimpleNamespace(attention=attn_mod)
    ldm_mod = types.SimpleNamespace(modules=modules_mod)
    comfy_mod = types.SimpleNamespace(ldm=ldm_mod)
    return {
        "comfy": comfy_mod,
        "comfy.ldm": ldm_mod,
        "comfy.ldm.modules": modules_mod,
        "comfy.ldm.modules.attention": attn_mod,
    }


def _make_layout():
    return types.SimpleNamespace(
        seq_len=17,
        signature=(4, 13, 2, 2, 10),
        segments=[(0, 4, "text"), (4, 17, "video")],
    )


class TestAttentionCompatibility(unittest.TestCase):
    def test_loop_guidance_all_backends(self):
        layout = _make_layout()
        q = torch.ones(1, 2, 17, 4)
        k_in = torch.ones(1, 2, 17, 4)
        v = torch.ones(1, 2, 17, 4)
        topts_s = {
            "minimax_h3_layout": layout,
            "block_index": 12,
            LOOP_CONVERGENCE_ACTIVE_KEY: True,
            LOOP_SIGMA_VALUE_KEY: 0.95,
        }
        topts_noop = {
            "minimax_h3_layout": layout,
            "block_index": 2,
            LOOP_CONVERGENCE_ACTIVE_KEY: True,
            LOOP_SIGMA_VALUE_KEY: 0.95,
        }

        # 1. ModelAttentionBackend("comfy kitchen attention") override with container_function
        seen = {}

        def ck_cf(qc, kc, vc, heads, *args, **kwargs):
            seen["kind"] = "model_ck_cf"
            seen["qc"] = qc
            seen["kc"] = kc
            seen["k"] = kc.peek().clone()
            return vc.take()

        def prev_ck_ov(func, fq, fk, fv, heads, *args, **kwargs):
            seen["kind"] = "model_ck_dense"
            return func(fq, fk, fv, heads, *args, **kwargs)

        prev_ck_ov.container_function = ck_cf
        mp = _FakeModelPatcher()
        mp.model_options["transformer_options"]["optimized_attention_override"] = prev_ck_ov
        patched = attach_loop_convergence_wrapper(mp, lead_steps=3, keep_steps=10, strength=1.50)
        ov = patched.model_options["transformer_options"]["optimized_attention_override"]
        self.assertTrue(hasattr(ov, "container_function"))
        qc, kc, vc = _DummyContainer(q), _DummyContainer(k_in), _DummyContainer(v)
        ov.container_function(qc, kc, vc, 2, skip_reshape=True, transformer_options=topts_s)
        self.assertEqual(seen["kind"], "model_ck_cf")
        self.assertIs(seen["qc"], qc)
        self.assertIsInstance(seen["kc"], _DummyContainer)
        self.assertAlmostEqual(float(seen["k"][:, :, 14:17].mean().item()), 1.08, places=5)
        self.assertAlmostEqual(float(seen["k"][:, :, 4:7].mean().item()), 1.0 / 1.05, places=5)
        self.assertTrue(torch.all(k_in == 1.0))
        cleaned = clear_loop_convergence_patches(patched)
        self.assertIs(cleaned.model_options["transformer_options"]["optimized_attention_override"], prev_ck_ov)

        # 2. Global --use-ck-attention + mixed checkpoint preferred_attention (int8 container + sol/spark non-container)
        def global_ck_cf(qc, kc, vc, heads, *args, **kwargs):
            seen["kind"] = "global_ck_cf"
            seen["k"] = kc.peek().clone()
            return vc.take()

        def global_ck_fn(fq, fk, fv, heads, *args, **kwargs):
            seen["kind"] = "global_ck_fn"
            return fv

        global_ck_fn.container_function = global_ck_cf

        def pref_int8_cf(qc, kc, vc, heads, *args, **kwargs):
            seen["kind"] = "pref_int8_cf"
            seen["k"] = kc.peek().clone()
            return vc.take()

        def pref_int8_fn(fq, fk, fv, heads, *args, **kwargs):
            seen["kind"] = "pref_int8_fn"
            return fv

        pref_int8_fn.container_function = pref_int8_cf

        def pref_sol_fn(fq, fk, fv, heads, *args, **kwargs):
            seen["kind"] = "pref_sol_fn"
            seen["k"] = fk.clone()
            return fv

        with patch.dict(sys.modules, _mock_comfy_attn(global_ck_fn)):
            mp2 = _FakeModelPatcher(block_prefs={12: pref_int8_fn, 14: pref_sol_fn})
            p2 = attach_loop_convergence_wrapper(mp2, lead_steps=3, keep_steps=10, strength=1.50)
            ov2 = p2.model_options["transformer_options"]["optimized_attention_override"]
            self.assertTrue(hasattr(ov2, "container_function"))

            # Block 12 -> pref_int8_cf (preserves containers + K-steered)
            ov2.container_function(_DummyContainer(q), _DummyContainer(k_in), _DummyContainer(v), 2, skip_reshape=True, transformer_options=topts_s)
            self.assertEqual(seen["kind"], "pref_int8_cf")
            self.assertAlmostEqual(float(seen["k"][:, :, 14:17].mean().item()), 1.08, places=5)

            # Block 14 -> pref_sol_fn (unpacked, NOT bypassed to global_ck_cf, still K-steered!)
            topts_14 = dict(topts_s, block_index=14)
            ov2.container_function(_DummyContainer(q), _DummyContainer(k_in), _DummyContainer(v), 2, skip_reshape=True, transformer_options=topts_14)
            self.assertEqual(seen["kind"], "pref_sol_fn")
            self.assertAlmostEqual(float(seen["k"][:, :, 14:17].mean().item()), 1.08, places=5)

            # Block 2 -> global_ck_cf (unmodified)
            ov2.container_function(_DummyContainer(q), _DummyContainer(k_in), _DummyContainer(v), 2, skip_reshape=True, transformer_options=topts_noop)
            self.assertEqual(seen["kind"], "global_ck_cf")
            self.assertTrue(torch.equal(seen["k"], k_in))

            # 3. ComfyUI-sol-attn (prev_override without container_function) while global HAS it -> must NOT expose container_function!
            def prev_sol_ov(func, fq, fk, fv, heads, *args, **kwargs):
                seen["kind"] = "sol_override"
                seen["k"] = fk.clone()
                return fv

            mp3 = _FakeModelPatcher()
            mp3.model_options["transformer_options"]["optimized_attention_override"] = prev_sol_ov
            p3 = attach_loop_convergence_wrapper(mp3, lead_steps=3, keep_steps=10, strength=1.50)
            ov3 = p3.model_options["transformer_options"]["optimized_attention_override"]
            self.assertFalse(hasattr(ov3, "container_function"))
            ov3(global_ck_fn, q, k_in, v, 2, skip_reshape=True, transformer_options=topts_s)
            self.assertEqual(seen["kind"], "sol_override")
            self.assertAlmostEqual(float(seen["k"][:, :, 14:17].mean().item()), 1.08, places=5)

            # 4. H3-FastStream (prev_override with .is_dense_step, no container_function)
            def prev_fs_ov(func, fq, fk, fv, heads, *args, **kwargs):
                return func(fq, fk, fv, heads, *args, **kwargs)

            dense_marker = lambda step: step == 0
            prev_fs_ov.is_dense_step = dense_marker
            mp4 = _FakeModelPatcher()
            mp4.model_options["transformer_options"]["optimized_attention_override"] = prev_fs_ov
            p4 = attach_loop_convergence_wrapper(mp4, lead_steps=3, keep_steps=10, strength=1.50)
            ov4 = p4.model_options["transformer_options"]["optimized_attention_override"]
            self.assertFalse(hasattr(ov4, "container_function"))
            self.assertIs(getattr(ov4, "is_dense_step", None), dense_marker)

        # 5. SageAttention / FlashAttn / PyTorch SDPA (no container_function anywhere)
        def sage_fn(fq, fk, fv, heads, *args, **kwargs):
            seen["kind"] = "sage_fn"
            seen["k"] = fk.clone()
            return fv

        with patch.dict(sys.modules, _mock_comfy_attn(sage_fn)):
            mp5 = _FakeModelPatcher()
            p5 = attach_loop_convergence_wrapper(mp5, lead_steps=3, keep_steps=10, strength=1.50)
            ov5 = p5.model_options["transformer_options"]["optimized_attention_override"]
            self.assertFalse(hasattr(ov5, "container_function"))
            ov5(sage_fn, q, k_in, v, 2, skip_reshape=True, transformer_options=topts_s)
            self.assertEqual(seen["kind"], "sage_fn")
            self.assertAlmostEqual(float(seen["k"][:, :, 14:17].mean().item()), 1.08, places=5)

    def test_other_overrides_preserve_containers_dense_step_and_sol_attn(self):
        q = torch.randn(1, 2, 16, 8)
        k = torch.randn(1, 2, 16, 8)
        v = torch.randn(1, 2, 16, 8)
        dense_marker = lambda step: step < 2

        calls = []

        def ck_cf(qc, kc, vc, heads, *args, **kwargs):
            calls.append(("ck_cf", isinstance(qc, _DummyContainer), kwargs.get("transformer_options", {}).get("block_index")))
            return vc.take().transpose(1, 2).reshape(1, 16, 16)

        def ck_fn(fq, fk, fv, heads, *args, **kwargs):
            calls.append(("ck_fn", isinstance(fq, _DummyContainer), kwargs.get("transformer_options", {}).get("block_index")))
            return fv.transpose(1, 2).reshape(1, 16, 16)

        ck_fn.container_function = ck_cf

        def prev_ck_ov(func, fq, fk, fv, heads, *args, **kwargs):
            return ck_fn(fq, fk, fv, heads, *args, **kwargs)

        prev_ck_ov.container_function = ck_cf
        prev_ck_ov.is_dense_step = dense_marker

        def prev_sol_ov(func, fq, fk, fv, heads, *args, **kwargs):
            calls.append(("sol", False, kwargs.get("transformer_options", {}).get("block_index")))
            return fv.transpose(1, 2).reshape(1, 16, 16)

        # Builder list: (name, attach_fn, noop_block_idx, target_block_idx)
        builders = [
            (
                "midblock",
                lambda mp: attach_midblock_attn_sink_wrapper(mp, prefix_steps=4, enabled=True).model_options["transformer_options"]["optimized_attention_override"],
                2,
                18,
            ),
            (
                "one_take",
                lambda mp: attach_onetake_seam_identity_attn_wrapper(mp, prefix_steps=4, enabled=True).model_options["transformer_options"]["optimized_attention_override"],
                2,
                12,
            ),
            (
                "v2a_decouple",
                lambda mp: attach_v2a_decouple_wrapper(mp, prefix_steps=4, enabled=True, alpha=0.5, block_indices=(10, 12)).model_options["transformer_options"]["optimized_attention_override"],
                2,
                12,
            ),
            (
                "lighting",
                lambda mp: _make_lighting_attn_override(
                    mp.model_options["transformer_options"].get("optimized_attention_override"),
                    prefix_steps=4,
                    balance=1.6,
                    mode="ref_img",
                ),
                2,
                31,
            ),
        ]

        with patch.dict(sys.modules, _mock_comfy_attn(ck_fn)):
            for name, build_ov, noop_b, target_b in builders:
                # Comfy Kitchen + is_dense_step
                calls.clear()
                mp_ck = _FakeModelPatcher()
                mp_ck.model_options["transformer_options"]["optimized_attention_override"] = prev_ck_ov
                ov_ck = build_ov(mp_ck)
                self.assertTrue(hasattr(ov_ck, "container_function"), f"{name} missing container_function")
                self.assertIs(getattr(ov_ck, "is_dense_step", None), dense_marker, f"{name} dropped is_dense_step")

                # Non-target block passes straight through to ck_cf with unconsumed containers
                qc, kc, vc = _DummyContainer(q), _DummyContainer(k), _DummyContainer(v)
                ov_ck.container_function(qc, kc, vc, 2, skip_reshape=True, transformer_options={"block_index": noop_b, "minimax_h3_ref_lighting_active": True})
                self.assertEqual(calls, [("ck_cf", True, noop_b)], f"{name} failed container passthrough on noop block")

                # Target block without layout cleanly unpacks and falls back to prev_ck_ov -> ck_fn
                calls.clear()
                ov_ck.container_function(
                    _DummyContainer(q), _DummyContainer(k), _DummyContainer(v),
                    2, skip_reshape=True,
                    transformer_options={"block_index": target_b, "minimax_h3_ref_lighting_active": True},
                )
                self.assertEqual(len(calls), 1, f"{name} target fallback should call backend once")

                # Sol-Attn override without container_function MUST NOT expose container_function
                mp_sol = _FakeModelPatcher()
                mp_sol.model_options["transformer_options"]["optimized_attention_override"] = prev_sol_ov
                ov_sol = build_ov(mp_sol)
                self.assertFalse(hasattr(ov_sol, "container_function"), f"{name} would bypass Sol-Attn prev_override")

                calls.clear()
                ov_sol(ck_fn, q, k, v, 2, skip_reshape=True, transformer_options={"block_index": noop_b, "minimax_h3_ref_lighting_active": True})
                self.assertEqual(calls, [("sol", False, noop_b)], f"{name} bypassed Sol-Attn")


if __name__ == "__main__":
    unittest.main()
