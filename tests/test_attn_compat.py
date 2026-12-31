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

import gc
import sys
import types
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.anchor_sink import (
    _attach_lighting_block_attention_patches,
    _make_lighting_attn_override,
    clear_anchor_sink_patches,
)
from pipeline.av_decouple_attn import AV_DECOUPLE_WRAPPER_KEY, attach_v2a_decouple_wrapper
from pipeline.loop_guidance import (
    LOOP_CONVERGENCE_ACTIVE_KEY,
    LOOP_SIGMA_VALUE_KEY,
    LOOP_SIGMA_WRAPPER_KEY,
    attach_loop_convergence_wrapper,
    clear_loop_convergence_patches,
)
from pipeline.midblock_attn_sink import attach_midblock_attn_sink_wrapper
from pipeline.one_take_guard import (
    ONETAKE_ATTN_ACTIVE_KEY,
    attach_onetake_seam_identity_attn_wrapper,
)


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

    def test_negative_qk_direction_preserved(self):
        # Layout: text(4) + char(4) + r2v(2*4=8) + ref_audio(4) + audio(12) + video(12*4=48) = 80
        layout = types.SimpleNamespace(
            seq_len=80,
            signature=(4, 12, 4, 4, 12),
            segments=[
                (0, 4, "text"),
                (4, 8, "ref_img"),
                (8, 16, "ref_img"),
                (16, 20, "ref_audio"),
                (20, 32, "audio"),
                (32, 80, "video"),
            ],
        )
        # Positive q with negative k on anchor/ref tokens -> Q*K < 0 (scaling K would invert sign!)
        q = torch.ones(1, 2, 80, 8)
        k = torch.zeros(1, 2, 80, 8)
        v = torch.zeros(1, 2, 80, 8)
        # Background prefix/body keys = 0 (logit 0), anchor/ref keys = -1 (logit < 0)
        k[:, :, 4:16] = -1.0
        v[:, :, 4:16] = 10.0  # anchor value
        # For bridge_target, right target [32+9*4 : 80] = [68:80] has negative Q*K and value 10
        k_br = torch.zeros(1, 2, 80, 8)
        v_br = torch.zeros(1, 2, 80, 8)
        k_br[:, :, 68:80] = -1.0
        v_br[:, :, 68:80] = 10.0
        # For slot0, slot 0 [32:36] has negative Q*K and value 10
        k_s0 = torch.zeros(1, 2, 80, 8)
        v_s0 = torch.zeros(1, 2, 80, 8)
        k_s0[:, :, 32:36] = -1.0
        v_s0[:, :, 32:36] = 10.0
        # For midblock tail attenuation, prefix tail [32+3*4 : 32+5*4] = [44:52] has negative Q*K and value -10
        k_mb = k.clone()
        v_mb = v.clone()
        k_mb[:, :, 44:52] = -1.0
        v_mb[:, :, 44:52] = -10.0
        # For ref_img DC removal check, give non-constant value across heads on body queries using non-uniform q
        q_dc = q.clone()
        q_dc[:, :, 56:80, 0] = 1.5
        q_dc[:, :, 56:80, 1] = 0.5
        q_dc[:, :, 56::4] += 0.3

        def _base_sdpa(qq, kk, vv):
            return torch.nn.functional.scaled_dot_product_attention(qq, kk, vv)

        # 1. anchor_sink: ref_img (with root sink so dc_retain=1.0), bridge_target, slot0
        lay_root_ref = types.SimpleNamespace(
            seq_len=80,
            signature=(4, 12, 4, 4, 12),
            segments=[
                (0, 4, "text"),
                (4, 12, "cond"),
                (12, 16, "ref_img"),
                (16, 20, "ref_audio"),
                (20, 32, "audio"),
                (32, 80, "video"),
            ],
        )
        ov_ref = _make_lighting_attn_override(None, prefix_steps=5, balance=2.0, mode="ref_img")
        base_ref = _base_sdpa(q, k, v)
        out_ref = ov_ref(
            lambda *a, **kw: torch.zeros_like(q), q, k, v, 2,
            skip_reshape=True, skip_output_reshape=True,
            transformer_options={
                "block_index": 31,
                "minimax_h3_ref_lighting_active": True,
                "minimax_h3_layout": lay_root_ref,
                "minimax_h3_sink_cond_indices": [0],
            },
        )
        self.assertGreater(float(out_ref[:, :, 60:80].mean().item()), float(base_ref[:, :, 60:80].mean().item()))

        ov_br = _make_lighting_attn_override(None, prefix_steps=4, balance=2.0, mode="bridge_target", bridge_keep_steps=9)
        base_br = _base_sdpa(q, k_br, v_br)
        out_br = ov_br(
            lambda *a, **kw: torch.zeros_like(q), q, k_br, v_br, 2,
            skip_reshape=True, skip_output_reshape=True,
            transformer_options={"block_index": 31, "minimax_h3_bridge_lighting_active": True, "minimax_h3_layout": layout},
        )
        self.assertGreater(float(out_br[:, :, 56:68].mean().item()), float(base_br[:, :, 56:68].mean().item()))

        ov_s0 = _make_lighting_attn_override(None, prefix_steps=4, balance=2.0, mode="slot0")
        base_s0 = _base_sdpa(q, k_s0, v_s0)
        out_s0 = ov_s0(
            lambda *a, **kw: torch.zeros_like(q), q, k_s0, v_s0, 2,
            skip_reshape=True, skip_output_reshape=True,
            transformer_options={"block_index": 31, "minimax_h3_keystone_active": True, "minimax_h3_layout": layout},
        )
        self.assertGreater(float(out_s0[:, :, 56:80].mean().item()), float(base_s0[:, :, 56:80].mean().item()))

        # 2. midblock_attn_sink (unified_split_av=True and False): r2v boosted, negative-logit tail suppressed
        for unified, b_idx in ((True, 31), (False, 18)):
            mp_mb = attach_midblock_attn_sink_wrapper(
                _FakeModelPatcher(), prefix_steps=5, enabled=True, unified_split_av=unified, tail_scale=0.5,
            )
            ov_mb = mp_mb.model_options["transformer_options"]["optimized_attention_override"]
            base_mb = _base_sdpa(q, k_mb, v_mb)
            out_mb = ov_mb(
                lambda *a, **kw: torch.zeros_like(q), q, k_mb, v_mb, 2,
                skip_reshape=True, skip_output_reshape=True,
                transformer_options={"block_index": b_idx, "minimax_h3_ref_lighting_active": True, "minimax_h3_layout": layout},
            )
            # Both boosting +10 anchor AND attenuating -10 tail strictly increase output mean!
            self.assertGreater(float(out_mb[:, :, 60:80].mean().item()), float(base_mb[:, :, 60:80].mean().item()), f"unified={unified}")

        # 3. one_take_guard: seam tail boost moves seam output strictly toward +10 tail even when Q*K < 0
        k_ot = torch.zeros(1, 2, 80, 8)
        v_ot = torch.zeros(1, 2, 80, 8)
        k_ot[:, :, 40:52] = -1.0  # trailing 3 prefix steps: va=32, [2..5)*4=[8..20) -> 40..52
        v_ot[:, :, 40:52] = 10.0
        mp_ot = attach_onetake_seam_identity_attn_wrapper(
            _FakeModelPatcher(), prefix_steps=5, seam_tail_boost=1.8, enabled=True,
        )
        ov_ot = mp_ot.model_options["transformer_options"]["optimized_attention_override"]
        base_ot = _base_sdpa(q, k_ot, v_ot)
        out_ot = ov_ot(
            lambda *a, **kw: torch.zeros_like(q), q, k_ot, v_ot, 2,
            skip_reshape=True, skip_output_reshape=True,
            transformer_options={"block_index": 10, "minimax_h3_layout": layout},
        )
        self.assertGreater(float(out_ot[:, :, 52:60].mean().item()), float(base_ot[:, :, 52:60].mean().item()))

    def test_query_scoping_and_external_ref_ac_only_preserved(self):
        # External constant ref_img (white studio backdrop) with varied body queries
        # text(4) + char(6) + audio(10) + video(10*4=40) = 60
        layout = types.SimpleNamespace(
            seq_len=60,
            signature=(4, 10, 4, 4, 10),
            segments=[
                (0, 4, "text"),
                (4, 10, "ref_img"),
                (10, 20, "audio"),
                (20, 60, "video"),
            ],
        )
        torch.manual_seed(7)
        q = torch.randn(1, 2, 60, 8)
        k = torch.randn(1, 2, 60, 8)
        v = torch.randn(1, 2, 60, 8)
        v[:, :, 4:10] = 5.0  # constant external backdrop tint
        base = torch.nn.functional.scaled_dot_product_attention(q, k, v)

        # anchor_sink ref_img (external only -> dc_retain=0.0)
        ov_ref = _make_lighting_attn_override(None, prefix_steps=4, balance=2.0, mode="ref_img")
        out_ref = ov_ref(
            lambda *a, **kw: torch.zeros_like(q), q, k, v, 2,
            skip_reshape=True, skip_output_reshape=True,
            transformer_options={"block_index": 31, "minimax_h3_ref_lighting_active": True, "minimax_h3_layout": layout},
        )
        # text(0..4), ref_img(4..10), audio(10..20), prefix(20..36), seam_guard(36..40) bit-exact
        self.assertTrue(torch.allclose(out_ref[:, :, :40], base[:, :, :40], atol=1e-5))
        # Per-frame spatial mean shift on generated body [40:60] (5 frames * 4 tokens) must vanish
        diff_ref = (out_ref[:, :, 40:60] - base[:, :, 40:60]).view(1, 2, 5, 4, 8)
        self.assertLess(float(diff_ref.mean(dim=3).abs().max().item()), 1e-5)

        # midblock_attn_sink (unified_split_av=True, external char_i only; isolate char AC by setting tail_scale_late=1.0)
        mp_mb = attach_midblock_attn_sink_wrapper(
            _FakeModelPatcher(), prefix_steps=4, enabled=True, unified_split_av=True, tail_scale_late=1.0,
        )
        ov_mb = mp_mb.model_options["transformer_options"]["optimized_attention_override"]
        out_mb = ov_mb(
            lambda *a, **kw: torch.zeros_like(q), q, k, v, 2,
            skip_reshape=True, skip_output_reshape=True,
            transformer_options={"block_index": 31, "minimax_h3_ref_lighting_active": True, "minimax_h3_layout": layout},
        )
        # text, ref_img, audio, prefix, and 2-step seam guard (20 + 6*4 = 44) untouched
        self.assertTrue(torch.allclose(out_mb[:, :, :44], base[:, :, :44], atol=1e-5))
        diff_mb = (out_mb[:, :, 44:60] - base[:, :, 44:60]).view(1, 2, 4, 4, 8)
        self.assertLess(float(diff_mb.mean(dim=3).abs().max().item()), 1e-5)

        # one_take_guard (seam_tail_boost=1.0 -> seam & prefix untouched, char_i pure AC on body)
        mp_ot = attach_onetake_seam_identity_attn_wrapper(
            _FakeModelPatcher(), prefix_steps=4, seam_tail_boost=1.0, seam_steps=2, enabled=True,
        )
        ov_ot = mp_ot.model_options["transformer_options"]["optimized_attention_override"]
        out_ot = ov_ot(
            lambda *a, **kw: torch.zeros_like(q), q, k, v, 2,
            skip_reshape=True, skip_output_reshape=True,
            transformer_options={"block_index": 36, "minimax_h3_layout": layout},
        )
        self.assertTrue(torch.allclose(out_ot[:, :, :44], base[:, :, :44], atol=1e-5))
        diff_ot = (out_ot[:, :, 44:60] - base[:, :, 44:60]).view(1, 2, 4, 4, 8)
        self.assertLess(float(diff_ot.mean(dim=3).abs().max().item()), 1e-5)

    def test_faststream_lighting_override_closure_contract_and_zero_attn_forward_patches(self):
        def _extract_closure(fn):
            vars_map = {}
            code = getattr(fn, "__code__", None)
            closure = getattr(fn, "__closure__", None)
            if code is not None and closure is not None:
                for name, cell in zip(code.co_freevars, closure):
                    try:
                        vars_map[name] = cell.cell_contents
                    except ValueError:
                        pass
            return vars_map

        for mode in ("ref_img", "bridge_target", "slot0"):
            mp = _FakeModelPatcher()
            prev_ov = lambda *a, **kw: None
            mp.model_options["transformer_options"]["optimized_attention_override"] = prev_ov
            n_patched = _attach_lighting_block_attention_patches(
                mp,
                prefix_steps=4,
                balance=1.6,
                mode=mode,
                include_ref_img=True,
                bridge_keep_steps=(9 if mode == "bridge_target" else None),
            )
            self.assertGreater(n_patched, 0, mode)
            self.assertFalse(any(k.endswith(".attn.forward") for k in mp.object_patches), mode)
            ov = mp.model_options["transformer_options"]["optimized_attention_override"]
            self.assertTrue(getattr(ov, "_minimax_h3_lighting_override", False), mode)
            self.assertIs(getattr(ov, "_minimax_prev_override", None), prev_ov, mode)
            cv = _extract_closure(ov)
            self.assertIsInstance(cv.get("active_blocks"), (set, frozenset), mode)
            self.assertIsInstance(cv.get("active_key"), str, mode)
            self.assertIsInstance(cv.get("block_cache"), dict, mode)
            self.assertIsInstance(cv.get("lse_disabled"), dict, mode)

    def test_comfy_kitchen_container_early_release_weakref(self):
        layout = _make_layout()
        alive = {}

        def _make_inputs(seq_len):
            qt = torch.ones(1, 2, seq_len, 4)
            kt = torch.ones(1, 2, seq_len, 4)
            vt = torch.ones(1, 2, seq_len, 4)
            refs = (weakref.ref(qt), weakref.ref(kt), weakref.ref(vt))
            containers = (_DummyContainer(qt), _DummyContainer(kt), _DummyContainer(vt))
            return refs, containers

        def _make_ck_prev(label):
            def _ck_cf(qc, kc, vc, heads, *args, **kwargs):
                q_t = qc.take()
                k_t = kc.take()
                v_t = vc.take()
                del q_t, k_t, v_t
                gc.collect()
                alive[label] = (
                    refs_holder["q"]() is not None,
                    refs_holder["k"]() is not None,
                    refs_holder["v"]() is not None,
                )
                return torch.zeros(1, 2, int(kwargs.get("_seq_len", 17)), 4)

            def _prev(func, fq, fk, fv, heads, *args, **kwargs):
                return func(fq, fk, fv, heads, *args, **kwargs)

            _prev.container_function = _ck_cf
            return _prev

        refs_holder = {}
        cases = [
            (
                "loop_noop",
                lambda mp: attach_loop_convergence_wrapper(mp, lead_steps=3, keep_steps=10, strength=1.50).model_options["transformer_options"]["optimized_attention_override"],
                {"block_index": 2, "minimax_h3_layout": layout, LOOP_CONVERGENCE_ACTIVE_KEY: True, LOOP_SIGMA_VALUE_KEY: 0.95},
            ),
            (
                "loop_steered",
                lambda mp: attach_loop_convergence_wrapper(mp, lead_steps=3, keep_steps=10, strength=1.50).model_options["transformer_options"]["optimized_attention_override"],
                {"block_index": 12, "minimax_h3_layout": layout, LOOP_CONVERGENCE_ACTIVE_KEY: True, LOOP_SIGMA_VALUE_KEY: 0.95},
            ),
            (
                "midblock_noop",
                lambda mp: attach_midblock_attn_sink_wrapper(mp, prefix_steps=4, enabled=True).model_options["transformer_options"]["optimized_attention_override"],
                {"block_index": 2, "minimax_h3_ref_lighting_active": True},
            ),
            (
                "lighting_noop",
                lambda mp: _make_lighting_attn_override(mp.model_options["transformer_options"]["optimized_attention_override"], prefix_steps=4, balance=1.6, mode="ref_img"),
                {"block_index": 2, "minimax_h3_ref_lighting_active": True},
            ),
            (
                "one_take_noop",
                lambda mp: attach_onetake_seam_identity_attn_wrapper(mp, prefix_steps=4, enabled=True).model_options["transformer_options"]["optimized_attention_override"],
                {"block_index": 2},
            ),
            (
                "v2a_decouple_noop",
                lambda mp: attach_v2a_decouple_wrapper(mp, prefix_steps=4, enabled=True, alpha=0.5, block_indices=(10, 12)).model_options["transformer_options"]["optimized_attention_override"],
                {"block_index": 2},
            ),
        ]

        with patch.dict(sys.modules, _mock_comfy_attn(lambda *a, **kw: None)):
            for label, build_ov, topts in cases:
                mp = _FakeModelPatcher()
                mp.model_options["transformer_options"]["optimized_attention_override"] = _make_ck_prev(label)
                ov = build_ov(mp)
                refs, (qc, kc, vc) = _make_inputs(17)
                refs_holder["q"], refs_holder["k"], refs_holder["v"] = refs
                ov.container_function(qc, kc, vc, 2, skip_reshape=True, skip_output_reshape=True, transformer_options=topts, _seq_len=17)
                del qc, kc, vc
                self.assertEqual(alive[label], (False, False, False), f"{label} retained raw Q/K/V during dispatch: {alive[label]}")

    def test_av_decouple_key_drop_uses_native_backend(self):
        drop_calls = []

        def _drop_backend(fq, fk, fv, heads, **kw):
            drop_calls.append((int(fq.shape[2]), int(fk.shape[2])))
            return torch.zeros_like(fq)

        av_layout = types.SimpleNamespace(
            signature=(1, 10, 1, 2),
            segments=[(0, 20, "video"), (20, 30, "audio")],
        )
        mp_av = attach_v2a_decouple_wrapper(
            _FakeModelPatcher(), prefix_steps=3, alpha=0.0, target="tail", min_sigma=0.72, enabled=True
        )
        diff_fn = mp_av.wrappers["diffusion_model"][AV_DECOUPLE_WRAPPER_KEY]
        ov_av = mp_av.model_options["transformer_options"]["optimized_attention_override"]
        qa = torch.randn(1, 4, 30, 16)
        ka = torch.randn(1, 4, 30, 16)
        va = torch.randn(1, 4, 30, 16)
        diff_fn(
            lambda *a, **kw: ov_av(
                _drop_backend, qa, ka, va, 4,
                skip_reshape=True, skip_output_reshape=True,
                transformer_options={"minimax_h3_layout": av_layout, "minimax_head_chunks": 2},
            ),
            [qa], torch.tensor([900.0]),
        )
        self.assertEqual(drop_calls, [(30, 30), (14, 27)])

    def test_classify_head_forcing_balances_no_efficient_sdpa_and_exact_roles(self):
        from pipeline.anchor_sink import _classify_head_forcing_balances

        h, s_len, hd = 4, 32, 8
        q = torch.zeros(1, h, s_len, hd)
        k = torch.zeros(1, h, s_len, hd)
        v = torch.randn(1, h, s_len, hd)
        ki = torch.tensor([0, 1], dtype=torch.long)
        ci_mem = torch.tensor([2, 3, 4, 5], dtype=torch.long)
        ci_local = torch.tensor([6, 7], dtype=torch.long)

        # Head 0 -> anchor (ki), Head 1 -> memory (ci_mem), Head 2 -> local (ci_local), Head 3 -> anchor (ki)
        q[:, :, 8:32, 0] = 6.0
        k[:, 0, ki, 0] = 4.0
        k[:, 1, ci_mem, 0] = 4.0
        k[:, 2, ci_local, 0] = 4.0
        k[:, 3, ki, 0] = 4.0

        def _forbid(*args, **kwargs):
            raise AssertionError("_scaled_dot_product_efficient_attention must not be called")

        def _run(dev):
            qd, kd, vd = q.to(dev), k.to(dev), v.to(dev)
            kid, cmd, cld = ki.to(dev), ci_mem.to(dev), ci_local.to(dev)
            if dev == "cuda":
                qd, kd, vd = qd.bfloat16(), kd.bfloat16(), vd.bfloat16()
            orig = torch.ops.aten._scaled_dot_product_efficient_attention
            setattr(torch.ops.aten, "_scaled_dot_product_efficient_attention", _forbid)
            try:
                bal = _classify_head_forcing_balances(
                    qd, kd, vd, kid, cld, cmd, (8, 32),
                    anchor_bal=2.4, memory_bal=1.6, local_bal=1.05,
                )
            finally:
                setattr(torch.ops.aten, "_scaled_dot_product_efficient_attention", orig)
            vals = bal.view(-1).cpu().tolist()
            self.assertAlmostEqual(vals[0], 2.4, places=5)
            self.assertAlmostEqual(vals[1], 1.6, places=5)
            self.assertAlmostEqual(vals[2], 1.05, places=5)
            self.assertAlmostEqual(vals[3], 2.4, places=5)

        _run("cpu")
        if torch.cuda.is_available():
            _run("cuda")

    def test_adaptive_head_chunks_single_pass_matches_chunked_exact(self):
        from pipeline.attn_compat import resolve_head_chunks
        import pipeline.midblock_attn_sink as mb_mod
        import torch.nn.functional as F

        # VRAM-safe default 4 (clamped to h) & explicit override clamp
        self.assertEqual(resolve_head_chunks({}, 24, 12253), 4)
        self.assertEqual(resolve_head_chunks({}, 24, 16384), 4)
        self.assertEqual(resolve_head_chunks({}, 24, 24576), 4)
        self.assertEqual(resolve_head_chunks({}, 24, 40000), 4)
        self.assertEqual(resolve_head_chunks({}, 2, 12253), 2)
        self.assertEqual(resolve_head_chunks({"minimax_head_chunks": 3}, 24, 12253), 3)
        self.assertEqual(resolve_head_chunks({"minimax_head_chunks": 1}, 24, 12253), 1)
        self.assertEqual(resolve_head_chunks({"minimax_head_chunks": 99}, 4, 40000), 4)

        # Direct numerical parity: sparse top-k gather vs reference dense scatter + matmul (CPU)
        torch.manual_seed(123)
        kt_all = torch.randn(1, 3, 24, 8)
        vt_all = torch.randn(1, 3, 24, 8)
        r2v_idx = torch.arange(0, 12, dtype=torch.long)
        tail_idx = torch.arange(12, 24, dtype=torch.long)
        k_sp, v_sp = mb_mod.cleanse_tail_kv_soft_on_manifold(kt_all, vt_all, r2v_idx, tail_idx, tau=0.2, beta=0.5, topk=4, chunk=64)
        kt_ref, vt_ref = kt_all.index_select(2, tail_idx), vt_all.index_select(2, tail_idx)
        kr_ref, vr_ref = kt_all.index_select(2, r2v_idx), vt_all.index_select(2, r2v_idx)
        k_mu = torch.cat([kt_ref, kr_ref], dim=2).mean(dim=2, keepdim=True)
        sc = torch.matmul(F.normalize(kt_ref - k_mu, dim=-1), F.normalize(kr_ref - k_mu, dim=-1).transpose(-2, -1))
        top_s, top_i = sc.topk(4, dim=-1)
        w = torch.softmax(top_s / 0.10, dim=-1)
        w_full = torch.zeros_like(sc)
        w_full.scatter_(-1, top_i, w)
        k_m = torch.matmul(w_full, kr_ref)
        v_m = torch.matmul(w_full, vr_ref)
        gamma = 0.5 * ((top_s[..., 0] - 0.2) / 0.25).clamp(0.0, 1.0).unsqueeze(-1)
        self.assertTrue(torch.allclose(k_sp, kt_ref + gamma * (k_m - kt_ref), atol=1e-5))
        self.assertTrue(torch.allclose(v_sp, vt_ref + gamma * (v_m - vt_ref), atol=1e-5))

        layout = types.SimpleNamespace(
            seq_len=80,
            signature=(4, 12, 4, 4, 12),
            segments=[
                (0, 4, "text"),
                (4, 8, "ref_img"),
                (8, 16, "ref_img"),
                (16, 20, "ref_audio"),
                (20, 32, "audio"),
                (32, 80, "video"),
            ],
        )
        torch.manual_seed(42)
        q = torch.randn(1, 4, 80, 8)
        k = torch.randn(1, 4, 80, 8)
        v = torch.randn(1, 4, 80, 8)

        pause_events = []

        class _MockPause:
            def __init__(self, sync=False):
                self.sync = sync

            def __enter__(self):
                pause_events.append("enter")
                return self

            def __exit__(self, *args):
                pause_events.append("exit")
                return False

        mp_mod = types.SimpleNamespace(pause_malloc_graph=_MockPause)
        comfy_mod = types.SimpleNamespace(model_prefetch=mp_mod)
        mock_mods = {"comfy": comfy_mod, "comfy.model_prefetch": mp_mod}

        with patch.dict(sys.modules, mock_mods):
            # 1. _make_lighting_attn_override: 1 vs 4 chunks exact + pause_malloc_graph invoked
            ov_l1 = _make_lighting_attn_override(None, prefix_steps=5, balance=1.8, mode="ref_img", head_forcing=True)
            ov_l4 = _make_lighting_attn_override(None, prefix_steps=5, balance=1.8, mode="ref_img", head_forcing=True)
            base_topts = {
                "block_index": 31,
                "minimax_h3_ref_lighting_active": True,
                "minimax_h3_layout": layout,
            }
            out_l1 = ov_l1(
                lambda *a, **kw: torch.zeros_like(q), q, k, v, 4,
                skip_reshape=True, skip_output_reshape=True,
                transformer_options=dict(base_topts, minimax_head_chunks=1),
            )
            out_l4 = ov_l4(
                lambda *a, **kw: torch.zeros_like(q), q, k, v, 4,
                skip_reshape=True, skip_output_reshape=True,
                transformer_options=dict(base_topts, minimax_head_chunks=4),
            )
            self.assertTrue(torch.allclose(out_l1, out_l4, atol=1e-5))
            self.assertGreaterEqual(pause_events.count("enter"), 2)
            self.assertEqual(pause_events.count("enter"), pause_events.count("exit"))

            # 2. attach_midblock_attn_sink_wrapper(unified_split_av=True): 1 vs 4 exact + hoisted tail cleanse called ONCE
            pause_events.clear()
            cleanse_calls = []
            real_cleanse = mb_mod.cleanse_tail_kv_soft_on_manifold

            def _counting_cleanse(*args, **kwargs):
                cleanse_calls.append(1)
                return real_cleanse(*args, **kwargs)

            with patch.object(mb_mod, "cleanse_tail_kv_soft_on_manifold", side_effect=_counting_cleanse):
                mp_mb1 = attach_midblock_attn_sink_wrapper(
                    _FakeModelPatcher(), prefix_steps=5, enabled=True, unified_split_av=True, tail_vc_beta=0.35,
                )
                mp_mb4 = attach_midblock_attn_sink_wrapper(
                    _FakeModelPatcher(), prefix_steps=5, enabled=True, unified_split_av=True, tail_vc_beta=0.35,
                )
                ov_mb1 = mp_mb1.model_options["transformer_options"]["optimized_attention_override"]
                ov_mb4 = mp_mb4.model_options["transformer_options"]["optimized_attention_override"]
                out_m1 = ov_mb1(
                    lambda *a, **kw: torch.zeros_like(q), q, k, v, 4,
                    skip_reshape=True, skip_output_reshape=True,
                    transformer_options=dict(base_topts, minimax_head_chunks=1),
                )
                calls_after_1 = len(cleanse_calls)
                out_m4 = ov_mb4(
                    lambda *a, **kw: torch.zeros_like(q), q, k, v, 4,
                    skip_reshape=True, skip_output_reshape=True,
                    transformer_options=dict(base_topts, minimax_head_chunks=4),
                )
                calls_after_4 = len(cleanse_calls) - calls_after_1
            self.assertTrue(torch.allclose(out_m1, out_m4, atol=1e-5))
            self.assertEqual(calls_after_1, 1)
            self.assertEqual(calls_after_4, 1)
            self.assertGreaterEqual(pause_events.count("enter"), 2)
            self.assertEqual(pause_events.count("enter"), pause_events.count("exit"))

    def test_faststream_protocol_recognition_and_grouped_parity(self):
        import importlib.util

        def _closure_map(fn):
            names = fn.__code__.co_freevars
            cells = fn.__closure__ or ()
            return {n: c.cell_contents for n, c in zip(names, cells)}

        def _fallback_extract(ov):
            if ov is None or not getattr(ov, "_minimax_h3_lighting_override", False):
                return None
            cm = _closure_map(ov)
            ab, ak = cm.get("active_blocks"), cm.get("active_key")
            if not isinstance(ab, (set, frozenset)) or not isinstance(ak, str):
                return None
            return {
                "override": ov,
                "prev_override": getattr(ov, "_minimax_prev_override", None),
                "active_blocks": ab,
                "active_key": ak,
                "block_cache": cm.get("block_cache") if isinstance(cm.get("block_cache"), dict) else None,
                "lse_disabled": cm.get("lse_disabled") if isinstance(cm.get("lse_disabled"), dict) else None,
            }

        def _fallback_active(info, b_idx, topts):
            if info is None:
                return False
            dis = info.get("lse_disabled")
            if dis is not None and dis.get("flag", False):
                return False
            return b_idx in info["active_blocks"] and bool(topts.get(info["active_key"], False))

        extract_fn, active_fn = _fallback_extract, _fallback_active
        fs_dir = ROOT.parent / "ComfyUI-H3-FastStream"
        comfy_root = ROOT.parent.parent
        if (fs_dir / "fast_block.py").exists() and (comfy_root / "comfy").exists():
            added_path = False
            if str(comfy_root) not in sys.path:
                sys.path.insert(0, str(comfy_root))
                added_path = True
            try:
                pkg_name = "_h3_fs_compat_test"
                pkg = types.ModuleType(pkg_name)
                pkg.__path__ = [str(fs_dir)]
                sys.modules[pkg_name] = pkg
                spec = importlib.util.spec_from_file_location(f"{pkg_name}.fast_block", fs_dir / "fast_block.py")
                fb_mod = importlib.util.module_from_spec(spec)
                sys.modules[f"{pkg_name}.fast_block"] = fb_mod
                spec.loader.exec_module(fb_mod)
                extract_fn = fb_mod._extract_lighting_override
                active_fn = fb_mod._is_lighting_block_active
            finally:
                if added_path:
                    sys.path.remove(str(comfy_root))
                sys.modules.pop("_h3_fs_compat_test.fast_block", None)
                sys.modules.pop("_h3_fs_compat_test", None)

        # 1. All 4 overrides recognized by FastStream _extract_lighting_override & _is_lighting_block_active
        mp_a = _FakeModelPatcher(n_blocks=50)
        ov_a = _make_lighting_attn_override(None, prefix_steps=4, balance=1.6, mode="ref_img")
        mp_a.model_options["transformer_options"]["optimized_attention_override"] = ov_a
        mp_a.model_options["transformer_options"]["minimax_h3_ref_lighting_active"] = True

        mp_l = attach_loop_convergence_wrapper(
            _FakeModelPatcher(n_blocks=50), lead_steps=3, keep_steps=10, strength=1.50, lighting_balance=1.60
        )
        ov_l = mp_l.model_options["transformer_options"]["optimized_attention_override"]

        mp_m = attach_midblock_attn_sink_wrapper(
            _FakeModelPatcher(n_blocks=50), prefix_steps=4, enabled=True, unified_split_av=True
        )
        mp_m.model_options["transformer_options"]["minimax_h3_ref_lighting_active"] = True
        ov_m = mp_m.model_options["transformer_options"]["optimized_attention_override"]

        mp_o = attach_onetake_seam_identity_attn_wrapper(
            _FakeModelPatcher(n_blocks=50), prefix_steps=4, enabled=True
        )
        ov_o = mp_o.model_options["transformer_options"]["optimized_attention_override"]

        cases = [
            ("anchor_sink", ov_a, "minimax_h3_ref_lighting_active", 31, 2, mp_a.model_options["transformer_options"]),
            ("loop_guidance", ov_l, LOOP_CONVERGENCE_ACTIVE_KEY, 12, 2, mp_l.model_options["transformer_options"]),
            ("midblock_attn_sink", ov_m, "minimax_h3_ref_lighting_active", 18, 2, mp_m.model_options["transformer_options"]),
            ("one_take_guard", ov_o, ONETAKE_ATTN_ACTIVE_KEY, 22, 12, mp_o.model_options["transformer_options"]),
        ]
        for name, ov, exp_key, active_b, inactive_b, topts in cases:
            info = extract_fn(ov)
            self.assertIsNotNone(info, f"{name} not recognized by FastStream")
            self.assertEqual(info["active_key"], exp_key, f"{name} wrong active_key")
            self.assertTrue(active_fn(info, active_b, topts), f"{name} block {active_b} should be active")
            self.assertFalse(active_fn(info, inactive_b, topts), f"{name} block {inactive_b} should be inactive")

        # 2. Dynamic active_blocks shrinking on low-sigma steps for loop_guidance
        loop_info = extract_fn(ov_l)
        sigma_wrap = mp_l.wrappers["diffusion_model"][LOOP_SIGMA_WRAPPER_KEY]
        self.assertTrue(active_fn(loop_info, 12, mp_l.model_options["transformer_options"]))
        self.assertTrue(active_fn(loop_info, 31, mp_l.model_options["transformer_options"]))
        sigma_wrap(lambda *a, **kw: None, torch.zeros(1), torch.tensor([100.0]), None, dict(mp_l.model_options["transformer_options"]))
        self.assertFalse(active_fn(loop_info, 12, mp_l.model_options["transformer_options"]))
        self.assertTrue(active_fn(loop_info, 31, mp_l.model_options["transformer_options"]))
        sigma_wrap(lambda *a, **kw: None, torch.zeros(1), torch.tensor([900.0]), None, dict(mp_l.model_options["transformer_options"]))
        self.assertTrue(active_fn(loop_info, 12, mp_l.model_options["transformer_options"]))
        self.assertTrue(active_fn(loop_info, 31, mp_l.model_options["transformer_options"]))

        # 3. Grouped 3x14-head loop_guidance matches full 42-head output bit-exactly
        layout = types.SimpleNamespace(
            seq_len=17,
            signature=(4, 13, 2, 2, 10),
            segments=[(0, 4, "text"), (4, 17, "video")],
        )
        torch.manual_seed(99)
        q42 = torch.randn(1, 42, 17, 4)
        k42 = torch.randn(1, 42, 17, 4)
        v42 = torch.randn(1, 42, 17, 4)
        topts_42 = {
            "minimax_h3_layout": layout,
            "block_index": 12,
            LOOP_CONVERGENCE_ACTIVE_KEY: True,
            LOOP_SIGMA_VALUE_KEY: 0.90,
        }
        id_attn = lambda fq, fk, fv, heads, *a, **kw: fk.clone()
        full_k = ov_l(id_attn, q42, k42, v42, 42, skip_reshape=True, transformer_options=topts_42)
        group_parts = [
            ov_l(
                id_attn,
                q42[:, s:s + 14],
                k42[:, s:s + 14],
                v42[:, s:s + 14],
                14,
                skip_reshape=True,
                transformer_options=dict(topts_42, minimax_head_chunks=1),
            )
            for s in (0, 14, 28)
        ]
        self.assertTrue(torch.equal(full_k, torch.cat(group_parts, dim=1)))

        # 4. Lifecycle isolation: clear_anchor_sink_patches preserves sibling hooks; clear_loop_convergence_patches unwraps loop;
        #    midblock and one_take cleanly subsume anchor_sink.
        for label, mp_sib, marker in (
            ("loop", mp_l, "_minimax_h3_loop_override"),
            ("midblock", mp_m, "_minimax_h3_midblock_override"),
            ("one_take", mp_o, "_minimax_h3_onetake_attn_override"),
        ):
            kept = clear_anchor_sink_patches(mp_sib)
            kept_ov = kept.model_options["transformer_options"].get("optimized_attention_override")
            self.assertTrue(getattr(kept_ov, marker, False), f"clear_anchor_sink_patches unwrapped {label}")

        cleaned_l = clear_loop_convergence_patches(mp_l)
        self.assertNotIn("optimized_attention_override", cleaned_l.model_options["transformer_options"])

        mp_base_a = _FakeModelPatcher(n_blocks=50)
        mp_base_a.model_options["transformer_options"]["optimized_attention_override"] = _make_lighting_attn_override(
            None, prefix_steps=4, balance=1.6, mode="ref_img"
        )
        sub_m = attach_midblock_attn_sink_wrapper(mp_base_a, prefix_steps=4, enabled=True, unified_split_av=True)
        self.assertIsNone(sub_m.model_options["transformer_options"]["optimized_attention_override"]._minimax_prev_override)
        sub_o = attach_onetake_seam_identity_attn_wrapper(mp_base_a, prefix_steps=4, enabled=True)
        self.assertIsNone(sub_o.model_options["transformer_options"]["optimized_attention_override"]._minimax_prev_override)

    def test_v211_stacked_cleanup_bounds_and_token_refiner_guards(self):
        from pipeline.anchor_sink import _make_lighting_attn_override
        from pipeline.av_decouple_attn import attach_v2a_decouple_wrapper
        from pipeline.continuation_orchestrator import clear_all_continuation_wrappers
        from pipeline.midblock_attn_sink import attach_midblock_attn_sink_wrapper
        from pipeline.one_take_guard import attach_onetake_seam_identity_attn_wrapper

        # 1. Stacked anchor_sink -> midblock(legacy) -> v2a_decouple all peel cleanly
        base_ov = lambda func, q, k, v, heads, *a, **kw: q
        mp = _FakeModelPatcher(n_blocks=50)
        mp.model_options["transformer_options"]["optimized_attention_override"] = base_ov
        mp.model_options["transformer_options"]["optimized_attention_override"] = _make_lighting_attn_override(
            base_ov, prefix_steps=4, balance=1.6, mode="ref_img"
        )
        mp = attach_midblock_attn_sink_wrapper(mp, prefix_steps=4, enabled=True, unified_split_av=False)
        mp = attach_v2a_decouple_wrapper(mp, prefix_steps=4, alpha=0.0, enabled=True)
        cleaned = clear_all_continuation_wrappers(mp)
        self.assertIs(cleaned.model_options["transformer_options"].get("optimized_attention_override"), base_ov)

        # 2. _make_lighting_attn_override rejects short k/q even when block_index is set
        layout = _make_layout()
        ov_ref = _make_lighting_attn_override(None, prefix_steps=4, balance=1.6, mode="ref_img")
        q_short = torch.randn(1, 2, 10, 8)
        k_short = torch.randn(1, 2, 10, 8)
        v_short = torch.randn(1, 2, 10, 8)
        fb = lambda q, k, v, heads, *a, **kw: torch.full_like(q, 42.0)
        res = ov_ref(
            fb, q_short, k_short, v_short, 2,
            skip_reshape=True, skip_output_reshape=True,
            transformer_options={"minimax_h3_layout": layout, "block_index": 31, "minimax_h3_ref_lighting_active": True},
        )
        self.assertTrue(torch.all(res == 42.0))

        # 3. av_decouple_attn does not shift block_idx or pass block_index=0 on short TokenRefiner calls
        seen_pref = []
        av_layout = types.SimpleNamespace(
            seq_len=24,
            signature=(4, 10, 2, 2, 10),
            segments=[(0, 4, "text"), (4, 20, "video"), (20, 24, "audio")],
        )
        prefs = {
            i: (lambda q, k, v, h, *a, _i=i, **kw: (seen_pref.append(_i), q)[1])
            for i in range(50)
        }
        mp_dec = _FakeModelPatcher(n_blocks=50, block_prefs=prefs)
        mp_dec = attach_v2a_decouple_wrapper(mp_dec, prefix_steps=4, alpha=0.0, enabled=True)
        dm_wrap = mp_dec.wrappers["diffusion_model"]["minimax_h3_v2a_decouple"]
        ov_dec = mp_dec.model_options["transformer_options"]["optimized_attention_override"]
        fb_id = lambda q, k, v, heads, *a, **kw: q

        def _exec_step(x, timestep, context, *a, **kw):
            # 2 short TokenRefiner calls must bypass block_prefs[0..1]
            ov_dec(fb_id, torch.randn(1, 2, 6, 8), torch.randn(1, 2, 6, 8), torch.randn(1, 2, 6, 8), 2,
                   skip_reshape=True, skip_output_reshape=True, transformer_options={"minimax_h3_layout": av_layout})
            ov_dec(fb_id, torch.randn(1, 2, 6, 8), torch.randn(1, 2, 6, 8), torch.randn(1, 2, 6, 8), 2,
                   skip_reshape=True, skip_output_reshape=True, transformer_options={"minimax_h3_layout": av_layout})
            return None

        dm_wrap(_exec_step, None, torch.tensor([900.0]), None)
        self.assertEqual(seen_pref, [])

        # 4. onetake seam_set skipped when seam_tail_boost == 1.0
        mp_ot = _FakeModelPatcher(n_blocks=50)
        mp_ot = attach_onetake_seam_identity_attn_wrapper(mp_ot, prefix_steps=4, seam_tail_boost=1.0, char_ac_balance=1.3, enabled=True)
        ov_ot = mp_ot.model_options["transformer_options"]["optimized_attention_override"]
        self.assertTrue(ov_ot(fb, q_short, k_short, v_short, 2, skip_reshape=True, transformer_options={"block_index": 12}).eq(42.0).all())



if __name__ == "__main__":
    unittest.main()
