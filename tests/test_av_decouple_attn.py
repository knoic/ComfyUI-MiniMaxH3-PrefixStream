"""Unit tests proving LSE v->a attenuation equals an explicit logit bias mask to FP32 precision."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from pipeline.av_decouple_attn import (
    AV_DECOUPLE_WRAPPER_KEY,
    attach_v2a_decouple_wrapper,
    compute_v2a_attenuation_delta,
)


def _naive_biased_sdpa(q, k, v, a_idx, alpha):
    scale = 1.0 / math.sqrt(q.shape[-1])
    logits = (q @ k.transpose(-2, -1)) * scale
    if alpha <= 0.0:
        logits[:, :, :, a_idx] = -1e9
    else:
        logits[:, :, :, a_idx] = logits[:, :, :, a_idx] + math.log(alpha)
    w = torch.softmax(logits, dim=-1)
    return w @ v


def test_lse_attenuation_matches_explicit_mask_exact():
    torch.manual_seed(123)
    q = torch.randn(1, 4, 24, 32)
    k = torch.randn(1, 4, 60, 32)
    v = torch.randn(1, 4, 60, 32)
    a_idx = torch.arange(40, 50)
    scale = 1.0 / math.sqrt(32.0)
    o_base = F.scaled_dot_product_attention(q, k, v, scale=scale)

    for alpha in (0.0, 0.25, 0.6):
        d, p_a = compute_v2a_attenuation_delta(q, k, v, a_idx, alpha=alpha, scale=scale)
        o_lse = o_base + d
        o_ref = _naive_biased_sdpa(q, k, v, a_idx, alpha=alpha)
        max_err = float((o_lse - o_ref).abs().max().item())
        assert max_err < 1e-5, f"alpha={alpha} max_err={max_err}"
        assert 0.0 < p_a < 1.0


def test_wrapper_gates_on_sigma_and_leaves_audio_and_prefix_exact():
    class _MP:
        def __init__(self):
            self.model_options = {"transformer_options": {}}
            self.wrappers = {}

        def clone(self):
            c = _MP()
            c.model_options = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.model_options.items()}
            c.wrappers = {k: {kk: list(vv) for kk, vv in v.items()} for k, v in self.wrappers.items()}
            return c

        def add_wrapper_with_key(self, wk, key, fn):
            self.wrappers.setdefault(wk, {}).setdefault(key, []).append(fn)

        def remove_wrappers_with_key(self, wk, key):
            if wk in self.wrappers:
                self.wrappers[wk].pop(key, None)

    torch.manual_seed(7)
    # 10 video steps * 2 tokens = 20 video tokens [0:20]; 10 audio tokens [20:30]
    layout = SimpleNamespace(
        signature=(1, 10, 1, 2),
        segments=[(0, 20, "video"), (20, 30, "audio")],
    )
    q = torch.randn(1, 4, 30, 16)
    k = torch.randn(1, 4, 30, 16)
    v = torch.randn(1, 4, 30, 16)
    scale = 1.0 / math.sqrt(16.0)

    def _base_attn(q_, k_, v_, heads, **kw):
        return F.scaled_dot_product_attention(q_, k_, v_, scale=scale)

    mp = attach_v2a_decouple_wrapper(_MP(), prefix_steps=3, alpha=0.0, target="tail", min_sigma=0.72, enabled=True)
    diff_fn = mp.wrappers["diffusion_model"][AV_DECOUPLE_WRAPPER_KEY][0]
    ov = mp.model_options["transformer_options"]["optimized_attention_override"]
    t_opts = {"minimax_h3_layout": layout, "minimax_head_chunks": 2}
    ref_base = _base_attn(q, k, v, 4)

    # Low sigma (0.50 <= 0.72) -> exact pass-through
    out_lo = diff_fn(
        lambda *a, **kw: ov(_base_attn, q, k, v, 4, skip_reshape=True, skip_output_reshape=True, transformer_options=t_opts),
        [q], torch.tensor([500.0]),
    )
    assert torch.equal(out_lo, ref_base)

    # High sigma (0.90 > 0.72) -> ONLY video_new [6:20] changes; video_prefix [0:6] and audio [20:30] bit-exact!
    out_hi = diff_fn(
        lambda *a, **kw: ov(_base_attn, q, k, v, 4, skip_reshape=True, skip_output_reshape=True, transformer_options=t_opts),
        [q], torch.tensor([900.0]),
    )
    assert torch.equal(out_hi[:, :, :6], ref_base[:, :, :6])
    assert torch.equal(out_hi[:, :, 20:], ref_base[:, :, 20:])
    assert not torch.equal(out_hi[:, :, 6:20], ref_base[:, :, 6:20])

    # q_scope="v_all" changes video prefix [0:6] + body [6:20], still leaves audio [20:30] bit-exact!
    mp_all = attach_v2a_decouple_wrapper(_MP(), prefix_steps=3, alpha=0.0, target="tail", q_scope="v_all", min_sigma=0.72, enabled=True)
    diff_all = mp_all.wrappers["diffusion_model"][AV_DECOUPLE_WRAPPER_KEY][0]
    ov_all = mp_all.model_options["transformer_options"]["optimized_attention_override"]
    out_va = diff_all(
        lambda *a, **kw: ov_all(_base_attn, q, k, v, 4, skip_reshape=True, skip_output_reshape=True, transformer_options=t_opts),
        [q], torch.tensor([900.0]),
    )
    assert not torch.equal(out_va[:, :, :6], ref_base[:, :, :6])
    assert not torch.equal(out_va[:, :, 6:20], ref_base[:, :, 6:20])
    assert torch.equal(out_va[:, :, 20:], ref_base[:, :, 20:])

    # q_scope="non_audio" changes ref/text + video, still leaves audio [20:30] bit-exact!
    layout_r = SimpleNamespace(signature=(1, 10, 1, 2), segments=[(0, 4, "image"), (4, 24, "video"), (24, 30, "audio")])
    mp_na = attach_v2a_decouple_wrapper(_MP(), prefix_steps=3, alpha=0.0, target="all", q_scope="non_audio", min_sigma=0.72, enabled=True)
    diff_na = mp_na.wrappers["diffusion_model"][AV_DECOUPLE_WRAPPER_KEY][0]
    ov_na = mp_na.model_options["transformer_options"]["optimized_attention_override"]
    out_na = diff_na(
        lambda *a, **kw: ov_na(_base_attn, q, k, v, 4, skip_reshape=True, skip_output_reshape=True, transformer_options={"minimax_h3_layout": layout_r, "minimax_head_chunks": 2}),
        [q], torch.tensor([900.0]),
    )
    assert not torch.equal(out_na[:, :, :24], ref_base[:, :, :24])
    assert torch.equal(out_na[:, :, 24:], ref_base[:, :, 24:])

    # EXACT ZERO audio-perturbation leak check (even if k/v audio tokens change drastically!)
    k_pert, v_pert = k.clone(), v.clone()
    k_pert[:, :, 24:] += 0.25 * torch.randn_like(k_pert[:, :, 24:])
    v_pert[:, :, 24:] += 0.25 * torch.randn_like(v_pert[:, :, 24:])
    out_na_pert = diff_na(
        lambda *a, **kw: ov_na(_base_attn, q, k_pert, v_pert, 4, skip_reshape=True, skip_output_reshape=True, transformer_options={"minimax_h3_layout": layout_r, "minimax_head_chunks": 2}),
        [q], torch.tensor([900.0]),
    )
    assert torch.equal(out_na[:, :, :24], out_na_pert[:, :, :24])
