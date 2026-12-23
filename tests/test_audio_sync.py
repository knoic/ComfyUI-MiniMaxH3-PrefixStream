import math
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from engine.clip_bin_manager import load_clip_asset, save_clip_asset
from engine.continuation_state import decode_state, encode_state
from engine.h3_grid import latent_steps_to_pixel_frames, pixel_frames_to_latent_steps
from pipeline.anchor_sink import build_shifted_layout, make_anchor_sink_diffusion_wrapper
from pipeline.audio_sync import (
    AUDIO_HZ,
    AUDIO_ROPE_PHASE_WRAPPER_KEY,
    _build_audio_rope_phase_wrapper,
    FPS,
    align_audio_waveform_to_windows,
    attach_audio_rope_phase_wrapper,
    build_audio_phase_shifted_layout,
)
from pipeline.latent_stitcher import _load_lineage_entry, decode_clip_bin_lineage_range, stitch_latent_chain
from pipeline.native_masked_av import apply_native_masked_av


class _FakeLayout:
    def __init__(self, segments):
        self.segments = list(segments)
        total = max(b for _, b, _ in self.segments)
        pos = torch.zeros(total, 3, dtype=torch.float64)
        pos[:, 0] = torch.arange(total, dtype=torch.float64)
        self.position_ids = pos


class _FakeModelPatcher:
    def __init__(self, wrappers=None):
        self.wrappers = dict(wrappers or {})

    def clone(self):
        return _FakeModelPatcher({k: dict(v) for k, v in self.wrappers.items()})

    def remove_wrappers_with_key(self, kind, key):
        if kind in self.wrappers:
            self.wrappers[kind].pop(key, None)

    def add_wrapper_with_key(self, kind, key, fn):
        self.wrappers.setdefault(kind, {})[key] = fn


def _run_chain(specs):
    """Simulate a multi-shot chain with Scheme C apply_native_masked_av.

    specs: list of (window_frames, overlap_frames_from_prev).
    Returns (windows, summary, per_shot_plans).
    """
    windows = []
    plans = []
    prev_v = None
    prev_a = None
    prev_origin_frame = 0
    prev_global_audio_start = 0

    for idx, (win_f, ov_f) in enumerate(specs):
        vt = pixel_frames_to_latent_steps(win_f)
        default_at = round(win_f * AUDIO_HZ / FPS)
        raw_v = torch.randn(1, 24, vt, 4, 4, dtype=torch.float32) * 0.1 + float(idx + 1)
        raw_a = torch.randn(1, 32, 2, default_at, dtype=torch.float32) * 0.1 + float(idx + 1)

        if idx == 0:
            entry = {
                "samples": (raw_v, raw_a),
                "minimax_video_start_step": 0,
                "minimax_audio_start_tick": 0,
                "minimax_global_origin_frame": 0,
                "minimax_global_audio_start_tick": 0,
                "minimax_prefix_frames": 0,
            }
            windows.append(entry)
            prev_v, prev_a = raw_v, raw_a
            prev_origin_frame = 0
            prev_global_audio_start = 0
            plans.append(None)
        else:
            out_v, out_a, _, _, plan = apply_native_masked_av(
                target_video=raw_v,
                target_audio=raw_a,
                source_video=prev_v,
                source_audio=prev_a,
                context_frames=ov_f,
                audio_tail_carryover="Match Video Handover",
                audio_feather_ticks=0,
                source_start_step=0,
                source_audio_start_tick=0,
                source_global_origin_frame=prev_origin_frame,
                source_global_audio_start_tick=prev_global_audio_start,
                align_global_audio_grid=True,
            )
            # Fill new body deterministically so seams stay bit-exact
            entry = {
                "samples": (out_v, out_a),
                "minimax_video_start_step": 0,
                "minimax_audio_start_tick": 0,
                "minimax_global_origin_frame": plan["global_origin_frame"],
                "minimax_global_audio_start_tick": plan["global_audio_start_tick"],
                "minimax_prefix_frames": plan["actual_context_frames"],
                "minimax_prefix_audio_ticks": plan["audio_steps"],
            }
            windows.append(entry)
            plans.append(plan)
            prev_v, prev_a = out_v, out_a
            prev_origin_frame = plan["global_origin_frame"]
            prev_global_audio_start = plan["global_audio_start_tick"]

    cv, ca, summary = stitch_latent_chain(windows, audio_latent_crossfade_ticks=0)
    return windows, cv, ca, summary, plans


class TestAudioSync(unittest.TestCase):
    def test_rope_cache_does_not_reuse_another_windows_positions(self):
        def capture(*args, **kwargs):
            return kwargs["minimax_payload"]["layout"]

        wrappers = [
            ("pipeline.audio_sync", _build_audio_rope_phase_wrapper(-1 / 3)),
            ("pipeline.anchor_sink", make_anchor_sink_diffusion_wrapper(None, 12, effective_origin_frame=119)),
        ]
        for module, wrapper in wrappers:
            # Simulate address reuse deterministically, including equal-size windows
            # with different keyframe positions that pass H3's shape check.
            with self.subTest(module=module), patch(module + ".id", return_value=7, create=True):
                for index, steps in enumerate((47, 52, 52, 107)):
                    layout = _FakeLayout([(0, 2, "text"), (2, 4, "audio"), (4, 4 + steps, "video")])
                    layout.position_ids[:, 1] = index
                    payload = {"layout": layout}
                    result = wrapper(capture, None, None, None, minimax_payload=payload)
                    self.assertEqual(result.segments, layout.segments)
                    self.assertTrue(torch.equal(result.position_ids[:, 1], layout.position_ids[:, 1]))
                    self.assertIs(result, wrapper(capture, None, None, None, minimax_payload=payload))

    def test_wangp_2801_five_takes_56f_overlap(self):
        # 5 takes (4 joins) of 141f window with 56f overlap
        specs = [(141, 0)] + [(141, 56)] * 4
        windows, cv, ca, summary, plans = _run_chain(specs)

        overlaps = [p["audio_steps"] for p in plans[1:]]
        self.assertEqual(overlaps, [93, 94, 93, 93])

        for p in plans[1:]:
            self.assertIn(round(p["audio_rope_shift"], 6), (-0.333333, 0.0, 0.333333))

        # Check bit-exact audio seam against each predecessor
        for i in range(1, len(windows)):
            prev_a = windows[i - 1]["samples"][1]
            curr_a = windows[i]["samples"][1]
            ov_a = plans[i]["audio_steps"]
            self.assertTrue(torch.equal(prev_a[..., -ov_a:], curr_a[..., :ov_a]))

        # Cumulative drift checks
        cum_f = 0
        cum_a = 0
        for i, w in enumerate(summary["windows"]):
            cum_f += w["kept_video_frames"]
            cum_a += w["kept_audio_ticks"]
            drift_ticks = abs(cum_a - cum_f * AUDIO_HZ / FPS)
            self.assertLessEqual(drift_ticks, 0.5 + 1e-9, f"take {i + 1} drifted {drift_ticks} ticks")
            if i == 3:
                # 141 + 3*85 = 396 frames == 660.0 exact ticks
                self.assertEqual(cum_f, 396)
                self.assertEqual(cum_a, 660)
                self.assertEqual(drift_ticks, 0.0)

        self.assertEqual(int(cv.shape[2]), summary["total_video_steps"])
        self.assertEqual(int(ca.shape[-1]), summary["total_audio_ticks"])

    def test_ten_shot_158f_39f_chain(self):
        specs = [(158, 0)] + [(158, 39)] * 9
        windows, _, ca, summary, plans = _run_chain(specs)

        audio_lengths = [int(w["samples"][1].shape[-1]) for w in windows]
        self.assertEqual(audio_lengths, [263, 264, 263, 263, 264, 263, 263, 264, 263, 263])

        cum_f = 0
        cum_a = 0
        for i, w in enumerate(summary["windows"]):
            cum_f += w["kept_video_frames"]
            cum_a += w["kept_audio_ticks"]
            self.assertLessEqual(abs(cum_a - cum_f * AUDIO_HZ / FPS), 0.5 + 1e-9)
            if (i + 1) in (3, 6, 9):
                self.assertAlmostEqual(cum_a, cum_f * AUDIO_HZ / FPS, places=6)

        self.assertEqual(summary["total_video_frames"], 1229)
        self.assertEqual(summary["total_audio_ticks"], 2048)
        self.assertEqual(int(ca.shape[-1]), 2048)

    def test_mixed_window_and_overlap_chain(self):
        specs = [
            (158, 0),
            (141, 39),
            (158, 56),
            (175, 22),
            (124, 56),
            (141, 5),
            (158, 22),
        ]
        windows, _, _, summary, plans = _run_chain(specs)
        for i in range(1, len(windows)):
            prev_a = windows[i - 1]["samples"][1]
            curr_a = windows[i]["samples"][1]
            ov_a = plans[i]["audio_steps"]
            self.assertTrue(torch.equal(prev_a[..., -ov_a:], curr_a[..., :ov_a]))

        cum_f = 0
        cum_a = 0
        for w in summary["windows"]:
            cum_f += w["kept_video_frames"]
            cum_a += w["kept_audio_ticks"]
            self.assertLessEqual(abs(cum_a - cum_f * AUDIO_HZ / FPS), 0.5 + 1e-9)

    def test_audio_rope_phase_shift_and_wrapper_lifecycle(self):
        layout = _FakeLayout([
            (0, 4, "text"),
            (4, 6, "cond"),
            (6, 10, "ref_img"),
            (10, 14, "cond_audio"),
            (14, 22, "audio"),
            (22, 30, "video"),
        ])
        orig_pos = layout.position_ids.clone()
        shift = -1.0 / 3.0
        shifted = build_audio_phase_shifted_layout(layout, shift)

        # Original layout untouched
        self.assertTrue(torch.equal(layout.position_ids, orig_pos))
        # Only audio and cond_audio time coords shift
        for a, b, kind in layout.segments:
            if kind in ("audio", "cond_audio"):
                self.assertTrue(torch.allclose(shifted.position_ids[a:b, 0], orig_pos[a:b, 0] + shift, atol=1e-12))
            else:
                self.assertTrue(torch.equal(shifted.position_ids[a:b, 0], orig_pos[a:b, 0]))

        # Commutes with build_shifted_layout
        s_a_then_g = build_shifted_layout(build_audio_phase_shifted_layout(layout, shift), 12.5, (0,))
        s_g_then_a = build_audio_phase_shifted_layout(build_shifted_layout(layout, 12.5, (0,)), shift)
        self.assertTrue(torch.allclose(s_a_then_g.position_ids, s_g_then_a.position_ids, atol=1e-12))

        # Wrapper attach & clear
        model = _FakeModelPatcher()
        m1 = attach_audio_rope_phase_wrapper(model, shift)
        dm_key = next(iter(m1.wrappers.keys()))
        self.assertIn(AUDIO_ROPE_PHASE_WRAPPER_KEY, m1.wrappers[dm_key])

        captured = {}

        def _exec(x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
            captured["layout"] = minimax_payload["layout"]
            return x

        m1.wrappers[dm_key][AUDIO_ROPE_PHASE_WRAPPER_KEY](
            _exec, None, None, None, {}, minimax_payload={"layout": layout}
        )
        self.assertTrue(torch.allclose(captured["layout"].position_ids[14:22, 0], orig_pos[14:22, 0] + shift, atol=1e-12))

        m2 = attach_audio_rope_phase_wrapper(m1, 0.0)
        self.assertNotIn(AUDIO_ROPE_PHASE_WRAPPER_KEY, m2.wrappers.get(dm_key, {}))
        # Original m1 unaffected by clone
        self.assertIn(AUDIO_ROPE_PHASE_WRAPPER_KEY, m1.wrappers[dm_key])

    def test_legacy_piecewise_waveform_alignment_impulses(self):
        sr = 32000
        win_v_frames = [158] + [119] * 9
        win_a_ticks = [263] + [198] * 9
        total_ticks = sum(win_a_ticks)  # 2045
        samples_per_tick = sr // int(AUDIO_HZ)  # 800
        wav = torch.zeros(1, 2, total_ticks * samples_per_tick, dtype=torch.float32)

        boundary_ticks = []
        cum_t = 0
        for at in win_a_ticks[:-1]:
            cum_t += at
            boundary_ticks.append(cum_t)
            pos = cum_t * samples_per_tick
            wav[:, :, pos] = 1.0

        aligned = align_audio_waveform_to_windows(wav, win_v_frames, win_a_ticks, sample_rate=sr, fps=FPS)
        expected_len = int(round(sum(win_v_frames) / FPS * sr))
        self.assertEqual(int(aligned.shape[-1]), expected_len)

        cum_f = 0
        mono = aligned[0, 0]
        for idx, vf in enumerate(win_v_frames[:-1]):
            cum_f += vf
            expected_sample = int(round(cum_f / FPS * sr))
            lo = max(0, expected_sample - 2000)
            hi = min(expected_len, expected_sample + 2000)
            peak_pos = lo + int(torch.argmax(mono[lo:hi]).item())
            err_ms = abs(peak_pos - expected_sample) * 1000.0 / sr
            self.assertLess(err_ms, 0.5, f"boundary {idx + 1} off by {err_ms:.3f} ms")

    def test_decode_lineage_skips_resampling_for_scheme_c_and_aligns_legacy(self):
        class _FakeVideoVAE:
            def decode(self, lat):
                frames = latent_steps_to_pixel_frames(int(lat.shape[2]))
                return torch.zeros(frames, 16, 16, 3, dtype=torch.float32)

        class _FakeAudioVAE:
            audio_sample_rate = 32000

            def decode(self, lat):
                ticks = int(lat.shape[-1])
                return torch.zeros(1, 2, ticks * 800, dtype=torch.float32)

        with tempfile.TemporaryDirectory() as tmp:
            # Build 4-shot legacy project (max drift > 0.6 ticks)
            def _save_chain(project_name, scheme_c):
                parent_id = ""
                prev_v = None
                prev_a = None
                prev_origin = 0
                prev_g_audio = 0
                for s in range(4):
                    vt = pixel_frames_to_latent_steps(158)
                    raw_v = torch.zeros(1, 24, vt, 4, 4, dtype=torch.float32)
                    raw_a = torch.zeros(1, 32, 2, 263, dtype=torch.float32)
                    state = {
                        "minimax_video_start_step": 0,
                        "minimax_audio_start_tick": 0,
                        "minimax_global_origin_frame": 0,
                    }
                    if s == 0:
                        if scheme_c:
                            state["minimax_global_audio_start_tick"] = 0
                        v_save, a_save = raw_v, raw_a
                    else:
                        v_save, a_save, _, _, plan = apply_native_masked_av(
                            target_video=raw_v,
                            target_audio=raw_a,
                            source_video=prev_v,
                            source_audio=prev_a,
                            context_frames=39,
                            audio_feather_ticks=0,
                            source_global_origin_frame=prev_origin,
                            source_global_audio_start_tick=prev_g_audio if scheme_c else None,
                            align_global_audio_grid=scheme_c,
                        )
                        state["minimax_prefix_frames"] = 39
                        state["minimax_global_origin_frame"] = prev_origin + int(plan["source_start_frame"])
                        if scheme_c:
                            state["minimax_global_audio_start_tick"] = plan["global_audio_start_tick"]
                            state["minimax_prefix_audio_ticks"] = plan["audio_steps"]
                            prev_g_audio = plan["global_audio_start_tick"]
                        prev_origin = state["minimax_global_origin_frame"]
                    meta, _, _ = save_clip_asset(
                        video_tensor=v_save,
                        audio_tensor=a_save,
                        images=None,
                        project_name=project_name,
                        shot_tag=f"Shot{s + 1}",
                        parent_clip_id=parent_id,
                        continuation_state=state,
                    )
                    parent_id = meta.clip_id
                    prev_v, prev_a = v_save, a_save
                return parent_id

            with patch("engine.clip_bin_manager.get_bin_root", return_value=tmp), patch(
                "pipeline.latent_stitcher.load_project_index", side_effect=__import__("engine.clip_bin_manager", fromlist=["load_project_index"]).load_project_index
            ):
                legacy_last = _save_chain("legacy_p", scheme_c=False)
                new_last = _save_chain("schemec_p", scheme_c=True)

                with patch("pipeline.latent_stitcher.align_audio_waveform_to_windows", wraps=align_audio_waveform_to_windows) as spy:
                    decode_clip_bin_lineage_range(
                        video_vae=_FakeVideoVAE(),
                        audio_vae=_FakeAudioVAE(),
                        project_name="schemec_p",
                        end_clip_id=new_last,
                        use_context_halo=False,
                    )
                    self.assertEqual(spy.call_count, 0)

                with patch("pipeline.latent_stitcher.align_audio_waveform_to_windows", wraps=align_audio_waveform_to_windows) as spy:
                    _, aud_leg, _ = decode_clip_bin_lineage_range(
                        video_vae=_FakeVideoVAE(),
                        audio_vae=_FakeAudioVAE(),
                        project_name="legacy_p",
                        end_clip_id=legacy_last,
                        use_context_halo=False,
                    )
                    self.assertEqual(spy.call_count, 1)
                    self.assertEqual(aud_leg["waveform"].shape[-1], int(round((158 + 3 * 119) / FPS * 32000)))

    def test_clip_bin_optional_audio_sync_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("engine.clip_bin_manager.get_bin_root", return_value=tmp):
                vt = pixel_frames_to_latent_steps(158)
                v = torch.zeros(1, 24, vt, 4, 4, dtype=torch.float32)
                a = torch.zeros(1, 32, 2, 264, dtype=torch.float32)

                # Encode/decode optional keys
                _, md = encode_state({
                    "minimax_video_start_step": 0,
                    "minimax_audio_start_tick": 0,
                    "minimax_global_origin_frame": 119,
                    "minimax_global_audio_start_tick": 198,
                    "minimax_prefix_audio_ticks": 65,
                })
                dec = decode_state({}, md)
                self.assertEqual(dec["minimax_global_audio_start_tick"], 198)
                self.assertEqual(dec["minimax_prefix_audio_ticks"], 65)

                # Legacy metadata omits optional keys cleanly
                _, legacy_md = encode_state({"minimax_video_start_step": 0})
                legacy_dec = decode_state({}, legacy_md)
                self.assertNotIn("minimax_global_audio_start_tick", legacy_dec)
                self.assertNotIn("minimax_prefix_audio_ticks", legacy_dec)

                # Save & reload via Clip Bin
                meta_new, _, _ = save_clip_asset(
                    video_tensor=v,
                    audio_tensor=a,
                    images=None,
                    project_name="sync_rt",
                    shot_tag="S2",
                    continuation_state={
                        "minimax_global_origin_frame": 119,
                        "minimax_global_audio_start_tick": 198,
                        "minimax_prefix_frames": 39,
                        "minimax_prefix_audio_ticks": 65,
                    },
                )
                _, _, _, _, loaded_meta = load_clip_asset("sync_rt", meta_new.clip_id)
                self.assertEqual(loaded_meta["minimax_global_audio_start_tick"], 198)
                self.assertEqual(loaded_meta["minimax_prefix_audio_ticks"], 65)
                entry = _load_lineage_entry("sync_rt", meta_new.clip_id, loaded_meta)
                self.assertEqual(entry["minimax_global_audio_start_tick"], 198)
                self.assertEqual(entry["minimax_prefix_audio_ticks"], 65)

                # Legacy clip loads with None / absent
                meta_old, _, _ = save_clip_asset(
                    video_tensor=v,
                    audio_tensor=a,
                    images=None,
                    project_name="sync_rt",
                    shot_tag="S1_legacy",
                    continuation_state={},
                )
                _, _, _, _, loaded_old = load_clip_asset("sync_rt", meta_old.clip_id)
                self.assertIsNone(loaded_old.get("minimax_global_audio_start_tick"))
                self.assertIsNone(loaded_old.get("minimax_prefix_audio_ticks"))
                entry_old = _load_lineage_entry("sync_rt", meta_old.clip_id, loaded_old)
                self.assertNotIn("minimax_global_audio_start_tick", entry_old)
                self.assertNotIn("minimax_prefix_audio_ticks", entry_old)


if __name__ == "__main__":
    unittest.main()
