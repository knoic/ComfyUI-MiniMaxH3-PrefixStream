"""Unit tests for MiniMax H3 temporal grid utilities and continuation config."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.h3_grid import (
    KVCacheConfig,
    VIDEO_RUN_GRID,
    latent_steps_to_pixel_frames,
    list_branch_cut_points,
    pixel_frames_to_latent_steps,
    snap_branch_cut,
    snap_to_run_grid,
    steps_for_frames,
)


class TestH3Grid(unittest.TestCase):
    def test_grid_math_utilities(self):
        self.assertEqual(snap_to_run_grid(0), 0)
        self.assertEqual(snap_to_run_grid(5), 5)
        self.assertEqual(snap_to_run_grid(22), 22)
        self.assertEqual(snap_to_run_grid(40), 39)
        self.assertEqual(snap_to_run_grid(192), 192)
        self.assertEqual(pixel_frames_to_latent_steps(5), 2)
        self.assertEqual(pixel_frames_to_latent_steps(22), 7)
        self.assertEqual(pixel_frames_to_latent_steps(39), 12)
        self.assertEqual(latent_steps_to_pixel_frames(2), 5)
        self.assertEqual(latent_steps_to_pixel_frames(7), 22)
        self.assertEqual(latent_steps_to_pixel_frames(12), 39)
        for g in VIDEO_RUN_GRID:
            steps = steps_for_frames(g)
            self.assertIsNotNone(steps)
            self.assertEqual(latent_steps_to_pixel_frames(steps), g)
        self.assertIsNone(steps_for_frames(10))

    def test_config_defaults(self):
        cfg = KVCacheConfig()
        self.assertTrue(cfg.is_native_masked_av_mode())
        self.assertFalse(cfg.is_cache_enabled())
        self.assertEqual(cfg.rolling_frames, 39)
        self.assertEqual(cfg.rolling_latent_frames, 12)
        self.assertAlmostEqual(cfg.spectral_clamp_strength, 0.55)
        self.assertAlmostEqual(cfg.dit_feature_guard, 0.55)
        self.assertAlmostEqual(cfg.ref_lighting_balance, 1.6)

    def test_branch_cut_grid_and_snapping(self):
        # Root clip: 37 latent steps = 124 frames
        root_pts = list_branch_cut_points(37, prefix_frames=0)
        self.assertEqual([p[0] for p in root_pts], [5, 22, 39, 56, 73, 90, 107, 124])
        self.assertIsNone(snap_branch_cut(37, 0, prefix_frames=0))
        self.assertIsNone(snap_branch_cut(37, 124, prefix_frames=0))
        self.assertEqual(snap_branch_cut(37, 70, prefix_frames=0), (73, 22, 73))

        # Continuation clip: 37 latent steps (124f) with 22f prefix -> 102f body at 17f intervals
        cont_pts = list_branch_cut_points(37, prefix_frames=22)
        self.assertEqual([p[0] for p in cont_pts], [17, 34, 51, 68, 85, 102])
        self.assertEqual(snap_branch_cut(37, 68, prefix_frames=22), (68, 27, 90))
        self.assertIsNone(snap_branch_cut(37, 102, prefix_frames=22))
        self.assertEqual(list_branch_cut_points(2, prefix_frames=0), [])


if __name__ == "__main__":
    unittest.main()
