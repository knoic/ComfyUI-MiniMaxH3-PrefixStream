"""Backward-compatible re-exports of MiniMax H3 grid utilities and config.

Unused experimental DiT KV-cache, fused-attention, and RoPE-aligner modules have been
removed; production continuation runs ComfyUI Native Masked AV via pipeline/native_masked_av.py.
"""

from .h3_grid import (
    FRAME_PER_TOKEN,
    VIDEO_RUN_GRID,
    KVCacheConfig,
    snap_to_run_grid,
    steps_for_frames,
    pixel_frames_to_latent_steps,
    latent_steps_to_pixel_frames,
)

__all__ = [
    "FRAME_PER_TOKEN",
    "VIDEO_RUN_GRID",
    "KVCacheConfig",
    "snap_to_run_grid",
    "steps_for_frames",
    "pixel_frames_to_latent_steps",
    "latent_steps_to_pixel_frames",
]
