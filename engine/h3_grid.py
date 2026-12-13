"""MiniMax H3 temporal grid alignment utilities and continuation configuration.

The production pipeline runs ComfyUI Native Masked AV (per-stream denoise masks)
with Safe Native keyframe fallback, without DiT KV-cache monkey-patching.
"""

from dataclasses import dataclass
from typing import Optional
import logging
import torch

logger = logging.getLogger("minimax_prefix_stream")

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
VIDEO_RUN_GRID = (192, 175, 158, 141, 124, 107, 90, 73, 56, 39, 22, 5)


def snap_to_run_grid(frames: int) -> int:
    """Snaps a requested frame count down to the nearest MiniMax H3 VAE grid point."""
    if frames <= 0:
        return 0
    return next((g for g in VIDEO_RUN_GRID if g <= frames), 5)


def steps_for_frames(frames: int) -> Optional[int]:
    """Returns the exact number of latent steps covering frames from cycle position 0, or None if off-grid."""
    k, covered = 0, 0
    while covered < frames:
        covered += FRAME_PER_TOKEN[k % 5]
        k += 1
    return k if covered == frames else None


def pixel_frames_to_latent_steps(pixel_frames: int) -> int:
    """Converts pixel frames to the minimum MiniMax H3 latent steps covering them."""
    if pixel_frames <= 0:
        return 0
    k, covered = 0, 0
    while covered < pixel_frames:
        covered += FRAME_PER_TOKEN[k % 5]
        k += 1
    return max(1, k)


def latent_steps_to_pixel_frames(latent_steps: int) -> int:
    """Calculates exact pixel frames spanned by MiniMax H3 latent steps."""
    if latent_steps <= 0:
        return 0
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(latent_steps))


@dataclass
class KVCacheConfig:
    """Continuation configuration for MiniMax H3 Native Masked AV and Safe Native fallback."""
    cache_mode: str = "Native Masked AV (Recommended)"
    num_layers: int = 50
    num_heads: int = 56
    head_dim: int = 128
    cache_dtype: str = "fp8"
    device_mode: str = "auto"
    use_anchor: bool = False
    rolling_frames: int = 39
    anchor_frames: int = 5
    temporal_stride: int = 1
    audio_tail_carryover: str = "Match Video Handover"
    audio_feather_ticks: int = 0
    video_context_denoise: float = 0.0
    audio_continuation_mode: str = "Auto (Recommended)"

    _rolling_latent_frames: Optional[int] = None
    _anchor_latent_frames: Optional[int] = None

    def is_native_masked_av_mode(self) -> bool:
        """Return True when native per-stream denoise masks are selected."""
        cm = str(self.cache_mode).lower()
        return "native masked" in cm or "masked av" in cm

    def is_cache_enabled(self) -> bool:
        """Always False: DiT KV caching is not used; pipeline runs 100% native ComfyUI attention."""
        return False

    @property
    def rolling_latent_frames(self) -> int:
        if self._rolling_latent_frames is not None:
            return self._rolling_latent_frames
        snapped = snap_to_run_grid(self.rolling_frames)
        return pixel_frames_to_latent_steps(snapped)

    @rolling_latent_frames.setter
    def rolling_latent_frames(self, val: int):
        self._rolling_latent_frames = val

    @property
    def anchor_latent_frames(self) -> int:
        if self._anchor_latent_frames is not None:
            return self._anchor_latent_frames
        return pixel_frames_to_latent_steps(self.anchor_frames)

    @anchor_latent_frames.setter
    def anchor_latent_frames(self, val: int):
        self._anchor_latent_frames = val

    @property
    def torch_dtype(self) -> torch.dtype:
        if self.cache_dtype.lower() == "fp8":
            if hasattr(torch, "float8_e4m3fn"):
                return torch.float8_e4m3fn
            logger.warning("torch.float8_e4m3fn not supported on this PyTorch version; falling back to bfloat16")
            return torch.bfloat16
        if self.cache_dtype.lower() == "bf16":
            return torch.bfloat16
        return torch.float16
