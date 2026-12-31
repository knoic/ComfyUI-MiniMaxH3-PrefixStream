"""MiniMax H3 temporal grid alignment utilities and continuation configuration.

The production pipeline runs ComfyUI Native Masked AV (per-stream denoise masks)
with Safe Native keyframe fallback, without DiT KV-cache monkey-patching.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import logging
import torch

logger = logging.getLogger("minimax_prefix_stream")

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
VIDEO_RUN_GRID = (192, 175, 158, 141, 124, 107, 90, 73, 56, 39, 22, 5)
AV_RESONANCE_STEPS = 15
AV_RESONANCE_FRAMES = 51  # exact 85.000 audio ticks at 40 Hz / 24 fps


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


def snap_loop_keep_steps_to_av_grid(
    prior_frames: int,
    keep_steps: int,
    min_keep_steps: int = 10,
    max_keep_steps: Optional[int] = None,
) -> int:
    """Snap a closing shot's `keep_steps` (mod 5 == 0) so total frames hit a 51-frame AV resonance.

    At 24 fps video / 40 Hz audio, 15 latent steps = 51 frames = exact 85.000 audio ticks.
    Returns `keep_steps` unchanged if no phase-aligned candidate in range satisfies `% 51 == 0`.
    """
    prior = int(prior_frames)
    target = int(keep_steps)
    lo = max(5, int(min_keep_steps))
    hi = target + AV_RESONANCE_STEPS if max_keep_steps is None else int(max_keep_steps)
    best: Optional[Tuple[int, int]] = None
    first_k = ((lo + 4) // 5) * 5
    for k in range(first_k, hi + 1, 5):
        if (prior + latent_steps_to_pixel_frames(k)) % AV_RESONANCE_FRAMES == 0:
            cand = (abs(k - target), k)
            if best is None or cand < best:
                best = cand
    return best[1] if best is not None else target


def list_branch_cut_points(
    total_latent_steps: int,
    prefix_frames: int = 0,
    start_step: int = 0,
) -> List[Tuple[int, int, int]]:
    """Return sorted (body_frames, end_steps, end_frames) phase-aligned cut points."""
    total_t = int(total_latent_steps)
    if total_t <= 2:
        return []
    prefix = max(0, int(prefix_frames))
    start = int(start_step)
    points: List[Tuple[int, int, int]] = []
    covered = 0
    for step_idx in range(total_t):
        covered += FRAME_PER_TOKEN[(start + step_idx) % 5]
        end_steps = step_idx + 1
        is_end = end_steps == total_t
        if (start + end_steps) % 5 == 2 or is_end:
            body_frames = covered - prefix
            if body_frames > 0:
                points.append((body_frames, end_steps, covered))
    return points


def snap_branch_cut(
    total_latent_steps: int,
    requested_body_frames: int,
    prefix_frames: int = 0,
    start_step: int = 0,
) -> Optional[Tuple[int, int, int]]:
    """Snap a requested body frame count to an intermediate phase-aligned cut point.

    Returns (body_frames, end_steps, end_frames) or None when full clip should be used.
    """
    req = int(requested_body_frames or 0)
    if req <= 0:
        return None
    points = list_branch_cut_points(total_latent_steps, prefix_frames=prefix_frames, start_step=start_step)
    if len(points) < 2 or req >= points[-1][0]:
        return None
    candidates = points[:-1]
    return min(candidates, key=lambda item: (abs(item[0] - req), item[0]))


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
    anchor_sink_mode: str = "Off (Default)"
    tail_noise_aug: float = 0.0
    spectral_clamp_strength: float = 0.0
    dit_feature_guard: float = 0.55
    ref_lighting_balance: float = 1.6
    mask_crop: str = "Auto"
    mask_margin: float = 1.5
    mask_expand: int = 10
    mask_temporal_expand: int = 4
    mask_feather: int = 8
    mask_invert: bool = False
    loop_mode: str = "Seamless Loop"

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
