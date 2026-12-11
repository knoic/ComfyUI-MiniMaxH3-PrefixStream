"""Pipeline package for MiniMax H3 Long Video Streaming."""

from .long_video_director import LongVideoSession
from .seam_protector import audio_equal_power_crossfade, latent_soft_blend, trim_prefix_frames
from .native_masked_av import apply_native_masked_av, is_exact_masked_av_context
from .latent_stitcher import (
    stitch_latent_chain,
    load_clip_bin_lineage_latents,
    decode_clip_bin_lineage_range,
    decode_single_clip_with_context,
    decode_video_continuous,
    decode_audio_chunked,
)

__all__ = [
    "LongVideoSession",
    "audio_equal_power_crossfade",
    "latent_soft_blend",
    "trim_prefix_frames",
    "apply_native_masked_av",
    "is_exact_masked_av_context",
    "stitch_latent_chain",
    "load_clip_bin_lineage_latents",
    "decode_clip_bin_lineage_range",
    "decode_single_clip_with_context",
    "decode_video_continuous",
    "decode_audio_chunked",
]
