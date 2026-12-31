"""ComfyUI custom nodes for MiniMax H3 masked AV continuation and chaining.

Exposes:
- MiniMaxPrefixCacheConfig: Select continuation mode and a visible-video context length.
- MiniMaxPrefixCacheApplier: Builds native AV masks or Safe Native fallback conditioning.
- MiniMaxTrimPrefixLatent: Automatically trims leading overlap frames from generated clips (AV unified).
- MiniMaxLongVideoStitcher: Smoothly stitches video and audio latents between clips in unified LATENT space.
- MiniMaxCacheMonitor: Real-time diagnostics for VRAM, memory footprint, and session progress.
"""

import os
import copy
import json
import logging
from typing import Dict, Any, Tuple, Optional, List
import torch

try:
    from safetensors import safe_open
    from safetensors.torch import load_file as st_load, save_file as st_save
except ImportError:
    try:
        import safetensors.torch
        st_load = safetensors.torch.load_file
        st_save = safetensors.torch.save_file
    except ImportError:
        st_load = None
        st_save = None

logger = logging.getLogger("minimax_prefix_stream")

if __package__:
    from .pipeline.region_edit import apply_neighbor_locks, normalize_mask_config, parse_mask_locks, prepare_region
    from .engine.clip_frames import MASK_MODE, clip_video_path, visible_frames
else:
    from pipeline.region_edit import apply_neighbor_locks, normalize_mask_config, parse_mask_locks, prepare_region
    from engine.clip_frames import MASK_MODE, clip_video_path, visible_frames

try:
    from .engine.continuation_state import (
        encode_state,
        decode_state,
        prepare_identity_references,
        ANCHOR_KEY,
        SINK_ANCHORS_KEY,
        ROOT_SPECTRAL_BASELINE_KEY,
        TAIL_OVERSHOOT_KEY,
        PASS1_VIDEO_KEY,
    )
    from .engine.h3_grid import (
        KVCacheConfig,
        pixel_frames_to_latent_steps,
        latent_steps_to_pixel_frames,
        snap_branch_cut,
    )
    from .pipeline.long_video_director import LongVideoSession
    from .pipeline.disk_stream import MiniMaxDiskVideoStreamNode
    from .pipeline.native_masked_av import (
        AUDIO_HZ,
        FPS,
        apply_native_masked_av,
        apply_native_masked_bridge,
        latent_boundaries,
        masked_av_tail_slice,
    )
    from .pipeline.anchor_sink import (
        ANCHOR_SINK_MODES,
        TALKING_HEAD_MODE,
        ONE_TAKE_MODE,
        DEEP_SINK_GAP_FRAMES,
        DEFAULT_KEYSTONE_BALANCE,
        DEFAULT_KEYSTONE_TAIL_AUG,
        DEFAULT_LATE_LOCK_RATIO,
        is_deep_sink_mode,
        is_fixed_shot_keystone_mode,
        parse_anchor_sink_count,
        extract_sink_anchors,
        extract_root_spectral_baseline,
        select_active_sink_anchors,
        inject_sink_anchor_keyframes,
        attach_anchor_sink_wrapper,
        attach_bridge_anchor_wrapper,
        attach_fixed_shot_keystone_wrapper,
        clear_anchor_sink_patches,
        make_bridge_outer_sample_wrapper,
        match_keystone_spatial,
    )
    from .pipeline.loop_guidance import (
        DEFAULT_LOOP_PHOTO_RAMP_STRENGTH,
        DEFAULT_LOOP_STRENGTH,
        attach_loop_convergence_wrapper,
        resolve_seamless_loop_params,
    )
    from .pipeline.two_pass import (
        PASS2_AUDIO_MODES,
        TWO_PASS_CTX_KEY,
        attach_pass_tracker_wrapper,
        get_model_two_pass_ctx,
        resize_video_latent,
        set_model_two_pass_ctx,
    )
    from .pipeline.h3_latent_upscaler import (
        list_latent_upscale_models,
        load_h3_latent_upscaler,
    )
    from .pipeline.continuation_orchestrator import (
        attach_native_av_continuation_wrappers as _orch_attach_native_av_continuation_wrappers,
        clear_all_continuation_wrappers as _clear_all_continuation_wrappers,
        pack_av_latent,
        pack_nested_streams as _pack_nested_streams,
        prepare_second_pass_from_ctx as _orch_prepare_second_pass_from_ctx,
        resize_sink_bank as _resize_sink_bank,
        build_bridge_exposure_ref,
        add_loop_keyframe,
        trim_seamless_bridge_right_tail,
    )
    from .pipeline.ref2v_latent_inject import (
        ROOT_REF2V_TAG,
        append_root_multikey_ref,
        append_root_video_ref,
        has_external_video_reference,
        is_root_ref2v_enabled,
    )
    from .pipeline.root_ref2a import append_root_audio_ref, has_active_speech
    from .pipeline.one_take_guard import (
        attach_onetake_invariant_guard_wrapper,
        attach_onetake_seam_identity_attn_wrapper,
    )
    from .pipeline.audio_sync import attach_audio_rope_phase_wrapper
    from .pipeline.root_photo_anchor import (
        DEFAULT_PASS2_PHOTO_STRENGTH,
        DEFAULT_ROOT_PHOTO_STRENGTH,
        attach_pass2_exposure_preserve_wrapper,
        attach_root_photo_anchor_wrapper,
    )
    from .pipeline.uni21d_spectral_anchor import (
        DEFAULT_UNI21D_GAIN,
        attach_uni21d_spectral_anchor_wrapper,
    )
    from .pipeline.closed_loop_21d_anchor import (
        attach_closed_loop_21d_anchor_wrapper,
        attach_inloop_cl21d_wrapper,
    )
    from .pipeline.audio_latent_anchor import (
        attach_audio_latent_anchor_wrapper,
        attach_inloop_audio_anchor_wrapper,
    )
    from .pipeline.midblock_attn_sink import (
        DEFAULT_MIDBLOCK_AUDIO_TAIL_SCALE,
        attach_midblock_attn_sink_wrapper,
    )
    from .pipeline.refresh_v2 import select_quiet_window
    from .pipeline.latent_stitcher import (
        stitch_latent_chain,
        load_bridge_context,
        load_tail_connect_context,
        load_clip_bin_lineage_latents,
        decode_clip_bin_lineage_range,
        select_loop_take,
        crop_import_window,
        decode_single_clip_with_context,
        decode_video_continuous,
        decode_audio_chunked,
        DEFAULT_AUDIO_CHUNK_CORE_TICKS,
        DEFAULT_AUDIO_CHUNK_HALO_TICKS,
    )
    from .pipeline.seam_protector import (
        audio_equal_power_crossfade,
        latent_soft_blend,
        stitch_video_latents,
        stitch_audio_latents,
        trim_prefix_frames,
        trim_audio_latents,
        trim_audio_waveform,
        stitch_video_images,
        stitch_audio_waveforms,
        trim_images_and_audio,
        estimate_luminance_gain,
        apply_luminance_gain_fade,
        _standardize_image_tensor,
        _standardize_audio_dict,
    )
    from .engine.clip_bin_manager import (
        save_clip_asset,
        load_clip_asset,
        load_clip_pass_pair,
        save_pass2_for_existing_clip,
        register_last_h3_vaes,
        get_clip_dir,
        get_project_dir,
        list_projects,
        load_project_index,
        get_clips_for_selection,
        format_clip_label,
        pil_to_tensor,
        create_placeholder_card,
    )
    from .engine.timeline_session_manager import (
        get_or_create_timeline_session,
        slice_video_and_audio,
        render_timeline_indicator_image,
        get_input_video_files,
        resolve_video_path,
        standardize_audio_dict,
    )
except (ImportError, ValueError):
    from engine.continuation_state import (
        encode_state,
        decode_state,
        prepare_identity_references,
        ANCHOR_KEY,
        SINK_ANCHORS_KEY,
        ROOT_SPECTRAL_BASELINE_KEY,
        TAIL_OVERSHOOT_KEY,
        PASS1_VIDEO_KEY,
    )
    from engine.h3_grid import (
        KVCacheConfig,
        pixel_frames_to_latent_steps,
        latent_steps_to_pixel_frames,
        snap_branch_cut,
    )
    from pipeline.long_video_director import LongVideoSession
    from pipeline.disk_stream import MiniMaxDiskVideoStreamNode
    from pipeline.native_masked_av import (
        AUDIO_HZ,
        FPS,
        apply_native_masked_av,
        apply_native_masked_bridge,
        latent_boundaries,
        masked_av_tail_slice,
    )
    from pipeline.anchor_sink import (
        ANCHOR_SINK_MODES,
        TALKING_HEAD_MODE,
        ONE_TAKE_MODE,
        DEEP_SINK_GAP_FRAMES,
        DEFAULT_KEYSTONE_BALANCE,
        DEFAULT_KEYSTONE_TAIL_AUG,
        DEFAULT_LATE_LOCK_RATIO,
        is_deep_sink_mode,
        is_fixed_shot_keystone_mode,
        parse_anchor_sink_count,
        extract_sink_anchors,
        extract_root_spectral_baseline,
        select_active_sink_anchors,
        inject_sink_anchor_keyframes,
        attach_anchor_sink_wrapper,
        attach_bridge_anchor_wrapper,
        attach_fixed_shot_keystone_wrapper,
        clear_anchor_sink_patches,
        make_bridge_outer_sample_wrapper,
        match_keystone_spatial,
    )
    from pipeline.loop_guidance import (
        DEFAULT_LOOP_PHOTO_RAMP_STRENGTH,
        DEFAULT_LOOP_STRENGTH,
        attach_loop_convergence_wrapper,
        resolve_seamless_loop_params,
    )
    from pipeline.two_pass import (
        PASS2_AUDIO_MODES,
        TWO_PASS_CTX_KEY,
        attach_pass_tracker_wrapper,
        get_model_two_pass_ctx,
        resize_video_latent,
        set_model_two_pass_ctx,
    )
    from pipeline.h3_latent_upscaler import (
        list_latent_upscale_models,
        load_h3_latent_upscaler,
    )
    from pipeline.continuation_orchestrator import (
        attach_native_av_continuation_wrappers as _orch_attach_native_av_continuation_wrappers,
        clear_all_continuation_wrappers as _clear_all_continuation_wrappers,
        pack_av_latent,
        pack_nested_streams as _pack_nested_streams,
        prepare_second_pass_from_ctx as _orch_prepare_second_pass_from_ctx,
        resize_sink_bank as _resize_sink_bank,
        build_bridge_exposure_ref,
        add_loop_keyframe,
        trim_seamless_bridge_right_tail,
    )
    from pipeline.ref2v_latent_inject import (
        ROOT_REF2V_TAG,
        append_root_multikey_ref,
        append_root_video_ref,
        has_external_video_reference,
        is_root_ref2v_enabled,
    )
    from pipeline.root_ref2a import append_root_audio_ref, has_active_speech
    from pipeline.one_take_guard import (
        attach_onetake_invariant_guard_wrapper,
        attach_onetake_seam_identity_attn_wrapper,
    )
    from pipeline.audio_sync import attach_audio_rope_phase_wrapper
    from pipeline.root_photo_anchor import (
        DEFAULT_PASS2_PHOTO_STRENGTH,
        DEFAULT_ROOT_PHOTO_STRENGTH,
        attach_pass2_exposure_preserve_wrapper,
        attach_root_photo_anchor_wrapper,
    )
    from pipeline.uni21d_spectral_anchor import (
        DEFAULT_UNI21D_GAIN,
        attach_uni21d_spectral_anchor_wrapper,
    )
    from pipeline.closed_loop_21d_anchor import (
        attach_closed_loop_21d_anchor_wrapper,
        attach_inloop_cl21d_wrapper,
    )
    from pipeline.audio_latent_anchor import (
        attach_audio_latent_anchor_wrapper,
        attach_inloop_audio_anchor_wrapper,
    )
    from pipeline.midblock_attn_sink import (
        DEFAULT_MIDBLOCK_AUDIO_TAIL_SCALE,
        attach_midblock_attn_sink_wrapper,
    )
    from pipeline.refresh_v2 import select_quiet_window
    from pipeline.latent_stitcher import (
        stitch_latent_chain,
        load_bridge_context,
        load_tail_connect_context,
        load_clip_bin_lineage_latents,
        decode_clip_bin_lineage_range,
        select_loop_take,
        crop_import_window,
        decode_single_clip_with_context,
        decode_video_continuous,
        decode_audio_chunked,
        DEFAULT_AUDIO_CHUNK_CORE_TICKS,
        DEFAULT_AUDIO_CHUNK_HALO_TICKS,
    )
    from pipeline.seam_protector import (
        audio_equal_power_crossfade,
        latent_soft_blend,
        stitch_video_latents,
        stitch_audio_latents,
        trim_prefix_frames,
        trim_audio_latents,
        trim_audio_waveform,
        stitch_video_images,
        stitch_audio_waveforms,
        trim_images_and_audio,
        estimate_luminance_gain,
        apply_luminance_gain_fade,
        _standardize_image_tensor,
        _standardize_audio_dict,
    )
    from engine.clip_bin_manager import (
        save_clip_asset,
        load_clip_asset,
        load_clip_pass_pair,
        save_pass2_for_existing_clip,
        register_last_h3_vaes,
        get_clip_dir,
        get_project_dir,
        list_projects,
        load_project_index,
        get_clips_for_selection,
        format_clip_label,
        pil_to_tensor,
        create_placeholder_card,
    )
    from engine.timeline_session_manager import (
        get_or_create_timeline_session,
        slice_video_and_audio,
        render_timeline_indicator_image,
        get_input_video_files,
        resolve_video_path,
        standardize_audio_dict,
    )


class AnyType(str):
    """Wildcard type for ComfyUI input slots to accept multiple types (STRING, VHS_FILENAMES, etc.)."""
    def __ne__(self, __value: object) -> bool:
        return False

    def __eq__(self, __value: object) -> bool:
        return True


any_type = AnyType("*")


class MiniMaxPrefixCacheConfigNode:
    """Configures the user-facing continuation mode and video context length."""

    @classmethod
    def INPUT_TYPES(cls):

        return {
            "required": {
                "cache_mode": ([
                    "Native Masked AV (Recommended)",
                    "Safe Native (Fallback)"
                ], {
                    "default": "Native Masked AV (Recommended)",
                    "tooltip": "Native Masked AV 将上一段 AV latent 直接复制到目标开头，并用 ComfyUI 原生 video/audio denoise mask 分别保护；Safe Native 是短片段或旧工作流的兼容备选。"
                }),
                "continuation_frames": (["39", "5", "22", "56", "73", "90", "107", "124", "141", "158", "175", "192"], {
                    "default": "39",
                    "tooltip": "推荐默认 39 帧：1.625 秒 / 65 个音频 tick，音画时长精确对齐。5 帧仅约 0.208 秒 / 8 个 tick，音频上下文很短且需取整，声音接续可能不稳定。按 H3 的 17k+5 帧网格复制前缀。"
                }),
            },
            "optional": {
                "audio_tail_carryover": ([
                    "Match Video Handover",
                    "Full Previous Tail"
                ], {
                    "default": "Match Video Handover",
                    "tooltip": "Match Video Handover 按视频交接位置截取音频；Full Previous Tail 也保留被视频舍弃的尾部声音，可能导致音画交接位置不同。"
                }),
                "audio_feather_ticks": ("INT", {
                    "default": 0, "min": 0, "max": 16, "step": 1,
                    "tooltip": "仅 Masked Prefix 模式生效：音频前缀末尾允许重新生成的 tick 数。0 完全保护；大于 0 会释放部分音频，可能改变交接声音。"
                }),
                "video_context_denoise": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "实验项：0 完全冻结视频前缀；大于 0 使用原生软遮罩允许修正历史上下文。可对比 0/0.03/0.06；可能改善历史斑纹，也可能破坏接缝和运动一致性，尚无 H3 画质验证。"
                }),
                "audio_continuation_mode": (["Auto (Recommended)", "Masked Prefix", "Native Audio Guide"], {
                    "default": "Auto (Recommended)",
                    "tooltip": "Auto（推荐）：检测到外部参考音频(ref_audio)时自动使用 Native Audio Guide，避免冻结前缀与参考音轨冲突；无参考音频时使用 Masked Prefix 并自动施加 4 tick 羽化消除硬接缝。也可手动固定为 Masked Prefix 或 Native Audio Guide。"
                }),
                "anchor_sink_mode": (list(ANCHOR_SINK_MODES), {
                    "default": ONE_TAKE_MODE,
                    "tooltip": "默认启用 One-Take (智能刷新) 全套 v2.8.0 防劣化栈；单人口播可选口播模式；无参考图长接力可用 Deep Sink；Off 不加额外 token/显存，仍启用零成本闭环 21D + 光度锁。建议重叠 39 帧。"
                }),
                "tail_noise_aug": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 0.25, "step": 0.01,
                    "tooltip": "【阶梯递减尾巴条件加噪（每步独立随机噪，默认 0.0 保一镜到底零切镜）】仅在搭配 Deep Sink / Origin 1f / Keystone 时建议设为 0.05~0.08；对 DiT 看到的续写前缀施加前重(1.8x)后轻(0.2x)条件噪，输出接缝原样无损。"
                }),
                "spectral_clamp_strength": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "【环内双尺度频谱限幅 + 3D RGB p95/p15 色彩白点锚定（CFG=1 原生，默认 0.0 关闭）】含 shift_video=12 免疫步进窗、3x3+5x5 双尺度平坦区高频限幅与 3D 线性 RGB 子空间高光(p95)/单向阴影底(y_p15)锚定（自动识别切镜绕行、不动发丝五官）。"
                }),
                "dit_feature_guard": ("FLOAT", {
                    "default": 0.55, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "【DiT 隐层质感护盾（double_block 前缀高频阻尼，默认 0.55，设为 0.0 关闭）】在 DiT 中后层（blocks 26-47）柔化历史前缀的高频微斑，零额外 SDPA 且无跨构图色偏；一镜到底与运镜通用。"
                }),
                "ref_lighting_balance": ("FLOAT", {
                    "default": 1.6, "min": 1.0, "max": 2.5, "step": 0.1,
                    "tooltip": "【接缝护盾光影层注意力倾斜（默认 x1.6，设为 1.0 关闭）】在 H3 光影/肤质层（blocks 31-47）自动保护接缝首步（前 4 帧完全锁定前缀防跳切），其余新生成视频帧 Query 将注意力迁回高清 ref_img（及 Deep Sink 锚点），守恒不稀释文本与音频。"
                }),
                "mask_crop": (["Auto", "Full", "Fixed"],),
                "mask_margin": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 4.0, "step": 0.05}),
                "mask_expand": ("INT", {"default": 10, "min": 0, "max": 64}),
                "mask_temporal_expand": ("INT", {"default": 4, "min": 0, "max": 24}),
                "mask_feather": ("INT", {"default": 8, "min": 0, "max": 48}),
                "mask_invert": ("BOOLEAN", {"default": False}),
                "loop_mode": (["Seamless Loop", "Original", "Mask", "Mask + Keyframe"], {
                    "default": "Seamless Loop",
                    "tooltip": "同场景回环专用。Seamless Loop（推荐）：结构层双向收敛引导 + 左→右相位光色渐变校准 + 跳过平铺曝光锁；Original 保留旧版防劣化；Mask 冻结片头；Mask + Keyframe 额外在精确回环帧锚定片头首帧。",
                }),
            }
        }

    RETURN_TYPES = ("MINIMAX_CACHE_CONFIG",)
    RETURN_NAMES = ("cache_config",)
    FUNCTION = "create_config"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def create_config(
        self,
        cache_mode: str = "Native Masked AV (Recommended)",
        continuation_frames: Any = "39",
        audio_tail_carryover: str = "Match Video Handover",
        audio_feather_ticks: int = 0,
        video_context_denoise: float = 0.0,
        audio_continuation_mode: str = "Auto (Recommended)",
        anchor_sink_mode: str = ONE_TAKE_MODE,
        tail_noise_aug: float = 0.0,
        spectral_clamp_strength: float = 0.0,
        dit_feature_guard: float = 0.55,
        ref_lighting_balance: float = 1.6,
        mask_crop: str = "Auto",
        mask_margin: float = 1.5,
        mask_expand: int = 10,
        mask_temporal_expand: int = 4,
        mask_feather: int = 8,
        mask_invert: bool = False,
        loop_mode: str = "Seamless Loop",
        **kwargs
    ) -> Tuple[KVCacheConfig]:
        # Accept a saved legacy rolling_frames value if an old workflow sends it.
        actual_rolling = kwargs.get("rolling_frames", continuation_frames)
        try:
            r_frames = int(actual_rolling)
        except (ValueError, TypeError):
            r_frames = 39

        config = KVCacheConfig(
            cache_mode=cache_mode,
            rolling_frames=r_frames,
            audio_tail_carryover=audio_tail_carryover,
            audio_feather_ticks=int(audio_feather_ticks),
            video_context_denoise=float(video_context_denoise),
            audio_continuation_mode=audio_continuation_mode,
            anchor_sink_mode=str(anchor_sink_mode or ANCHOR_SINK_MODES[0]),
            tail_noise_aug=max(0.0, min(0.25, float(tail_noise_aug or 0.0))),
            spectral_clamp_strength=max(0.0, min(1.0, float(spectral_clamp_strength or 0.0))),
            dit_feature_guard=max(0.0, min(1.0, float(dit_feature_guard or 0.0))),
            ref_lighting_balance=max(1.0, min(2.5, float(ref_lighting_balance or 1.0))),
            mask_crop=mask_crop, mask_margin=mask_margin, mask_expand=mask_expand,
            mask_temporal_expand=mask_temporal_expand, mask_feather=mask_feather,
            mask_invert=mask_invert,
            loop_mode=loop_mode if loop_mode in ("Seamless Loop", "Original", "Mask", "Mask + Keyframe") else "Seamless Loop",
        )
        return (normalize_mask_config(config),)



def _unpack_latent(latent_dict: Optional[Dict[str, Any]]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Unpacks video and audio tensors from an H3 latent dict, handling NestedTensor."""
    if latent_dict is None:
        return None, None
    samples = latent_dict.get("samples")
    if samples is None:
        return None, None
    if isinstance(samples, torch.Tensor) and not samples.is_nested:
        return samples, None
    if hasattr(samples, "unbind"):
        parts = list(samples.unbind())
        v = parts[0]
        a = parts[1] if len(parts) > 1 else None
    elif hasattr(samples, "tensors"):
        parts = samples.tensors
        v = parts[0]
        a = parts[1] if len(parts) > 1 else None
    elif isinstance(samples, (tuple, list)):
        v = samples[0]
        a = samples[1] if len(samples) > 1 else None
    elif isinstance(samples, torch.Tensor):
        v = samples
        a = None
    else:
        return None, None
    if v is not None and v.ndim == 4:
        v = v.unsqueeze(0)
    if a is not None and a.ndim == 3:
        a = a.unsqueeze(0)
    return v, a


def _talking_head_root(context, video):
    """Follow only the selected branch. Do not read past a root cut."""
    src = context.get("minimax_clip_source") or {}
    project, key = src.get("project"), src.get("clip_id")
    if not project or not key:
        return None
    clips = {item["clip_id"]: item for item in load_project_index(project)["clips"]}
    seen = set()
    limit = None
    while key in clips and key not in seen:
        seen.add(key)
        item = clips[key]
        if not item.get("parent_clip_id") or item.get("link_type") == "scene_cut":
            if item.get("minimax_video_start_step") or item.get("minimax_prefix_frames"):
                return None
            root = video if key == src["clip_id"] else load_clip_asset(project,key)[0]
            length = min(int(limit),root.shape[2]) if limit is not None else root.shape[2]
            length -= (length-2)%5
            return root[:,:,:length] if length>=7 else None
        if item.get("link_type") not in (None,"","continue"):
            return None
        key = item["parent_clip_id"]
        limit = item.get("parent_end_steps")
        if not limit and item.get("parent_end_frames"):
            frames = int(item["parent_end_frames"])
            limit = pixel_frames_to_latent_steps(frames)
            if latent_steps_to_pixel_frames(limit) > frames:
                limit -= 1
    return None


def _talking_head_root_audio(context, audio):
    """Follow only the selected branch and return the scene root audio latent if available."""
    src = context.get("minimax_clip_source") or {}
    project, key = src.get("project"), src.get("clip_id")
    if not project or not key:
        return None
    clips = {item["clip_id"]: item for item in load_project_index(project)["clips"]}
    seen = set()
    while key in clips and key not in seen:
        seen.add(key)
        item = clips[key]
        if not item.get("parent_clip_id") or item.get("link_type") == "scene_cut":
            if item.get("minimax_video_start_step") or item.get("minimax_prefix_frames"):
                return None
            return audio if key == src["clip_id"] else load_clip_asset(project, key)[1]
        if item.get("link_type") not in (None, "", "continue"):
            return None
        key = item["parent_clip_id"]
    return None


def _talking_head_root_pass1(context, target_hw):
    """Return the scene root's cached native Pass-1 video latent when it matches target_hw."""
    if not isinstance(context, dict):
        return None
    src = context.get("minimax_clip_source") or {}
    project, key = src.get("project"), src.get("clip_id")
    if not project or not key:
        return None
    clips = {item["clip_id"]: item for item in load_project_index(project)["clips"]}
    seen = set()
    limit = None
    while key in clips and key not in seen:
        seen.add(key)
        item = clips[key]
        if not item.get("parent_clip_id") or item.get("link_type") == "scene_cut":
            if item.get("minimax_video_start_step") or item.get("minimax_prefix_frames"):
                return None
            if key == src["clip_id"]:
                p1 = context.get(PASS1_VIDEO_KEY)
                if p1 is None:
                    v_cand, _ = _unpack_latent(context)
                    if torch.is_tensor(v_cand) and v_cand.ndim == 5 and tuple(v_cand.shape[3:]) == tuple(target_hw):
                        p1 = v_cand
                if p1 is None:
                    p1 = _load_clip_pass1_video(project, key, target_hw=target_hw)
            else:
                p1 = _load_clip_pass1_video(project, key, target_hw=target_hw)
            if not torch.is_tensor(p1) or p1.ndim != 5 or tuple(p1.shape[3:]) != tuple(target_hw):
                return None
            length = min(int(limit), p1.shape[2]) if limit is not None else p1.shape[2]
            length -= (length - 2) % 5
            return p1[:, :, :length] if length >= 7 else None
        if item.get("link_type") not in (None, "", "continue"):
            return None
        key = item["parent_clip_id"]
        limit = item.get("parent_end_steps")
        if not limit and item.get("parent_end_frames"):
            frames = int(item["parent_end_frames"])
            limit = pixel_frames_to_latent_steps(frames)
            if latent_steps_to_pixel_frames(limit) > frames:
                limit -= 1
    return None


def _load_clip_pass1_video(project, clip_id, expected_t=None, target_hw=None):
    """Best-effort loader for a Clip Bin entry's cached native Pass-1 video latent."""
    if not project or not clip_id:
        return None
    p1 = None
    try:
        p1, _, _, _, _, _ = load_clip_pass_pair(project, clip_id)
    except Exception:
        p1 = None
    if not torch.is_tensor(p1) or p1.ndim != 5:
        try:
            _, _, _, _, meta = load_clip_asset(project, clip_id)
            p1 = meta.get(PASS1_VIDEO_KEY)
        except Exception:
            return None
    if not torch.is_tensor(p1) or p1.ndim != 5:
        return None
    if expected_t is not None and int(p1.shape[2]) != int(expected_t):
        return None
    if target_hw is not None and tuple(p1.shape[3:]) != tuple(target_hw):
        return None
    return p1


def _load_clip_pass2_video(project, clip_id, expected_t=None, max_steps=None):
    """Best-effort loader for a Clip Bin entry's optional Pass-2 High-Res video latent."""
    if not project or not clip_id:
        return None
    try:
        _, p2, _, _, _, _ = load_clip_pass_pair(project, clip_id)
        if not torch.is_tensor(p2) or p2.ndim != 5:
            return None
        if max_steps is not None and int(p2.shape[2]) > int(max_steps):
            p2 = p2[:, :, :int(max_steps)].contiguous()
        if expected_t is not None and int(p2.shape[2]) != int(expected_t):
            return None
        return p2
    except Exception:
        return None


def _build_pass2_ctx_from_clip(
    project_name: str,
    clip_id: str,
    p1_video: torch.Tensor,
    meta_dict: Dict[str, Any],
    cfg: Optional[KVCacheConfig] = None,
) -> Dict[str, Any]:
    """Build Two-Pass runtime context from an archived Pass-1 clip and its parent High-Res chain."""
    eff_cfg = cfg if cfg is not None else KVCacheConfig()
    two_pass_ctx: Dict[str, Any] = {
        "is_initial": True,
        "is_bridge": False,
        "project_name": project_name,
        "runtime": {"sigma_start": None, "sigma_end": None, "steps": 0, "ended_clean": True},
        "audio_rope_shift": 0.0,
        "cfg": eff_cfg,
    }
    upg_parent = str(meta_dict.get("parent_clip_id") or "").strip()
    upg_link = str(meta_dict.get("link_type") or "continue").strip()
    upg_pref_f = int(meta_dict.get("minimax_prefix_frames") or 0)
    upg_rejoin = str(meta_dict.get("bridge_rejoin_clip_id") or "").strip()
    if upg_rejoin:
        try:
            r_v_hi, r_a_hi, _, _, r_meta = load_clip_asset(project_name, upg_rejoin, prefer_pass2=True)
            r_skip = pixel_frames_to_latent_steps(int(meta_dict.get("bridge_rejoin_overlap_frames") or 0))
            r_skip = max(0, min(r_skip, max(0, int(r_v_hi.shape[2]) - 1)))
            r_len = min(11, int(r_v_hi.shape[2]) - r_skip)
            rv_tail = r_v_hi[:, :, r_skip:r_skip + r_len].detach().cpu().contiguous().clone()
            r_start_step = int(r_meta.get("minimax_video_start_step", 0))
            r_ov_frames = latent_steps_to_pixel_frames(r_skip) if r_skip > 0 else 0
            ra_tail = None
            if r_a_hi is not None and torch.is_tensor(r_a_hi) and int(r_a_hi.shape[-1]) > 0:
                if r_skip > 0 and r_meta.get("minimax_prefix_audio_ticks"):
                    r_skip_ticks = int(r_meta["minimax_prefix_audio_ticks"])
                else:
                    r_skip_ticks = int(round(r_ov_frames * AUDIO_HZ / FPS)) if r_ov_frames > 0 else 0
                r_skip_ticks = max(0, min(r_skip_ticks, int(r_a_hi.shape[-1])))
                r_aud_len = int(round(latent_steps_to_pixel_frames(r_len) * AUDIO_HZ / FPS))
                ra_slice = r_a_hi[..., r_skip_ticks:min(int(r_a_hi.shape[-1]), r_skip_ticks + max(1, r_aud_len))]
                if int(ra_slice.shape[-1]) > 0:
                    ra_tail = ra_slice.detach().cpu().contiguous().clone()
            tail_hi = None
            left_hi_is_p2 = None
            p_steps = 0
            if upg_parent and upg_link != "scene_cut" and upg_pref_f > 0:
                p_v_hi, _, _, _, p_meta = load_clip_asset(project_name, upg_parent, prefer_pass2=True)
                p_end = meta_dict.get("parent_end_steps")
                if p_end is not None and 0 < int(p_end) <= int(p_v_hi.shape[2]):
                    p_v_hi = p_v_hi[:, :, :int(p_end)].contiguous()
                p_steps = min(int(p1_video.shape[2]) - 1, int(p_v_hi.shape[2]), pixel_frames_to_latent_steps(upg_pref_f))
                if p_steps > 0:
                    tail_hi = p_v_hi[:, :, -p_steps:].detach().cpu().contiguous().clone()
                    left_hi_is_p2 = bool(p_meta.get("has_pass2"))
            is_loop = False
            if upg_parent and upg_rejoin and upg_link != "scene_cut":
                try:
                    try:
                        from .pipeline.latent_stitcher import is_ancestor_clip
                    except (ImportError, ValueError):
                        from pipeline.latent_stitcher import is_ancestor_clip
                    proj_idx = load_project_index(project_name)
                    by_id = {c["clip_id"]: c for c in proj_idx.get("clips", []) if c.get("clip_id")}
                    is_loop = bool(is_ancestor_clip(by_id, upg_parent, upg_rejoin, same_scene=True))
                except Exception:
                    is_loop = False
            right_phase = int((r_start_step + r_skip) % 5)
            right_offset = (5 - right_phase) % 5
            lead_steps_val = max(0, p_steps)
            keep_steps_val = int(p1_video.shape[2])
            loop_mode = getattr(eff_cfg, "loop_mode", "Original") if is_loop else "Original"
            seamless_params = resolve_seamless_loop_params() if loop_mode == "Seamless Loop" else None
            use_loop_keyframe = bool(
                loop_mode in ("Mask + Keyframe", "Seamless Loop")
                and keep_steps_val - lead_steps_val >= 5
                and (keep_steps_val + right_offset) % 5 == 0
                and int(rv_tail.shape[2]) > right_offset
            )
            lead_ticks_val = int(
                meta_dict.get("minimax_prefix_audio_ticks")
                or (round(upg_pref_f * AUDIO_HZ / FPS) if upg_pref_f > 0 else 0)
            )
            spec_hi = extract_root_spectral_baseline(rv_tail, source_start_step=right_phase) if int(rv_tail.shape[2]) >= 2 else None
            two_pass_ctx = {
                "is_initial": False,
                "is_bridge": True,
                "is_loop": is_loop,
                "loop_mode": loop_mode,
                "use_loop_keyframe": use_loop_keyframe,
                "loop_guide_steps": int(seamless_params["guide_steps"]) if seamless_params is not None else 1,
                "loop_audio_guide": bool(seamless_params["audio_guide"]) if seamless_params is not None else False,
                "loop_left_anchor": bool(seamless_params["left_anchor"]) if seamless_params is not None else False,
                "right_phase": right_phase,
                "project_name": project_name,
                "left_clip_id": upg_parent,
                "rejoin_clip_id": upg_rejoin,
                "left_end_steps": meta_dict.get("parent_end_steps"),
                "left_end_frames": meta_dict.get("parent_end_frames"),
                "append_right_for_pass2": bool(is_loop and loop_mode != "Original"),
                "runtime": {"sigma_start": None, "sigma_end": None, "steps": 0, "ended_clean": True},
                "parent_hw": (int(rv_tail.shape[3]), int(rv_tail.shape[4])),
                "left_video_hi": tail_hi,
                "right_video_hi": rv_tail,
                "right_audio_guide": ra_tail,
                "left_hi_is_p2": left_hi_is_p2,
                "right_hi_is_p2": bool(r_meta.get("has_pass2")),
                "right_ref_phase": right_phase,
                "lead_steps": lead_steps_val,
                "keep_steps": keep_steps_val,
                "lead_ticks": lead_ticks_val,
                "keep_ticks": 0,
                "prefix_steps": lead_steps_val,
                "prefix_frames": upg_pref_f,
                "audio_steps": lead_ticks_val,
                "audio_feather_ticks": 0,
                "audio_rope_shift": 0.0,
                "root_spectral_hi": spec_hi,
                "scene_root_hi": None,
                "cfg": eff_cfg,
            }
            return two_pass_ctx
        except Exception as exc:
            logger.warning("[Pass2 Upgrade] Bridge rejoin context unavailable for '%s' (clip='%s'): %s", upg_rejoin, clip_id, exc)
    if upg_parent and upg_link != "scene_cut" and upg_pref_f > 0:
        try:
            p_v_hi, _, _, _, p_meta = load_clip_asset(project_name, upg_parent, prefer_pass2=True)
            p_end = meta_dict.get("parent_end_steps")
            if p_end is not None and 0 < int(p_end) <= int(p_v_hi.shape[2]):
                p_v_hi = p_v_hi[:, :, :int(p_end)].contiguous()
            p_steps = min(int(p1_video.shape[2]), int(p_v_hi.shape[2]), pixel_frames_to_latent_steps(upg_pref_f))
            if p_steps > 0:
                tail_hi = p_v_hi[:, :, -p_steps:].detach().cpu().contiguous().clone()
                pt5_hi = p_v_hi[:, :, -min(5, int(p_v_hi.shape[2])):].detach().cpu().contiguous().clone()
                p_start_step = int(p_meta.get("minimax_video_start_step", 0))
                sink_hi = meta_dict.get(SINK_ANCHORS_KEY) or extract_sink_anchors(p_v_hi, max_anchors=4, source_start_step=p_start_step)
                spec_hi = meta_dict.get(ROOT_SPECTRAL_BASELINE_KEY) or extract_root_spectral_baseline(p_v_hi, source_start_step=p_start_step)
                sr_hi = None
                try:
                    chain = resolve_branch_chain(project_name, upg_parent, load_project_index)
                    if chain:
                        sr_hi, _, _, _, _ = load_clip_asset(project_name, chain[0]["clip_id"], prefer_pass2=True)
                        sr_hi = sr_hi.detach().cpu().contiguous().clone()
                except Exception:
                    sr_hi = None
                two_pass_ctx = {
                    "is_initial": False,
                    "is_bridge": False,
                    "project_name": project_name,
                    "runtime": {"sigma_start": None, "sigma_end": None, "steps": 0, "ended_clean": True},
                    "parent_hw": (int(p_v_hi.shape[3]), int(p_v_hi.shape[4])),
                    "prefix_steps": p_steps,
                    "prefix_frames": upg_pref_f,
                    "audio_steps": int(meta_dict.get("minimax_prefix_audio_ticks") or 0),
                    "audio_feather_ticks": 0,
                    "audio_mode": "Masked Prefix",
                    "audio_rope_shift": 0.0,
                    "curr_global_origin": int(meta_dict.get("minimax_global_origin_frame") or 0),
                    "global_audio_start_tick": int(meta_dict.get("minimax_global_audio_start_tick") or 0),
                    "source_video_tail_hi": tail_hi,
                    "parent_tail5_hi": pt5_hi,
                    "scene_root_hi": sr_hi,
                    "sink_bank_hi": sink_hi,
                    "root_spectral_hi": spec_hi,
                    "cfg": eff_cfg,
                }
        except Exception as exc:
            logger.warning("[Pass2 Upgrade] Parent context unavailable for '%s' (clip='%s'): %s", upg_parent, clip_id, exc)
    return two_pass_ctx


def _wrapper_hooks() -> Dict[str, Any]:
    return {
        "attach_audio_rope_phase_wrapper": attach_audio_rope_phase_wrapper,
        "attach_fixed_shot_keystone_wrapper": attach_fixed_shot_keystone_wrapper,
        "attach_anchor_sink_wrapper": attach_anchor_sink_wrapper,
        "attach_uni21d_spectral_anchor_wrapper": attach_uni21d_spectral_anchor_wrapper,
        "attach_closed_loop_21d_anchor_wrapper": attach_closed_loop_21d_anchor_wrapper,
        "attach_inloop_cl21d_wrapper": attach_inloop_cl21d_wrapper,
        "attach_root_photo_anchor_wrapper": attach_root_photo_anchor_wrapper,
        "attach_audio_latent_anchor_wrapper": attach_audio_latent_anchor_wrapper,
        "attach_inloop_audio_anchor_wrapper": attach_inloop_audio_anchor_wrapper,
        "attach_midblock_attn_sink_wrapper": attach_midblock_attn_sink_wrapper,
        "attach_onetake_invariant_guard_wrapper": attach_onetake_invariant_guard_wrapper,
        "attach_onetake_seam_identity_attn_wrapper": attach_onetake_seam_identity_attn_wrapper,
        "RefreshV2": RefreshV2,
    }


def _attach_native_av_continuation_wrappers(*args, **kwargs):
    kwargs.setdefault("hooks", _wrapper_hooks())
    return _orch_attach_native_av_continuation_wrappers(*args, **kwargs)


def _prepare_second_pass_from_ctx(*args, **kwargs):
    kwargs.setdefault("hooks", _wrapper_hooks())
    return _orch_prepare_second_pass_from_ctx(*args, **kwargs)


def _has_audio_reference(conditioning: Any) -> bool:
    """Return True when conditioning carries an external reference audio track."""
    for item in conditioning or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], dict):
            continue
        for ref in item[1].get("minimax_refs") or []:
            if isinstance(ref, dict) and (
                ref.get("kind") in ("audio", "video_audio")
                or ref.get("audio_latent") is not None
            ):
                return True
    return False


def _has_video_reference(conditioning: Any) -> bool:
    """Return True when conditioning carries an external user reference video track (ignores internal root ref2v)."""
    return has_external_video_reference(conditioning)


def _keep_window_keyframes(conditioning: Any, protected_frames: int, end_frame: Optional[int] = None):
    """Keep native keyframes within the editable frame interval."""
    if not conditioning:
        return conditioning
    out = []
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            out.append(item)
            continue
        embedding, extra = item
        updated = dict(extra)
        prior = updated.get("minimax_keyframes") or []
        updated["minimax_keyframes"] = [
            dict(kf) for kf in prior
            if float(kf.get("resolved_frame_index", 0)) >= protected_frames
            and (end_frame is None or float(kf.get("resolved_frame_index", 0)) < end_frame)
        ]
        out.append([embedding, updated])
    return out


def _require_native_masked_av_support() -> None:
    """Probe for ComfyUI's native MiniMax H3 per-stream mask implementation."""
    import inspect
    try:
        import comfy.model_base as model_base
        import comfy.ldm.minimax.model as h3_model
    except Exception as exc:
        raise RuntimeError(
            "Native Masked AV requires a current ComfyUI build with MiniMax H3 AV-mask support (PR #15375)."
        ) from exc

    base_cls = getattr(model_base, "MiniMaxH3", None)
    model_cls = getattr(h3_model, "MiniMaxH3Model", None)
    forward = getattr(model_cls, "forward", None) if model_cls is not None else None
    inner = getattr(model_cls, "_forward", None) if model_cls is not None else None
    scale = base_cls.__dict__.get("scale_latent_inpaint") if base_cls is not None else None
    extra_conds = getattr(base_cls, "extra_conds", None) if base_cls is not None else None

    def has_params(fn, *names):
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return all(name in params for name in names)

    def code_names(fn):
        import types
        found = set()
        def walk(code):
            if not isinstance(code, types.CodeType):
                return
            found.update(code.co_names)
            found.update(value for value in code.co_consts if isinstance(value, str))
            for value in code.co_consts:
                if isinstance(value, types.CodeType):
                    walk(value)
        walk(getattr(fn, "__code__", None))
        return found

    extra_names = code_names(extra_conds) if callable(extra_conds) else set()
    has_mask_conds_method = (
        callable(base_cls.__dict__.get("denoise_mask_conds"))
        or callable(base_cls.__dict__.get("_denoise_mask_conds"))
    ) if base_cls is not None else False
    extra_uses_mask_conds = (
        "denoise_mask_conds" in extra_names
        or "_denoise_mask_conds" in extra_names
    )

    available = all((
        base_cls is not None,
        callable(getattr(h3_model, "mask_row_values", None)),
        callable(forward) and has_params(forward, "denoise_mask", "audio_denoise_mask"),
        callable(inner) and has_params(inner, "denoise_mask", "audio_denoise_mask"),
        callable(base_cls.__dict__.get("_token_grid_masks")) if base_cls is not None else False,
        has_mask_conds_method,
        callable(scale) and has_params(scale, "x", "denoise_mask"),
        callable(extra_conds) and "denoise_mask" in extra_names and extra_uses_mask_conds,
    ))
    if not available:
        raise RuntimeError(
            "Native Masked AV requires a current ComfyUI build with MiniMax H3 AV-mask support from PR #15375. "
            "Update ComfyUI, restart it completely, and reload the workflow."
        )


def _check_edit_metadata(latent, input_name, graph=None, node_id=None, clip_context=None):
    """Trace latent links only, stopping at the nearest generation boundary."""
    if not isinstance(latent, dict):
        raise ValueError(f"{input_name} requires an H3 LATENT dictionary.")
    if latent.get("minimax_edit") is not None or latent.get("minimax_edit_provenance") is not None:
        return
    import sys
    mapping = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", {})
    graph = graph if isinstance(graph, dict) else {}
    pending = [graph.get(str(node_id), {}).get("inputs", {}).get(input_name)]
    visited = set()
    found_applier = False
    sampled = False
    while pending:
        link = pending.pop()
        if (not isinstance(link, (list, tuple)) or len(link) != 2 or not isinstance(link[1], int)
                or str(link[0]) in visited):
            continue
        key = str(link[0])
        visited.add(key)
        node = graph.get(key, {})
        inputs = node.get("inputs", {})
        sampled |= "latent_image" in inputs or "sampler" in str(node.get("class_type", "")).lower()
        if node.get("class_type") == "MiniMaxPrefixCacheApplier":
            found_applier = True
            if inputs.get("mask") is not None:
                raise ValueError("Mask edit metadata lost. Use SamplerCustomAdvanced directly before decode/save.")
            continue
        for port, edge in inputs.items():
            if not isinstance(edge, (list, tuple)) or len(edge) != 2 or not isinstance(edge[1], int):
                continue
            producer = graph.get(str(edge[0]), {})
            types = getattr(mapping.get(producer.get("class_type")), "RETURN_TYPES", ())
            if isinstance(types, (tuple, list)) and 0 <= edge[1] < len(types):
                if str(types[edge[1]]) in ("LATENT", "*"):
                    pending.append(edge)
            elif port in ("samples", "latent", "latent_image", "video_latent", "curr_latent", "input_latent", "first_pass_latent"):
                pending.append(edge)
    previous = clip_context.get("prev_latent") if isinstance(clip_context, dict) else None
    if (not found_applier and isinstance(previous, dict) and previous.get("minimax_mask_requested")
            and not latent.get("minimax_clip_source") and (sampled or (not graph and input_name == "latent"))):
        raise ValueError("Mask edit metadata lost. 无法确认重绘来源，请直接连接采样器输出。")


def _restore_edit(latent):
    """Materialize full AV without mutating the sampler's cached output."""
    if latent is None or "minimax_edit" not in latent:
        return latent
    state = latent["minimax_edit"]
    video, audio = state.restore(*_unpack_latent(latent))
    result = pack_av_latent(video, audio, latent)
    result.pop("minimax_edit")
    result.pop("minimax_mask_requested", None)
    result["minimax_edit_provenance"] = state.provenance()
    result.pop("noise_mask", None)
    return result


def _has_spatial_control(model):
    opts = getattr(model, "model_options", {}) or {}
    replacements = opts.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    seen = set()
    for patch in replacements.values():
        while patch is not None and id(patch) not in seen:
            seen.add(id(patch))
            if getattr(patch, "control_patch", None) is not None:
                return True
            patch = getattr(patch, "previous", None)
    return False


def _prepare_edit(model, conditioning, sess, cfg, context, target, mask, anchor, continuation_model):
    if not cfg.is_native_masked_av_mode():
        raise ValueError("MASK requires Native Masked AV mode.")
    if any((item or {}).get("minimax_bridge_context") or (item or {}).get("minimax_bridge")
           for item in (target, context)):
        raise ValueError("Mask editing cannot share a two-sided retake or tail-connect window.")
    _require_native_masked_av_support()
    video, audio = _unpack_latent(target)
    if context and context.get("minimax_clip_source") and (
            target is context or target is None or (video is not None and not torch.any(video))):
        target, context = context, None
        video, audio = _unpack_latent(target)
    if (video is None or video.ndim != 5 or video.shape[0] != 1 or audio is None
            or audio.ndim != 4 or audio.shape[0] != 1 or not torch.any(video)):
        raise ValueError("MASK needs an encoded full H3 AV clip in target_latent or a selected Picker clip.")
    if int(target.get("minimax_video_start_step", 0)) % 5:
        raise ValueError("Edit the original phase-aligned H3 clip before trimming.")
    base = dict(target)
    source = base.pop("minimax_clip_source", None)
    base.pop("minimax_mask_requested", None)
    previous_edit = base.pop("minimax_edit_provenance", None)
    if previous_edit and source is None:
        source = previous_edit.source
    conditioning, references = prepare_identity_references(conditioning, context or target, anchor)
    base.update(references)
    prefix = int(base.get("minimax_prefix_frames") or (source or {}).get("prefix") or 0)
    if context is not None:
        if continuation_model is not None:
            model = continuation_model
        prev_v, prev_a = _unpack_latent(context)
        if prev_v is None or prev_a is None:
            raise ValueError("Previous context must include both video and audio.")
        previous = context.get("minimax_clip_source") or {}
        if (source and source.get("clip_id") and source.get("clip_id") == previous.get("clip_id")
                and source.get("project") == previous.get("project")):
            raise ValueError("The same clip cannot be its own previous context.")
        video, audio, _, _, plan = apply_native_masked_av(
            video, audio, prev_v, prev_a, context_frames=cfg.rolling_frames,
            source_start_step=int(context.get("minimax_video_start_step", 0)),
            source_audio_start_tick=int(context.get("minimax_audio_start_tick", 0)))
        if prefix and prefix != plan["actual_context_frames"]:
            raise ValueError("Edit overlap must match the original clip prefix.")
        prefix = plan["actual_context_frames"]
        base["minimax_global_origin_frame"] = int(context.get("minimax_global_origin_frame", 0)) + plan["source_start_frame"]
        start = int(context.get("minimax_video_start_step", 0))
        base[SINK_ANCHORS_KEY] = context.get(SINK_ANCHORS_KEY) or extract_sink_anchors(
            prev_v, max_anchors=4, source_start_step=start)
        base[ROOT_SPECTRAL_BASELINE_KEY] = context.get(ROOT_SPECTRAL_BASELINE_KEY) or extract_root_spectral_baseline(
            prev_v, source_start_step=start)
        source = None
    base["minimax_prefix_frames"] = prefix
    conditioning = _keep_window_keyframes(conditioning, prefix)
    guides = _has_spatial_control(model) or any(
        extra.get("minimax_keyframes") or extra.get("area") or extra.get("mask") is not None
        or extra.get("control") is not None for _, extra in conditioning or [])
    crop, vm, state = prepare_region(video, audio, mask, prefix, cfg, source, force_full=guides)
    crop, sample_audio, vm, am, state = apply_neighbor_locks(state, crop, vm, prefix)
    out = pack_av_latent(crop, sample_audio, base)
    out["minimax_edit"] = state
    out["noise_mask"] = _pack_nested_streams(vm, am)
    sess.last_rolling_frames = prefix
    sess.last_rolling_steps = latent_boundaries(video.shape[2]).index(prefix)
    sess.is_current_clip_trimmed = False
    logger.info("[Mask edit] Full %s, latent window %s, protected prefix %d frames",
                tuple(video.shape), state.box, prefix)
    return model, conditioning, sess, out


class MiniMaxPrefixCacheApplierNode:
    """Builds Native Masked AV sampling input or Safe Native fallback conditioning."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
            },
            "optional": {
                "cache_config": ("MINIMAX_CACHE_CONFIG",),
                "context_latent": ("LATENT", {"tooltip": "上一段完整的 H3 音视频 LATENT。首段生成时留空。"}),
                "target_latent": ("LATENT", {"tooltip": "连接 MiniMaxH3ReferenceToVideo 的目标 LATENT；Native Masked AV 会输出带独立音视频 noise_mask 的采样 latent。"}),
                "identity_latent": ("LATENT", {"tooltip": "可选的固定人物/外观参考：原始参考图经 H3 VAE 编码的 latent，或首段完整 latent（仅取首帧）。续写时作为独立参考，不覆盖运动前缀。"}),
                "continuation_model": ("MODEL", {"tooltip": "可选，仅在有 context_latent 的续写段使用。可连接经原生 LoRA 节点加载纠偏 LoRA 的模型；首段仍使用 model。不会自动下载或加载 LoRA。"}),
                "mask": ("MASK", {"tooltip": "白色重绘，黑色保护。使用树谱时选择遮罩重绘模式。"}),
            }
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "MINIMAX_SESSION", "LATENT")
    RETURN_NAMES = ("model", "conditioning", "session", "masked_latent")
    FUNCTION = "apply_cache"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def apply_cache(
        self,
        model: Any,
        conditioning: Any,
        cache_config: Optional[KVCacheConfig] = None,
        context_latent: Optional[Dict[str, Any]] = None,
        target_latent: Optional[Dict[str, Any]] = None,
        identity_latent: Optional[Dict[str, Any]] = None,
        continuation_model: Optional[Any] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Any, Any, LongVideoSession, Optional[Dict[str, Any]]]:
        cfg = cache_config or KVCacheConfig()
        sess = LongVideoSession(cfg)
        ctx_target = _restore_edit(context_latent)
        target_latent = _restore_edit(target_latent)
        # Unpack video and audio from latents (supports ComfyUI NestedTensor from H3ContinuousLoadLatent)
        v_ctx, a_ctx_from_latent = _unpack_latent(ctx_target)
        a_ctx = a_ctx_from_latent
        anchor = None
        if identity_latent is not None:
            anchor = identity_latent.get(ANCHOR_KEY)
            if anchor is None:
                anchor, _ = _unpack_latent(identity_latent)
            if anchor is None or anchor.ndim != 5:
                raise ValueError("identity_latent requires an H3 video latent [B, C, T, H, W]")
            anchor = anchor[:, :, :1].clone()
        if mask is not None:
            return _prepare_edit(model, conditioning, sess, cfg, ctx_target, target_latent,
                                 mask, anchor, continuation_model)
        if (ctx_target or {}).get("minimax_mask_requested"):
            raise ValueError("已选择遮罩重绘，请连接应用器的重绘遮罩，或切换到自动续写。")
        upg = (ctx_target or {}).get("minimax_pass2_upgrade")
        if isinstance(upg, dict) and upg.get("clip_id"):
            if v_ctx is None:
                raise ValueError("补跑二采需要选中镜头的有效一采 Latent。")
            out_latent = dict(ctx_target)
            out_latent.pop("noise_mask", None)
            out_latent.pop("minimax_pass2_upgrade", None)
            out_latent["minimax_pass2_upgrade_clip_id"] = str(upg["clip_id"])
            out_latent["minimax_pass2_upgrade_project"] = str(upg.get("project") or "")
            upg_meta = dict(out_latent)
            upg_meta["parent_clip_id"] = str(upg.get("parent_clip_id") or "").strip()
            upg_meta["link_type"] = str(upg.get("link_type") or "continue").strip()
            upg_meta["parent_end_steps"] = upg.get("parent_end_steps")
            upg_meta["parent_end_frames"] = upg.get("parent_end_frames")
            upg_meta["minimax_prefix_frames"] = int(upg.get("prefix_frames") or 0)
            upg_meta["minimax_prefix_audio_ticks"] = int(upg.get("prefix_audio_ticks") or 0)
            upg_meta["minimax_global_origin_frame"] = int(upg.get("global_origin_frame") or 0)
            upg_meta["minimax_global_audio_start_tick"] = upg.get("global_audio_start_tick")
            upg_meta["bridge_rejoin_clip_id"] = str(upg.get("bridge_rejoin_clip_id") or "").strip()
            upg_meta["bridge_rejoin_overlap_frames"] = int(upg.get("bridge_rejoin_overlap_frames") or 0)
            two_pass_ctx = _build_pass2_ctx_from_clip(
                str(upg.get("project") or ""),
                str(upg["clip_id"]),
                v_ctx,
                upg_meta,
                cfg=cfg,
            )
            model = set_model_two_pass_ctx(model, two_pass_ctx)
            logger.info("[Pass2 Upgrade] Prepared clip '%s' for in-place Pass-2 HD refinement (is_initial=%s).", upg["clip_id"], two_pass_ctx["is_initial"])
            return (model, conditioning, sess, out_latent)
        if v_ctx is not None and continuation_model is not None:
            model = continuation_model
        conditioning, reference_state = prepare_identity_references(conditioning, ctx_target, anchor)
        if target_latent is not None:
            target_latent = dict(target_latent)
            target_latent.pop("minimax_edit_provenance", None)
            target_latent.pop(ANCHOR_KEY, None)
            target_latent.pop("minimax_prefix_frames", None)
            target_latent.pop("minimax_import_tail_frames", None)
            target_latent.pop("minimax_bridge", None)
            target_latent["minimax_video_start_step"] = 0
            target_latent["minimax_audio_start_tick"] = 0
            target_latent["minimax_global_origin_frame"] = 0
            target_latent["minimax_global_audio_start_tick"] = 0
            target_latent.pop("minimax_prefix_audio_ticks", None)
            target_latent.update(reference_state)

        def safe_native_result(reason: Optional[Exception] = None):
            """Run the compatibility path when a native AV mask cannot be built."""
            if reason is not None:
                logger.warning(
                    "[Native Masked AV] %s Falling back to Safe Native for this clip; "
                    "use at least 5 source frames and a target longer than 5 frames to enable native masks.",
                    reason,
                )
            patched_model, out_cond = sess.prepare_next_clip(
                model_patcher=model,
                conditioning=conditioning,
                previous_video_latent=v_ctx,
                previous_audio_latent=a_ctx,
                anchor_video_latent=None,
                source_start_step=int(ctx_target.get("minimax_video_start_step", 0)) if ctx_target else 0,
            )
            out_latent = target_latent
            if isinstance(out_latent, dict) and ctx_target is not None and sess.last_rolling_frames > 0:
                out_latent = dict(out_latent)
                out_latent["minimax_prefix_frames"] = int(sess.last_rolling_frames)
            return (patched_model, out_cond, sess, out_latent)

        bridge = (ctx_target or {}).get("minimax_bridge_context")
        if bridge:
            if not cfg.is_native_masked_av_mode():
                raise ValueError("Two-sided regeneration requires Native Masked AV mode.")
            _require_native_masked_av_support()
            target_v, target_a = _unpack_latent(target_latent)
            if bridge.get("mode") == "tail_connect":
                if target_v is None or target_a is None:
                    raise ValueError("Tail-context continuation requires a target latent with both video and audio streams.")
                right_phase = int(bridge["right_phase"])
                if not bridge.get("left_clip_id"):
                    left_v, left_a = None, None
                    lead_steps, lead_ticks, prefix_frames = 0, 0, 0
                    desired_keep = int(target_v.shape[2])
                    keep_steps = desired_keep - ((desired_keep - right_phase) % 5)
                    if keep_steps <= 0:
                        keep_steps = right_phase or 5
                    keep_frames = latent_boundaries(keep_steps)[-1]
                    keep_ticks = round(keep_frames * AUDIO_HZ / FPS)
                    body_steps, body_ticks = keep_steps, keep_ticks
                    left_end_steps, left_end_frames = 0, 0
                else:
                    if v_ctx is None or a_ctx_from_latent is None:
                        raise ValueError("Tail-context continuation requires a source latent with both video and audio streams.")
                    lstart = int(ctx_target.get("minimax_video_start_step", 0))
                    l_audio_start = int(ctx_target.get("minimax_audio_start_tick", 0))
                    plan = masked_av_tail_slice(v_ctx.shape[2], cfg.rolling_frames, target_v.shape[2], source_start_step=lstart)
                    left_v = v_ctx[:, :, plan["start_t"]:plan["end_t"]].clone()
                    lead_steps = int(plan["context_steps"])
                    prefix_frames = int(plan["actual_context_frames"])
                    origin_frame = latent_boundaries(lstart)[-1]
                    a1 = min(
                        a_ctx_from_latent.shape[-1],
                        round((origin_frame + plan["source_end_frame"]) * AUDIO_HZ / FPS) - l_audio_start,
                    )
                    req_lead_ticks = round(prefix_frames * AUDIO_HZ / FPS)
                    a0 = max(0, a1 - req_lead_ticks)
                    if a1 <= a0:
                        raise ValueError("Tail-context continuation left audio context is empty.")
                    left_a = a_ctx_from_latent[..., a0:a1].clone()
                    lead_ticks = int(left_a.shape[-1])
                    desired_keep = int(target_v.shape[2])
                    keep_steps = desired_keep - ((desired_keep - right_phase) % 5)
                    if keep_steps <= lead_steps:
                        keep_steps = lead_steps + ((right_phase - lead_steps) % 5 or 5)
                    keep_frames = latent_boundaries(keep_steps)[-1]
                    keep_ticks = round(keep_frames * AUDIO_HZ / FPS)
                    body_steps = keep_steps - lead_steps
                    body_ticks = keep_ticks - lead_ticks
                    if body_steps <= 0 or body_ticks <= 0:
                        raise ValueError("Tail-context continuation requires a target longer than the prefix context.")
                    left_end_steps = int(plan["end_t"])
                    left_end_frames = int(plan["source_end_frame"])
                resolved_bridge = dict(
                    bridge,
                    keep_steps=keep_steps,
                    keep_ticks=keep_ticks,
                    keep_frames=keep_frames,
                    prefix_frames=prefix_frames,
                    left_end_steps=left_end_steps,
                    left_end_frames=left_end_frames,
                )
            else:
                left_v, left_a = bridge["left_video"], bridge["left_audio"]
                lead_steps, lead_ticks = left_v.shape[2], left_a.shape[-1]
                body_steps = bridge["keep_steps"] - lead_steps
                body_ticks = bridge["keep_ticks"] - lead_ticks
                resolved_bridge = bridge
            target_hw = (int(target_v.shape[3]), int(target_v.shape[4]))
            left_hi_is_p2 = bool(resolved_bridge.get("left_has_pass2", False)) if bridge.get("mode") != "tail_connect" else False
            left_v_hi = left_v.detach().cpu().contiguous().clone() if (left_v is not None and torch.is_tensor(left_v)) else None
            if left_v_hi is not None and bridge.get("mode") == "tail_connect" and resolved_bridge.get("left_clip_id"):
                _b_src = (ctx_target or {}).get("minimax_clip_source") or {}
                _b_p2 = _load_clip_pass2_video(_b_src.get("project"), _b_src.get("clip_id"), max_steps=int(v_ctx.shape[2]) if v_ctx is not None else None)
                if _b_p2 is not None and int(_b_p2.shape[2]) >= int(resolved_bridge.get("left_end_steps", 0)) >= lead_steps > 0:
                    _le = int(resolved_bridge.get("left_end_steps"))
                    left_v_hi = _b_p2[:, :, _le - lead_steps:_le].detach().cpu().contiguous().clone()
                    left_hi_is_p2 = True
            right_v_raw = resolved_bridge["right_video"]
            right_hi_is_p2 = bool(resolved_bridge.get("right_has_pass2", False))
            right_v_hi = right_v_raw.detach().cpu().contiguous().clone() if (right_v_raw is not None and torch.is_tensor(right_v_raw)) else None
            left_v_p1 = left_v
            left_p1_is_native = bool(left_v is not None and (bridge.get("mode") == "tail_connect" or not left_hi_is_p2))
            if left_v is not None and tuple(left_v.shape[3:]) != target_hw:
                cached_left_p1 = None
                if bridge.get("mode") == "tail_connect" and v_ctx is not None:
                    p1_ctx = ctx_target.get(PASS1_VIDEO_KEY)
                    if torch.is_tensor(p1_ctx) and p1_ctx.ndim == 5 and int(p1_ctx.shape[2]) == int(v_ctx.shape[2]) and tuple(p1_ctx.shape[3:]) == target_hw:
                        l_end_s = int(resolved_bridge.get("left_end_steps", 0))
                        cached_left_p1 = p1_ctx[:, :, max(0, l_end_s - lead_steps):l_end_s].clone()
                if cached_left_p1 is None and resolved_bridge.get("left_clip_id"):
                    l_full_p1 = _load_clip_pass1_video(resolved_bridge.get("project"), resolved_bridge.get("left_clip_id"), target_hw=target_hw)
                    if l_full_p1 is not None:
                        l_end_s = int(resolved_bridge.get("left_end_steps") or l_full_p1.shape[2])
                        if l_end_s >= lead_steps and l_end_s <= int(l_full_p1.shape[2]):
                            cached_left_p1 = l_full_p1[:, :, l_end_s - lead_steps:l_end_s].clone()
                if cached_left_p1 is not None:
                    left_v_p1 = cached_left_p1
                    left_p1_is_native = True
                else:
                    left_v_p1 = resize_video_latent(left_v, target_hw[0], target_hw[1])
                    left_p1_is_native = not left_hi_is_p2
            right_v_p1 = right_v_raw
            right_p1_is_native = bool(right_v_raw is not None and not right_hi_is_p2)
            if right_v_raw is not None and tuple(right_v_raw.shape[3:]) != target_hw:
                cached_right_p1 = None
                rejoin_cid = resolved_bridge.get("rejoin_clip_id")
                if rejoin_cid:
                    r_full_p1 = _load_clip_pass1_video(resolved_bridge.get("project"), rejoin_cid, target_hw=target_hw)
                    if r_full_p1 is not None:
                        r_skip = int(resolved_bridge.get("right_skip_steps", 0) or 0)
                        r_len = int(right_v_raw.shape[2])
                        if r_skip + r_len <= int(r_full_p1.shape[2]):
                            cached_right_p1 = r_full_p1[:, :, r_skip:r_skip + r_len].clone()
                if cached_right_p1 is not None:
                    right_v_p1 = cached_right_p1
                    right_p1_is_native = True
                else:
                    right_v_p1 = resize_video_latent(right_v_raw, target_hw[0], target_hw[1])
                    right_p1_is_native = not right_hi_is_p2
            keep_steps_val = int(resolved_bridge["keep_steps"])
            loop_mode = getattr(cfg, "loop_mode", "Original") if resolved_bridge.get("is_loop") else "Original"
            right_phase_val = int(resolved_bridge.get("right_phase", 0) or 0) % 5
            right_offset = (5 - right_phase_val) % 5
            seamless_params = resolve_seamless_loop_params() if loop_mode == "Seamless Loop" else None
            loop_guide_steps = int(seamless_params["guide_steps"]) if seamless_params is not None else 1
            loop_audio_guide = bool(seamless_params["audio_guide"]) if seamless_params is not None else False
            loop_left_anchor = bool(seamless_params["left_anchor"]) if seamless_params is not None else False
            use_loop_keyframe = (
                bool(conditioning)
                and loop_mode in ("Mask + Keyframe", "Seamless Loop")
                and keep_steps_val - lead_steps >= 5
                and (keep_steps_val + right_offset) % 5 == 0
                and right_v_p1 is not None
                and int(right_v_p1.shape[2]) > right_offset
            )
            right_v_guide_p1 = right_v_p1
            right_a_guide = resolved_bridge.get("right_audio")
            if loop_mode == "Seamless Loop" and use_loop_keyframe:
                right_v_mask, right_a_mask = trim_seamless_bridge_right_tail(keep_steps_val, right_v_p1, right_a_guide)
            else:
                right_v_mask, right_a_mask = right_v_p1, right_a_guide
            out_v, out_a, vm, am = apply_native_masked_bridge(
                target_v, target_a, left_v_p1, left_a, right_v_mask, right_a_mask,
                body_steps, body_ticks,
            )
            # Guides outside the generated interval would compete with the frozen context.
            out_cond = _keep_window_keyframes(conditioning, resolved_bridge["prefix_frames"], resolved_bridge["keep_frames"])
            masked = pack_av_latent(out_v, out_a, target_latent)
            masked["noise_mask"] = _pack_nested_streams(vm, am)
            masked["minimax_prefix_frames"] = resolved_bridge["prefix_frames"]
            masked["minimax_global_origin_frame"] = (
                int(ctx_target.get("minimax_global_origin_frame", 0))
                + resolved_bridge["left_end_frames"] - resolved_bridge["prefix_frames"]
            )
            for key in (SINK_ANCHORS_KEY, ROOT_SPECTRAL_BASELINE_KEY):
                if key in ctx_target:
                    masked[key] = ctx_target[key]
            masked["minimax_bridge"] = {key: value for key, value in resolved_bridge.items() if not torch.is_tensor(value)}

            # Wire anti-drift, right-target lighting pull, and endpoint RGB ramp calibration for bridge/tail_connect
            if use_loop_keyframe:
                if loop_mode == "Seamless Loop":
                    l_vid = (
                        out_v[:, :, :lead_steps]
                        if (loop_left_anchor and lead_steps >= 2 and keep_steps_val - lead_steps >= 10)
                        else None
                    )
                    l_aud = (
                        out_a
                        if (l_vid is not None and loop_audio_guide and out_a is not None)
                        else None
                    )
                    out_cond = add_loop_keyframe(
                        out_cond,
                        right_v_guide_p1,
                        keep_steps_val,
                        left_video=l_vid,
                        right_audio=(right_a_guide if loop_audio_guide else None),
                        guide_steps=loop_guide_steps,
                        left_audio=l_aud,
                        left_guide_steps=2,
                        right_phase=right_phase_val,
                    )
                else:
                    out_cond = add_loop_keyframe(out_cond, right_v_guide_p1, keep_steps_val, right_phase=right_phase_val)
            tail_aug = max(0.0, min(0.25, float(getattr(cfg, "tail_noise_aug", 0.0) or 0.0)))
            spectral_clamp = max(0.0, min(1.0, float(getattr(cfg, "spectral_clamp_strength", 0.0) or 0.0)))
            feature_guard = max(0.0, min(1.0, float(getattr(cfg, "dit_feature_guard", 0.0) or 0.0)))
            ref_balance = max(1.0, min(2.5, float(getattr(cfg, "ref_lighting_balance", 1.0) or 1.0)))
            root_spectral_hi = None
            if right_v_hi is not None and torch.is_tensor(right_v_hi) and right_v_hi.ndim == 5 and right_v_hi.shape[2] >= 2:
                root_spectral_hi = extract_root_spectral_baseline(
                    right_v_hi,
                    source_start_step=int(resolved_bridge.get("right_phase", 0)),
                )
            if not root_spectral_hi:
                root_spectral_hi = ctx_target.get(ROOT_SPECTRAL_BASELINE_KEY)
            if not root_spectral_hi and v_ctx is not None:
                root_spectral_hi = extract_root_spectral_baseline(
                    v_ctx,
                    source_start_step=int(ctx_target.get("minimax_video_start_step", 0)),
                )
            if root_spectral_hi:
                masked[ROOT_SPECTRAL_BASELINE_KEY] = root_spectral_hi
            bridge_cross_res = (right_v_hi is not None and tuple(right_v_hi.shape[3:]) != target_hw)
            root_spectral_p1 = (
                extract_root_spectral_baseline(right_v_p1, source_start_step=int(resolved_bridge.get("right_phase", 0)))
                if (bridge_cross_res and right_v_p1 is not None and right_v_p1.shape[2] >= 2)
                else root_spectral_hi
            )
            sink_mode_bridge = str(getattr(cfg, "anchor_sink_mode", "Off (Default)") or "Off (Default)")
            scene_root_bridge_hi = _talking_head_root(ctx_target, v_ctx)
            if loop_mode == "Original" and is_root_ref2v_enabled(sink_mode_bridge) and not _has_video_reference(out_cond):
                if scene_root_bridge_hi is not None:
                    scene_root_bridge_p1 = (
                        resize_video_latent(scene_root_bridge_hi, target_hw[0], target_hw[1])
                        if tuple(scene_root_bridge_hi.shape[3:]) != target_hw
                        else scene_root_bridge_hi
                    )
                    out_cond, ref2v_info = append_root_video_ref(out_cond, scene_root_bridge_p1, target_video=out_v)
                    if ref2v_info is not None:
                        logger.info(
                            "[Bridge Ref2V-Latent] Appended tail scene-root video ref [%d:%d] (%d steps) for mode=%s",
                            ref2v_info["start_step"],
                            ref2v_info["end_step"],
                            ref2v_info["ref_steps"],
                            sink_mode_bridge,
                        )
            model = _clear_all_continuation_wrappers(model)
            eff_bridge_ref_bal = 1.0 if loop_mode == "Seamless Loop" else ref_balance
            if tail_aug > 0.0 or spectral_clamp > 0.0 or feature_guard > 0.0 or eff_bridge_ref_bal > 1.0 + 1e-4:
                model = attach_bridge_anchor_wrapper(
                    model,
                    clean_video_prefix=out_v,
                    lead_steps=lead_steps,
                    keep_steps=keep_steps_val,
                    tail_noise_aug=tail_aug,
                    root_spectral_baseline=root_spectral_p1,
                    spectral_clamp_strength=spectral_clamp,
                    dit_feature_guard=feature_guard,
                    ref_lighting_balance=eff_bridge_ref_bal,
                    include_ref_img=False,
                )
                logger.info(
                    "[Bridge Anchor] lead=%d steps | body=%d steps | right=%d steps | tail_noise_aug=%.3f | spectral_clamp=%.2f | dit_guard=%.2f | target_light=x%.1f",
                    lead_steps,
                    keep_steps_val - lead_steps,
                    int(out_v.shape[2]) - keep_steps_val,
                    tail_aug,
                    spectral_clamp,
                    feature_guard,
                    eff_bridge_ref_bal,
                )
            if loop_mode == "Seamless Loop" and lead_steps < keep_steps_val:
                sp_conv = float(seamless_params["convergence_strength"])
                sp_photo = float(seamless_params["photo_strength"])
                if lead_steps > 0 and keep_steps_val < int(out_v.shape[2]) and (sp_conv > 1.0 + 1e-4 or ref_balance > 1.0 + 1e-4):
                    model = attach_loop_convergence_wrapper(
                        model,
                        lead_steps=lead_steps,
                        keep_steps=keep_steps_val,
                        strength=sp_conv,
                        lighting_balance=ref_balance,
                    )
                if spectral_clamp <= 0.0 and keep_steps_val < int(out_v.shape[2]) and sp_photo > 1e-4:
                    try:
                        from comfy.patcher_extension import WrappersMP
                        outer_key = WrappersMP.OUTER_SAMPLE
                    except ImportError:
                        outer_key = "outer_sample"
                    outer_wrapper = make_bridge_outer_sample_wrapper(
                        lead_steps=lead_steps,
                        keep_steps=keep_steps_val,
                        strength=sp_photo,
                    )
                    if hasattr(model, "add_wrapper_with_key"):
                        model.add_wrapper_with_key(outer_key, "minimax_h3_bridge_calib_outer", outer_wrapper)
                    elif hasattr(model, "add_wrapper"):
                        model.add_wrapper(outer_key, outer_wrapper)
                model = attach_pass2_exposure_preserve_wrapper(model, None, 0, strength=0.0)
            elif loop_mode == "Original" and spectral_clamp <= 0.0 and lead_steps < keep_steps_val:
                p1_use_left = True
                p1_use_right = True
                if lead_steps > 0 and keep_steps_val < int(out_v.shape[2]) and left_p1_is_native != right_p1_is_native:
                    p1_use_left = bool(left_p1_is_native)
                    p1_use_right = bool(right_p1_is_native)
                b_ref, b_phases = build_bridge_exposure_ref(
                    out_v, lead_steps, keep_steps_val, use_left=p1_use_left, use_right=p1_use_right
                )
                model = attach_pass2_exposure_preserve_wrapper(
                    model,
                    b_ref,
                    prefix_steps=lead_steps,
                    end_steps=keep_steps_val,
                    strength=DEFAULT_PASS2_PHOTO_STRENGTH,
                    ramp_steps=4,
                    ref_phases=b_phases,
                )
            else:
                model = attach_pass2_exposure_preserve_wrapper(model, None, 0, strength=0.0)

            runtime_state = {"sigma_start": None, "sigma_end": None, "steps": 0, "ended_clean": None}
            model = attach_pass_tracker_wrapper(model, runtime_state)
            parent_hw_bridge = (
                (int(right_v_hi.shape[3]), int(right_v_hi.shape[4]))
                if right_v_hi is not None
                else ((int(left_v_hi.shape[3]), int(left_v_hi.shape[4])) if left_v_hi is not None else target_hw)
            )
            model = set_model_two_pass_ctx(model, {
                "is_initial": False,
                "is_bridge": True,
                "loop_mode": loop_mode,
                "use_loop_keyframe": use_loop_keyframe,
                "loop_guide_steps": loop_guide_steps,
                "loop_audio_guide": loop_audio_guide,
                "loop_left_anchor": loop_left_anchor,
                "right_phase": right_phase_val,
                "runtime": runtime_state,
                "parent_hw": parent_hw_bridge,
                "left_video_hi": left_v_hi,
                "right_video_hi": right_v_hi,
                "right_audio_guide": (
                    right_a_guide.detach().cpu().clone()
                    if (right_a_guide is not None and torch.is_tensor(right_a_guide))
                    else None
                ),
                "left_hi_is_p2": (bool(left_hi_is_p2) if left_v_hi is not None else None),
                "right_hi_is_p2": (bool(right_hi_is_p2) if right_v_hi is not None else None),
                "lead_steps": lead_steps,
                "keep_steps": keep_steps_val,
                "lead_ticks": lead_ticks,
                "keep_ticks": int(resolved_bridge["keep_ticks"]),
                "prefix_steps": lead_steps,
                "prefix_frames": int(resolved_bridge["prefix_frames"]),
                "audio_steps": lead_ticks,
                "audio_feather_ticks": 0,
                "audio_rope_shift": 0.0,
                "root_spectral_hi": root_spectral_hi,
                "scene_root_hi": scene_root_bridge_hi.detach().cpu().contiguous().clone() if scene_root_bridge_hi is not None else None,
                "cfg": cfg,
            })

            sess.last_rolling_steps = lead_steps
            sess.last_rolling_frames = resolved_bridge["prefix_frames"]
            sess.is_current_clip_trimmed = False
            return model, out_cond, sess, masked

        if cfg.is_native_masked_av_mode():
            if ctx_target is None:
                model = attach_audio_rope_phase_wrapper(model, 0.0)
                model = attach_uni21d_spectral_anchor_wrapper(model, None, 0, 0.0)
                model = attach_closed_loop_21d_anchor_wrapper(model, None, 0, enabled=False)
                model = attach_inloop_cl21d_wrapper(model, None, 0, enabled=False)
                model = attach_audio_latent_anchor_wrapper(model, None, 0, enabled=False)
                model = attach_inloop_audio_anchor_wrapper(model, None, 0, enabled=False)
                try:
                    from .pipeline.audio_latent_anchor import attach_speech_safe_audio_wrapper
                except (ImportError, ValueError):
                    from pipeline.audio_latent_anchor import attach_speech_safe_audio_wrapper
                model = attach_speech_safe_audio_wrapper(model, None, 0, enabled=False)
                model = attach_midblock_attn_sink_wrapper(model, 0, enabled=False)
                model = attach_onetake_invariant_guard_wrapper(model, None, 0, enabled=False)
                model = attach_onetake_seam_identity_attn_wrapper(model, 0, enabled=False)
                model = attach_root_photo_anchor_wrapper(model, None, 0, 0.0)
                model = attach_pass2_exposure_preserve_wrapper(model, None, 0, strength=0.0)
                try:
                    try:
                        from .pipeline.tail_overshoot_filter import (
                            DEFAULT_OVERSHOOT_TAIL_STEPS,
                            TailForecastBuffer,
                            attach_tail_forecast_recorder_wrapper,
                        )
                    except (ImportError, ValueError):
                        from pipeline.tail_overshoot_filter import (
                            DEFAULT_OVERSHOOT_TAIL_STEPS,
                            TailForecastBuffer,
                            attach_tail_forecast_recorder_wrapper,
                        )
                    model = attach_tail_forecast_recorder_wrapper(
                        model, TailForecastBuffer(tail_steps=DEFAULT_OVERSHOOT_TAIL_STEPS), enabled=True
                    )
                except Exception as exc:
                    logger.debug("[TailOvershoot] initial recorder skipped: %s", exc)
                runtime_state = {"sigma_start": None, "sigma_end": None, "steps": 0, "ended_clean": None}
                model = attach_pass_tracker_wrapper(model, runtime_state)
                model = set_model_two_pass_ctx(model, {
                    "is_initial": True,
                    "runtime": runtime_state,
                    "audio_rope_shift": 0.0,
                    "cfg": cfg,
                })
                sess.last_rolling_steps = 0
                sess.last_rolling_frames = 0
                sess.is_current_clip_trimmed = False
                logger.info("[Native Masked AV] Initial clip: target latent passes through without a protected prefix.")
                return (model, conditioning, sess, target_latent)
            if target_latent is None:
                raise ValueError(
                    "Native Masked AV mode requires target_latent from MiniMaxH3ReferenceToVideo. "
                    "Connect the applier's masked_latent output to the sampler latent input."
                )
            if v_ctx is None or a_ctx_from_latent is None:
                raise ValueError("Native Masked AV requires a previous latent containing both video and audio streams")
            target_video, target_audio = _unpack_latent(target_latent)
            if target_video is None or target_audio is None:
                raise ValueError("Native Masked AV requires a target latent containing both video and audio streams")
            logger.info(
                "[Native Masked AV] Source %d video steps/%d frames, target %d video steps/%d frames.",
                v_ctx.shape[2], latent_steps_to_pixel_frames(v_ctx.shape[2]),
                target_video.shape[2], latent_steps_to_pixel_frames(target_video.shape[2]),
            )
            _require_native_masked_av_support()
            sess.is_current_clip_trimmed = False
            sink_mode = getattr(cfg, "anchor_sink_mode", "Off")
            raw_audio_mode = str(cfg.audio_continuation_mode or "Auto (Recommended)").strip()
            is_auto_audio = raw_audio_mode.lower().startswith("auto")
            if is_auto_audio:
                if _has_audio_reference(conditioning):
                    effective_audio_mode = "Native Audio Guide"
                    effective_audio_feather = int(cfg.audio_feather_ticks)
                elif sink_mode in (TALKING_HEAD_MODE, ONE_TAKE_MODE):
                    effective_audio_mode = "Masked Prefix"
                    effective_audio_feather = int(cfg.audio_feather_ticks)
                else:
                    effective_audio_mode = "Masked Prefix"
                    effective_audio_feather = int(cfg.audio_feather_ticks) if int(cfg.audio_feather_ticks) > 0 else 4
            else:
                effective_audio_mode = raw_audio_mode
                effective_audio_feather = int(cfg.audio_feather_ticks)

            _src_meta_p1 = ctx_target.get("minimax_clip_source") or {}
            _ctx_p2_hi = _load_clip_pass2_video(
                _src_meta_p1.get("project"),
                _src_meta_p1.get("clip_id"),
                expected_t=int(v_ctx.shape[2]),
            )
            target_hw = (int(target_video.shape[3]), int(target_video.shape[4]))
            if _ctx_p2_hi is not None:
                v_ctx_hi = _ctx_p2_hi
                ctx_hw = (int(v_ctx_hi.shape[3]), int(v_ctx_hi.shape[4]))
                cross_res_p1 = ctx_hw != target_hw
                v_ctx_p1 = (
                    v_ctx
                    if (int(v_ctx.shape[3]), int(v_ctx.shape[4])) == target_hw
                    else resize_video_latent(v_ctx, target_hw[0], target_hw[1])
                )
            else:
                v_ctx_hi = v_ctx
                ctx_hw = (int(v_ctx_hi.shape[3]), int(v_ctx_hi.shape[4]))
                cross_res_p1 = ctx_hw != target_hw
                if cross_res_p1:
                    cached_p1 = ctx_target.get(PASS1_VIDEO_KEY)
                    if (
                        torch.is_tensor(cached_p1)
                        and cached_p1.ndim == 5
                        and int(cached_p1.shape[2]) == int(v_ctx_hi.shape[2])
                        and (int(cached_p1.shape[3]), int(cached_p1.shape[4])) == target_hw
                    ):
                        v_ctx_p1 = cached_p1
                        logger.info(
                            "[Two-Pass] Using cached native Pass-1 context latent %dx%d (parent High-Res %dx%d).",
                            target_hw[1] * 16, target_hw[0] * 16, ctx_hw[1] * 16, ctx_hw[0] * 16,
                        )
                    else:
                        v_ctx_p1 = resize_video_latent(v_ctx_hi, target_hw[0], target_hw[1])
                        logger.info(
                            "[Two-Pass] Resized parent context %dx%d -> %dx%d for Pass-1 sampling (High-Res tail preserved for Pass-2).",
                            ctx_hw[1] * 16, ctx_hw[0] * 16, target_hw[1] * 16, target_hw[0] * 16,
                        )
                else:
                    v_ctx_p1 = v_ctx_hi

            try:
                out_v, out_a, video_mask, audio_mask, plan = apply_native_masked_av(
                    target_video=target_video,
                    target_audio=target_audio,
                    source_video=v_ctx_p1,
                    source_audio=a_ctx_from_latent,
                    context_frames=cfg.rolling_frames,
                    audio_tail_carryover=cfg.audio_tail_carryover,
                    audio_feather_ticks=effective_audio_feather,
                    source_start_step=int(ctx_target.get("minimax_video_start_step", 0)),
                    source_audio_start_tick=int(ctx_target.get("minimax_audio_start_tick", 0)),
                    video_context_denoise=cfg.video_context_denoise,
                    source_global_origin_frame=int(ctx_target.get("minimax_global_origin_frame", 0) or 0),
                    source_global_audio_start_tick=ctx_target.get("minimax_global_audio_start_tick"),
                    align_global_audio_grid=True,
                )
            except ValueError as exc:
                geometry_errors = (
                    "at least 5 source frames",
                    "consume the whole target",
                    "has no phase-aligned",
                )
                if any(text in str(exc) for text in geometry_errors):
                    return safe_native_result(exc)
                raise
            out_cond = _keep_window_keyframes(conditioning, int(plan["actual_context_frames"]))
            if effective_audio_mode == "Native Audio Guide":
                guide = a_ctx_from_latent[..., plan["audio_start_tick"]:plan["audio_end_tick"]].clone()
                if out_a.shape[-1] != target_audio.shape[-1]:
                    out_a = target_audio.new_zeros((*target_audio.shape[:-1], int(plan["target_audio_ticks"])))
                else:
                    out_a = target_audio.clone()
                audio_mask = torch.ones_like(audio_mask)
                guided = []
                for embedding, extra in out_cond:
                    updated = dict(extra)
                    updated["minimax_keyframes"] = list(updated.get("minimax_keyframes") or []) + [
                        {"resolved_frame_index": 0, "audio_latent": guide}
                    ]
                    guided.append([embedding, updated])
                out_cond = guided
                reason_note = " (Auto: external ref_audio detected)" if is_auto_audio else ""
                logger.info(
                    "[Native Audio Guide]%s Conditioning on %d inherited audio ticks; target audio is generated normally.",
                    reason_note,
                    plan["audio_steps"],
                )
            masked_latent = pack_av_latent(out_v, out_a, target_latent)
            masked_latent["noise_mask"] = _pack_nested_streams(video_mask, audio_mask)
            masked_latent["minimax_prefix_frames"] = int(plan["actual_context_frames"])

            # Always carry Segment 1's clean anchor bank, spectral baseline & true global origin frame forward
            src_start_step = int(ctx_target.get("minimax_video_start_step", 0))
            sink_bank_hi = ctx_target.get(SINK_ANCHORS_KEY)
            if not sink_bank_hi:
                sink_bank_hi = extract_sink_anchors(
                    v_ctx_hi,
                    max_anchors=4,
                    source_start_step=src_start_step,
                )
            root_spectral_hi = ctx_target.get(ROOT_SPECTRAL_BASELINE_KEY)
            if not root_spectral_hi:
                root_spectral_hi = extract_root_spectral_baseline(
                    v_ctx_hi,
                    source_start_step=src_start_step,
                )
            sink_bank_p1 = _resize_sink_bank(sink_bank_hi, target_hw)
            root_spectral_p1 = (
                extract_root_spectral_baseline(v_ctx_p1, source_start_step=src_start_step)
                if cross_res_p1
                else root_spectral_hi
            )
            source_video_tail_hi = v_ctx_hi[:, :, plan["start_t"]:plan["end_t"]].detach().cpu().contiguous().clone()
            end_t = int(plan["end_t"])
            parent_tail5_hi = (
                v_ctx_hi[:, :, max(0, end_t - 5):end_t].detach().cpu().contiguous().clone()
                if end_t >= 5
                else None
            )

            prev_global_origin = int(ctx_target.get("minimax_global_origin_frame", 0) or 0)
            curr_global_origin = prev_global_origin + int(plan["source_start_frame"])
            masked_latent["minimax_global_origin_frame"] = curr_global_origin
            masked_latent["minimax_global_audio_start_tick"] = int(plan["global_audio_start_tick"])
            masked_latent["minimax_prefix_audio_ticks"] = int(plan["audio_steps"])
            if sink_bank_hi:
                masked_latent[SINK_ANCHORS_KEY] = sink_bank_hi
            if root_spectral_hi:
                masked_latent[ROOT_SPECTRAL_BASELINE_KEY] = root_spectral_hi

            audio_rope_shift = float(plan.get("audio_rope_shift", 0.0) or 0.0)
            if abs(audio_rope_shift) > 1e-6 or int(out_a.shape[-1]) != int(target_audio.shape[-1]):
                logger.info(
                    "[Audio Sync Grid] global_frame=%d global_audio_start=%d target_audio_t=%d (was %d) prefix_audio=%d rope_shift=%+.4f",
                    curr_global_origin,
                    int(plan["global_audio_start_tick"]),
                    int(out_a.shape[-1]),
                    int(target_audio.shape[-1]),
                    int(plan["audio_steps"]),
                    audio_rope_shift,
                )

            scene_root_hi = None
            rolling_promoted = False
            gliding_root_hi = None
            rolled_root_id = None
            gliding_root_id = None
            src_info = ctx_target.get("minimax_clip_source") or {}
            src_proj, src_cid = src_info.get("project"), src_info.get("clip_id")
            try:
                scene_root_hi = _talking_head_root(ctx_target, v_ctx_hi)
                if (
                    sink_mode == ONE_TAKE_MODE
                    and scene_root_hi is not None
                    and not _has_video_reference(out_cond)
                    and int(plan["context_steps"]) >= 7
                ):
                    if src_proj and src_cid:
                        chain = resolve_branch_chain(src_proj, src_cid, load_project_index)
                        if chain:
                            rolled_root, roll_info = select_rolling_scene_root(
                                chain,
                                lambda cid: load_clip_asset(src_proj, cid)[0],
                                tail_steps=int(plan["context_steps"]),
                            )
                            gliding_root_hi = roll_info.get("gliding_root")
                            gliding_root_id = roll_info.get("gliding_root_id")
                            if rolled_root is not None and roll_info.get("promoted"):
                                scene_root_hi = rolled_root
                                rolled_root_id = roll_info.get("active_root_id")
                                rolling_promoted = True
                                logger.info(
                                    "[One-Take Rolling] Active root=%s (initial=%s, promotions=%d)",
                                    roll_info["active_root_id"],
                                    roll_info["initial_root_id"],
                                    roll_info["promotions"],
                                )
                            elif gliding_root_hi is not None:
                                logger.info(
                                    "[One-Take Gliding] Local moving-scene reference=%s",
                                    gliding_root_id,
                                )
            except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError) as exc:
                logger.warning("[Refresh] Could not load scene root: %s", exc)
                scene_root_hi = None
                rolling_promoted = False
                gliding_root_hi = None
                rolled_root_id = None
                gliding_root_id = None

            if scene_root_hi is not None:
                scene_root_hi = scene_root_hi.detach().cpu().contiguous().clone()
            if gliding_root_hi is not None:
                gliding_root_hi = gliding_root_hi.detach().cpu().contiguous().clone()

            has_ext_ref_video = _has_video_reference(out_cond)
            one_take_same_framing = True
            one_take_framing = None
            one_take_drift = None
            if (
                sink_mode == ONE_TAKE_MODE
                and scene_root_hi is not None
                and not has_ext_ref_video
                and int(plan["context_steps"]) >= 7
            ):
                ot_hist = source_video_tail_hi[:, :, :int(plan["context_steps"])]
                sr_for_score = scene_root_hi
                if tuple(sr_for_score.shape[3:]) != tuple(ot_hist.shape[3:]):
                    sr_for_score = resize_video_latent(sr_for_score, int(ot_hist.shape[3]), int(ot_hist.shape[4]))
                ot_scores = history_scores(sr_for_score, ot_hist)
                if ot_scores is not None:
                    one_take_drift = float(ot_scores[0])
                    one_take_framing = float(ot_scores[2])
                    ref_framing = one_take_framing
                    if one_take_drift < 1e-4:
                        interior_f = root_interior_framing_score(sr_for_score, ot_hist)
                        if interior_f is not None:
                            ref_framing = min(ref_framing, interior_f)
                    one_take_same_framing = ref_framing >= 0.90
            verified_same_rolled = bool(rolling_promoted and one_take_same_framing)

            one_take_scene_match = not (
                sink_mode == ONE_TAKE_MODE
                and (
                    (one_take_framing is not None and one_take_framing < 0.65)
                    or (
                        one_take_drift is not None
                        and one_take_drift > 0.35
                        and (one_take_framing is None or one_take_framing < 0.85)
                    )
                )
            )

            th_root_audio = None
            if sink_mode in (TALKING_HEAD_MODE, ONE_TAKE_MODE):
                try:
                    th_root_audio = _talking_head_root_audio(ctx_target, a_ctx_from_latent)
                except Exception:
                    th_root_audio = None

            # Derive Pass-1 resolution scene_root & gliding_root (prefer cached native Pass-1 latents)
            scene_root_p1 = scene_root_hi
            if scene_root_hi is not None and tuple(scene_root_hi.shape[3:]) != target_hw:
                cached_sr_p1 = None
                if rolling_promoted and src_proj and rolled_root_id:
                    cand = _load_clip_pass1_video(src_proj, rolled_root_id, target_hw=target_hw)
                    if cand is not None and int(cand.shape[2]) >= int(scene_root_hi.shape[2]):
                        cached_sr_p1 = cand[:, :, :int(scene_root_hi.shape[2])].contiguous()
                elif not rolling_promoted:
                    cand = _talking_head_root_pass1(ctx_target, target_hw)
                    if cand is not None and int(cand.shape[2]) == int(scene_root_hi.shape[2]):
                        cached_sr_p1 = cand
                scene_root_p1 = cached_sr_p1 if cached_sr_p1 is not None else resize_video_latent(scene_root_hi, target_hw[0], target_hw[1])

            gliding_root_p1 = gliding_root_hi
            if gliding_root_hi is not None and tuple(gliding_root_hi.shape[3:]) != target_hw:
                cached_gl_p1 = _load_clip_pass1_video(src_proj, gliding_root_id, target_hw=target_hw) if (src_proj and gliding_root_id) else None
                if cached_gl_p1 is not None and int(cached_gl_p1.shape[2]) >= int(gliding_root_hi.shape[2]):
                    gliding_root_p1 = cached_gl_p1[:, :, :int(gliding_root_hi.shape[2])].contiguous()
                else:
                    gliding_root_p1 = resize_video_latent(gliding_root_hi, target_hw[0], target_hw[1])

            model, out_cond, masked_latent, out_v, video_mask = _attach_native_av_continuation_wrappers(
                model=model,
                out_cond=out_cond,
                masked_latent=masked_latent,
                out_v=out_v,
                out_a=out_a,
                video_mask=video_mask,
                audio_mask=audio_mask,
                target_latent=target_latent,
                cfg=cfg,
                prefix_steps=int(plan["context_steps"]),
                prefix_frames=int(plan["actual_context_frames"]),
                curr_global_origin=curr_global_origin,
                global_audio_start_tick=int(plan["global_audio_start_tick"]),
                prefix_audio_ticks=int(plan["audio_steps"]),
                audio_rope_shift=audio_rope_shift,
                sink_bank=sink_bank_p1,
                root_spectral=root_spectral_p1,
                scene_root=scene_root_p1,
                gliding_root=gliding_root_p1,
                rolling_promoted=rolling_promoted,
                verified_same_rolled=verified_same_rolled,
                one_take_scene_match=one_take_scene_match,
                one_take_same_framing=one_take_same_framing,
                one_take_framing=one_take_framing,
                th_root_audio=th_root_audio,
                parent_tail5=parent_tail5_hi if not cross_res_p1 else v_ctx_p1[:, :, max(0, end_t - 5):end_t],
                sink_bank_persist=sink_bank_hi,
                root_spectral_persist=root_spectral_hi,
                allow_refresh_v2=True,
                parent_tail_overshoot=(None if cross_res_p1 else ctx_target.get(TAIL_OVERSHOOT_KEY)),
                parent_source_total_steps=int(end_t),
                log_prefix="",
            )

            runtime_state = {"sigma_start": None, "sigma_end": None, "steps": 0, "ended_clean": None}
            model = attach_pass_tracker_wrapper(model, runtime_state)
            model = set_model_two_pass_ctx(model, {
                "is_initial": False,
                "is_bridge": False,
                "runtime": runtime_state,
                "parent_hw": ctx_hw,
                "prefix_steps": int(plan["context_steps"]),
                "prefix_frames": int(plan["actual_context_frames"]),
                "audio_steps": int(plan["audio_steps"]),
                "audio_feather_ticks": int(plan["audio_feather_ticks"]),
                "audio_mode": effective_audio_mode,
                "audio_rope_shift": audio_rope_shift,
                "curr_global_origin": curr_global_origin,
                "global_audio_start_tick": int(plan["global_audio_start_tick"]),
                "source_video_tail_hi": source_video_tail_hi,
                "parent_tail5_hi": parent_tail5_hi,
                "scene_root_hi": scene_root_hi,
                "gliding_root_hi": gliding_root_hi,
                "rolling_promoted": rolling_promoted,
                "verified_same_rolled": verified_same_rolled,
                "one_take_scene_match": one_take_scene_match,
                "one_take_same_framing": one_take_same_framing,
                "one_take_framing": one_take_framing,
                "one_take_drift": one_take_drift,
                "th_root_audio": th_root_audio,
                "sink_bank_hi": sink_bank_hi,
                "root_spectral_hi": root_spectral_hi,
                "cfg": cfg,
            })

            sess.last_rolling_steps = int(plan["context_steps"])
            sess.last_rolling_frames = int(plan["actual_context_frames"])
            logger.info(
                "[Native Masked AV] Protected %d video frames; audio context %d ticks (%s, feather=%d); source latent %d:%d.",
                sess.last_rolling_frames,
                plan["audio_steps"],
                effective_audio_mode,
                plan["audio_feather_ticks"] if effective_audio_mode != "Native Audio Guide" else 0,
                plan["start_t"],
                plan["end_t"],
            )
            return (model, out_cond, sess, masked_latent)

        # Safe Native fallback: inject grid-aligned keyframe conditioning only.
        return safe_native_result()


_PASS1_CHECKPOINT_CACHE: Dict[Tuple[str, int, Tuple[int, ...], str], str] = {}
_PASS1_CHECKPOINT_CACHE_MAX = 32


def _resolve_archive_lineage(
    clip_context: Optional[Dict[str, Any]],
    latent: Dict[str, Any],
    project_name: str,
    parent_clip_id: str = "",
) -> Tuple[str, str, str, Optional[int], Optional[int], Optional[Dict[str, Any]], torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
    """Resolve archive project, lineage, bridge crop, and tensors from clip_context + latent."""
    parent_end_steps: Optional[int] = None
    parent_end_frames: Optional[int] = None
    link_type = "continue"
    ctx_proj = ""
    if isinstance(clip_context, dict):
        ctx_proj = str(clip_context.get("project_name", "") or "").strip()
        if ctx_proj:
            project_name = ctx_proj
        ctx_parent = str(clip_context.get("clip_id", "") or "").strip()
        ctx_cut_parent = str(clip_context.get("scene_cut_parent_id", "") or "").strip()
        if not (parent_clip_id or "").strip():
            if ctx_parent and ctx_parent != "[INITIAL_GENERATION]":
                parent_clip_id = ctx_parent
            elif ctx_cut_parent and ctx_cut_parent != "[INITIAL_GENERATION]":
                parent_clip_id = ctx_cut_parent
                link_type = "scene_cut"
        resolved_parent = (parent_clip_id or "").strip()
        if resolved_parent and resolved_parent == ctx_parent:
            raw_pes = clip_context.get("parent_end_steps")
            raw_pef = clip_context.get("parent_end_frames")
            if raw_pes is not None and int(raw_pes) > 0:
                parent_end_steps = int(raw_pes)
            if raw_pef is not None and int(raw_pef) > 0:
                parent_end_frames = int(raw_pef)

    edit = latent.get("minimax_edit_provenance")
    if edit is not None and edit.source:
        src = edit.source
        if isinstance(clip_context, dict) and (
                clip_context.get("project_name") != src["project"] or
                clip_context.get("clip_id") != src["clip_id"]):
            raise ValueError("Connect the edited Picker's clip_context to Clip Bin Saver.")
        project_name = src["project"]
        parent_clip_id = src["parent_clip_id"]
        link_type = src["link_type"]
        parent_end_steps = src["parent_end_steps"]
        parent_end_frames = src["parent_end_frames"]

    video, audio_lat = _unpack_latent(latent)
    merged_state = latent
    if edit is not None:
        edit.validate_archive(video, audio_lat)
    if video is None:
        raise ValueError("MiniMaxClipBinSaver: latent contains no video samples.")

    bridge = merged_state.get("minimax_bridge")
    if isinstance(clip_context, dict) and clip_context.get("bridge_requested") and not bridge:
        raise ValueError("Pass the two-sided masked latent through the sampler to Clip Bin Saver.")
    if bridge:
        has_left_bridge = bool(bridge.get("left_clip_id"))
        if ((has_left_bridge and parent_clip_id and parent_clip_id != bridge["left_clip_id"])
                or (clip_context and ctx_proj and project_name != bridge["project"])):
            raise ValueError("The saver project and parent must match the two-sided regeneration source.")
        if (audio_lat is None or video.shape[2] <= bridge["keep_steps"]
                or audio_lat.shape[-1] <= bridge["keep_ticks"]):
            raise ValueError("The sampled latent is missing the protected right-side context.")
        project_name = bridge["project"]
        if has_left_bridge:
            parent_clip_id = bridge["left_clip_id"]
            parent_end_steps, parent_end_frames = bridge["left_end_steps"], bridge["left_end_frames"]
        else:
            parent_end_steps, parent_end_frames = None, None
        video = video[:, :, :bridge["keep_steps"]].contiguous()
        audio_lat = audio_lat[..., :bridge["keep_ticks"]].contiguous()
        p1_vid = merged_state.get(PASS1_VIDEO_KEY)
        if torch.is_tensor(p1_vid) and p1_vid.ndim == 5 and int(p1_vid.shape[2]) > int(bridge["keep_steps"]):
            merged_state = dict(merged_state)
            merged_state[PASS1_VIDEO_KEY] = p1_vid[:, :, :int(bridge["keep_steps"])].contiguous()

    return (
        project_name,
        parent_clip_id,
        link_type,
        parent_end_steps,
        parent_end_frames,
        bridge,
        video,
        audio_lat,
        merged_state,
    )


class MiniMaxH3LatentUpscaleLoaderNode:
    """Unified loader for MiniMax H3 2D (with sharpness tiers 1-6) and 3D latent upscalers."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (list_latent_upscale_models(), {
                    "tooltip": "Select minimax_h3_latent_upscaler_2d_conv_v1_* or *_3d_conv_v1_* from models/latent_upscale_models.",
                }),
            },
            "optional": {
                "sharpness": ("INT", {
                    "default": 1, "min": 1, "max": 6, "step": 1,
                    "tooltip": "2D tier-conditioned sharpness (1 = softest / lowest MSE, 6 = sharpest). Ignored by 3D or legacy weights.",
                }),
                "precision": (["auto", "fp16", "bf16", "fp32"], {
                    "default": "auto",
                    "tooltip": "Compute dtype for the upscaler. 'auto' follows ComfyUI's VAE dtype selection.",
                }),
                "temporal_chunking": (["chunked", "single pass"], {
                    "default": "chunked",
                    "tooltip": "Chunked inference with full temporal receptive-field overlap to reduce VRAM on long clips (2D upscaler).",
                }),
                "chunk_frames": ("INT", {
                    "default": 32, "min": 4, "max": 256, "step": 4,
                    "tooltip": "Core frames per chunk when temporal_chunking is 'chunked' (2D upscaler).",
                }),
                "force_unload": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Offload 2D upscaler back to CPU after inference to free VRAM for Pass 2 sampling.",
                }),
            },
        }

    RETURN_TYPES = ("LATENT_UPSCALE_MODEL",)
    RETURN_NAMES = ("upscale_model",)
    FUNCTION = "load"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def load(
        self,
        model_name: str,
        sharpness: int = 1,
        precision: str = "auto",
        temporal_chunking: str = "chunked",
        chunk_frames: int = 32,
        force_unload: bool = True,
    ) -> Tuple[Any]:
        handle = load_h3_latent_upscaler(
            model_name_or_path=model_name,
            sharpness=int(sharpness),
            precision=str(precision or "auto"),
            temporal_chunking=str(temporal_chunking or "chunked"),
            chunk_frames=int(chunk_frames),
            force_unload=bool(force_unload),
        )
        return (handle,)


class MiniMaxSecondPassPrepareNode:
    """Prepares a Pass-1 MiniMax H3 AV latent, conditioning, and model for High-Res / Refine Pass 2.

    Single-Bus + Single-Saver flow:
    - Connects directly to Picker's clip_context and forwards an enriched clip_context to Decode/Saver.
    - Auto-checkpoints Pass-1 latent.safetensors in Clip Bin on two_pass runs (deduplicated per tensor).
    - Loads Pass-1 from Clip Bin automatically on pass2_only runs (no Pass-1 sampler needed).
    - Restores original High-Res parent prefix / bridge anchors and auto-locks clean audio.
    - Optional pass2_model swap while transferring all continuation wrappers.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
            },
            "optional": {
                "first_pass_latent": ("LATENT", {"tooltip": "连接一采采样器输出的 LATENT（补跑2采模式由系统自动跳过一采并从媒体库读取）。"}),
                "clip_context": ("MINIMAX_CLIP_CONTEXT", {"tooltip": "推荐：连接媒体库的上下文总线。自动落库一采草稿、支持原地补跑2采，并把上下文透传给解码与归档器。"}),
                "upscale_model": ("LATENT_UPSCALE_MODEL", {"tooltip": "可选：连接 MiniMax H3 Latent Upscale Loader (2D/3D)（支持 2d_conv_v1 锐度档位与 3d_conv_v1）或原生 Load Latent Upscale Model（3D）。未连接且需要放大时自动使用双线性缩放。"}),
                "pass2_model": ("MODEL", {"tooltip": "可选：二采换用不同模型/LoRA 时连接；留空则复用 model。"}),
                "upscale_factor": ("FLOAT", {
                    "default": 1.5, "min": 1.0, "max": 4.0, "step": 0.05,
                    "tooltip": "当 width/height 为 0 时的默认放大倍率；1.0 表示同分辨率二采；续写段会自动匹配父段高清分辨率。"
                }),
                "width": ("INT", {
                    "default": 0, "min": 0, "max": 8192, "step": 32,
                    "tooltip": "可选：显式指定二采宽度（像素，自动对齐 32）。0 = 按倍率或自动跟随父段高清分辨率。"
                }),
                "height": ("INT", {
                    "default": 0, "min": 0, "max": 8192, "step": 32,
                    "tooltip": "可选：显式指定二采高度（像素，自动对齐 32）。0 = 按倍率或自动跟随父段高清分辨率。"
                }),
                "audio_mode": (list(PASS2_AUDIO_MODES), {
                    "default": PASS2_AUDIO_MODES[0],
                    "tooltip": "Auto（推荐）：一采已收尾到 sigma=0 时自动锁定全部一采音频，二采专注细化画面；SplitSigmas 中段分拆时继续音画联合去噪。"
                }),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "LATENT", "MINIMAX_CLIP_CONTEXT")
    RETURN_NAMES = ("model", "conditioning", "latent", "clip_context")
    FUNCTION = "prepare"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def prepare(
        self,
        model: Any,
        conditioning: Any,
        first_pass_latent: Optional[Dict[str, Any]] = None,
        clip_context: Optional[Dict[str, Any]] = None,
        upscale_model: Optional[Any] = None,
        pass2_model: Optional[Any] = None,
        upscale_factor: float = 1.5,
        width: int = 0,
        height: int = 0,
        audio_mode: str = PASS2_AUDIO_MODES[0],
    ) -> Tuple[Any, Any, Dict[str, Any], Optional[Dict[str, Any]]]:
        upg_cid = str(
            (clip_context.get("pass2_upgrade_clip_id") if isinstance(clip_context, dict) else "") or ""
        ).strip()
        if upg_cid and upg_cid != "[INITIAL_GENERATION]":
            upg_proj = str(
                (clip_context.get("pass2_upgrade_project") if isinstance(clip_context, dict) else "")
                or (clip_context.get("project_name") if isinstance(clip_context, dict) else "")
                or "Default_Project"
            ).strip() or "Default_Project"
            p1_video, _, audio, _, _, meta_dict = load_clip_pass_pair(upg_proj, upg_cid)
            state_dict = decode_state(meta_dict, meta_dict)
            state_dict.pop(PASS1_VIDEO_KEY, None)
            if first_pass_latent is None:
                loaded_lat = pack_av_latent(p1_video, audio)
                loaded_lat.update(state_dict)
                first_pass_latent = loaded_lat
            if not get_model_two_pass_ctx(model):
                ctx = _build_pass2_ctx_from_clip(upg_proj, upg_cid, p1_video, meta_dict)
                model = set_model_two_pass_ctx(model, ctx)
            out_clip_context = dict(clip_context)
            out_clip_context["pass2_upgrade_clip_id"] = upg_cid
            out_clip_context["pass2_upgrade_project"] = upg_proj
            parent_id = str(meta_dict.get("parent_clip_id") or "").strip()
            link_type = str(meta_dict.get("link_type") or "continue").strip()
            if parent_id and link_type != "scene_cut":
                try:
                    p_vid, p_aud, _, _, _ = load_clip_asset(upg_proj, parent_id, prefer_pass2=True)
                    out_clip_context["prev_latent"] = pack_av_latent(p_vid, p_aud)
                    out_clip_context["clip_id"] = parent_id
                except Exception as exc:
                    logger.warning("[Second Pass] Could not load parent '%s' for decode context: %s", parent_id, exc)
                    out_clip_context["prev_latent"] = None
                    out_clip_context["clip_id"] = "[INITIAL_GENERATION]"
            else:
                out_clip_context["prev_latent"] = None
                out_clip_context["clip_id"] = "[INITIAL_GENERATION]"
            logger.info(
                "[Second Pass] Loaded Pass-1 checkpoint '%s' from project '%s' (%dx%d).",
                upg_cid, upg_proj, int(p1_video.shape[4]) * 16, int(p1_video.shape[3]) * 16,
            )
            out_model, out_cond, out_latent = _prepare_second_pass_from_ctx(
                model=model,
                conditioning=conditioning,
                first_pass_latent=first_pass_latent,
                upscale_model=upscale_model,
                pass2_model=pass2_model,
                upscale_factor=upscale_factor,
                width=width,
                height=height,
                audio_mode=audio_mode,
            )
            out_latent["minimax_pass2_upgrade_clip_id"] = upg_cid
            out_latent["minimax_pass2_upgrade_project"] = upg_proj
            return (out_model, out_cond, out_latent, out_clip_context)

        if first_pass_latent is None:
            raise ValueError("MiniMaxSecondPassPrepare requires 'first_pass_latent' (or a pass2_only clip_context).")

        rt_info = (get_model_two_pass_ctx(model) or first_pass_latent.get(TWO_PASS_CTX_KEY) or {}).get("runtime") or {}
        pass1_ended_clean = bool(rt_info["ended_clean"]) if rt_info.get("ended_clean") is not None else True

        out_clip_context = clip_context
        saved_cid = ""
        saved_proj = ""
        if (
            pass1_ended_clean
            and isinstance(clip_context, dict)
            and first_pass_latent.get("minimax_edit") is None
            and first_pass_latent.get("minimax_edit_provenance") is None
        ):
            v1_peek, _ = _unpack_latent(first_pass_latent)
            if v1_peek is not None and v1_peek.ndim == 5:
                (
                    proj,
                    parent_id,
                    link_type,
                    parent_end_steps,
                    parent_end_frames,
                    bridge,
                    v1_save,
                    a1_save,
                    state_save,
                ) = _resolve_archive_lineage(
                    clip_context,
                    first_pass_latent,
                    str(clip_context.get("project_name") or "Default_Project").strip() or "Default_Project",
                )
                cache_key = (proj, int(v1_peek.data_ptr()), tuple(int(x) for x in v1_peek.shape), parent_id)
                cached_cid = _PASS1_CHECKPOINT_CACHE.get(cache_key, "")
                if cached_cid and os.path.isdir(get_clip_dir(proj, cached_cid, ensure=False)):
                    saved_cid = cached_cid
                    logger.info("[Second Pass] Reusing Pass-1 checkpoint '%s' in '%s'.", saved_cid, proj)
                else:
                    idx = load_project_index(proj)
                    shot_tag = f"Shot {len(idx.get('clips', [])) + 1}"
                    meta_obj, _, _ = save_clip_asset(
                        video_tensor=v1_save,
                        audio_tensor=a1_save,
                        images=None,
                        project_name=proj,
                        shot_tag=shot_tag,
                        prompt="",
                        rating=3,
                        parent_clip_id=parent_id,
                        save_video=False,
                        continuation_state=state_save,
                        parent_end_steps=parent_end_steps,
                        parent_end_frames=parent_end_frames,
                        link_type=link_type,
                        bridge_links=bridge,
                    )
                    saved_cid = meta_obj.clip_id
                    if len(_PASS1_CHECKPOINT_CACHE) >= _PASS1_CHECKPOINT_CACHE_MAX:
                        _PASS1_CHECKPOINT_CACHE.pop(next(iter(_PASS1_CHECKPOINT_CACHE)))
                    _PASS1_CHECKPOINT_CACHE[cache_key] = saved_cid
                    logger.info("[Second Pass] Auto-checkpointed Pass-1 '%s' (%s) in '%s'.", saved_cid, shot_tag, proj)
                saved_proj = proj
                out_clip_context = dict(clip_context)
                out_clip_context["pass2_upgrade_clip_id"] = saved_cid
                out_clip_context["pass2_upgrade_project"] = saved_proj
                if not get_model_two_pass_ctx(model):
                    _, _, _, _, _, ckpt_meta = load_clip_pass_pair(saved_proj, saved_cid)
                    model = set_model_two_pass_ctx(
                        model, _build_pass2_ctx_from_clip(saved_proj, saved_cid, v1_save, ckpt_meta)
                    )

        out_model, out_cond, out_latent = _prepare_second_pass_from_ctx(
            model=model,
            conditioning=conditioning,
            first_pass_latent=first_pass_latent,
            upscale_model=upscale_model,
            pass2_model=pass2_model,
            upscale_factor=upscale_factor,
            width=width,
            height=height,
            audio_mode=audio_mode,
        )
        detected_tp_mode = out_latent.get("minimax_two_pass_mode")
        if isinstance(out_clip_context, dict):
            out_clip_context = dict(out_clip_context)
            if detected_tp_mode in ("full_refine", "truncated_x0", "split_warmup"):
                out_clip_context["two_pass_mode"] = detected_tp_mode
        if saved_cid:
            out_latent["minimax_pass2_upgrade_clip_id"] = saved_cid
            out_latent["minimax_pass2_upgrade_project"] = saved_proj
        elif not pass1_ended_clean and isinstance(out_clip_context, dict):
            out_clip_context.pop("pass2_upgrade_clip_id", None)
            out_clip_context.pop("pass2_upgrade_project", None)
            p1_target_hw = out_latent.get("minimax_pass1_target_hw")
            if isinstance(p1_target_hw, (list, tuple)) and len(p1_target_hw) == 2:
                out_clip_context["pass1_target_hw"] = [int(p1_target_hw[0]), int(p1_target_hw[1])]
                logger.info(
                    "[Second Pass] Truncated Pass-1 x0 detected (ended_clean=False); deferring clean low-res (%dx%d) + HD save to final Saver.",
                    int(p1_target_hw[1]) * 16, int(p1_target_hw[0]) * 16,
                )
            else:
                out_clip_context.pop("pass1_target_hw", None)
                logger.info("[Second Pass] Continuous SplitSigmas Pass-1 detected (ended_clean=False); skipping Pass-1 checkpoint.")
        return (out_model, out_cond, out_latent, out_clip_context)


class MiniMaxTrimPrefixLatentNode:
    """Automatically trims redundant prefix overlap frames from video and audio.
    
    SUPPORTED MODES:
    1. Pixel & Waveform Space (RECOMMENDED): Connect decoded 'images' and 'audio'.
       Trims decoded frames without another VAE encode/decode pass.
    2. Latent Space: Connect 'latent'. Trims raw latent steps.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "trim_frames": ("INT", {
                    "default": 0, "min": 0, "max": 124, "step": 1,
                    "tooltip": "裁切的前置重叠帧数 (如 22 帧)。设为 0 且连接了 session/config 时将自动识别"
                }),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "【强烈推荐】解码后的完整画面。在像素空间裁切，彻底杜绝 VAE 闪烁与偏色！"}),
                "audio": ("AUDIO", {"tooltip": "【强烈推荐】解码后的音频。精确同步毫秒级样本截断，杜绝音画不同步"}),
                "latent": ("LATENT", {"tooltip": "原始采样 latent (可选，若已连接 images/audio 则无需裁切 latent)"}),
                "session": ("MINIMAX_SESSION",),
                "cache_config": ("MINIMAX_CACHE_CONFIG",),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0}),
                "match_tail": ("BOOLEAN", {"default": True, "tooltip": "尾部时长严格对齐：消除 H3 40Hz 音频与 24fps 画面约8ms的网格舍入累积误差"}),
                "video_latent": ("LATENT",),  # Backward compatibility alias
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT")
    RETURN_NAMES = ("trimmed_images", "trimmed_audio", "trimmed_latent")
    FUNCTION = "trim"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def trim(
        self,
        trim_frames: int = 0,
        images: Optional[torch.Tensor] = None,
        audio: Optional[Dict[str, Any]] = None,
        latent: Optional[Dict[str, Any]] = None,
        video_latent: Optional[Dict[str, Any]] = None,
        session: Optional[LongVideoSession] = None,
        cache_config: Optional[KVCacheConfig] = None,
        fps: float = 24.0,
        match_tail: bool = True,
        **kwargs
    ) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        # 1. Determine trim frame count
        actual_trim_frames = trim_frames
        if actual_trim_frames <= 0:
            if session is not None:
                # Strictly respect session: 0 for initial clip, >0 for continuation clips
                actual_trim_frames = session.last_rolling_frames
            elif cache_config is not None:
                # Protect initial clip from accidental trimming when session is not connected:
                # Only continuation clips contain 'noise_mask' in target_latent
                target_latent = latent if latent is not None else video_latent
                has_noise_mask = bool(target_latent is not None and isinstance(target_latent, dict) and "noise_mask" in target_latent)
                if has_noise_mask:
                    actual_trim_frames = int(target_latent.get("minimax_prefix_frames", cache_config.rolling_frames))
                else:
                    logger.info("[Trim AV] No session connected and no noise_mask in latent; preserving full initial clip (0 trim frames).")
                    actual_trim_frames = 0


        # 2. Pixel & audio waveform trimming (Golden Standard)
        out_images = None
        out_audio = None
        if images is not None:
            out_images, out_audio = trim_images_and_audio(
                images=images,
                audio=audio,
                trim_frames=actual_trim_frames,
                fps=fps,
                match_tail=match_tail
            )
            logger.info(
                "[Trim AV] Cleanly trimmed %d leading frames in pixel space. Output: %d frames (~%.2fs). Zero VAE flicker.",
                actual_trim_frames, out_images.shape[0], out_images.shape[0] / float(fps)
            )
        elif audio is not None:
            normalized = _standardize_audio_dict(audio)
            if normalized is not None:
                sr = int(normalized.get("sample_rate", 32000))
                head = max(0, round(actual_trim_frames / fps * sr))
                out_audio = dict(normalized, waveform=normalized["waveform"][..., head:])
                if head > 0:
                    out_audio.pop("minimax_audio_context", None)
                    if head <= normalized["waveform"].shape[-1]:
                        out_audio["minimax_audio_context"] = normalized["waveform"][..., :head]

        if actual_trim_frames > 0 and session is not None:
            session.is_current_clip_trimmed = True

        # 3. Latent trimming (fallback / passthrough)
        out_latent = None
        target_latent = _restore_edit(latent if latent is not None else video_latent)
        if target_latent is not None:
            trim_steps = 0
            if actual_trim_frames > 0:
                trim_steps = pixel_frames_to_latent_steps(actual_trim_frames)

            v, a_from_latent = _unpack_latent(target_latent)
            if v is None:
                v = target_latent.get("samples")

            if v is not None:
                source_step = int(target_latent.get("minimax_video_start_step", 0))
                if actual_trim_frames > 0:
                    bounds = latent_boundaries(v.shape[2], source_step)
                    trim_steps = next((i for i, end in enumerate(bounds) if end >= actual_trim_frames), v.shape[2])
                if trim_steps > 0:
                    trimmed_v = v[:, :, trim_steps:]
                else:
                    trimmed_v = v
                trimmed_a = None
                if a_from_latent is not None:
                    if trim_steps > 0:
                        end_frame = latent_boundaries(source_step + trim_steps)[-1]
                        audio_origin = int(target_latent.get("minimax_audio_start_tick", 0))
                        audio_trim_steps = min(max(0, round(end_frame * 40.0 / 24.0) - audio_origin), a_from_latent.shape[-1])
                        trimmed_a = trim_audio_latents(a_from_latent, audio_trim_steps)
                    else:
                        trimmed_a = a_from_latent
                out_latent = pack_av_latent(trimmed_v, trimmed_a, original_dict=target_latent)
                if trim_steps > 0:
                    out_latent["minimax_video_start_step"] = int(target_latent.get("minimax_video_start_step", 0)) + min(trim_steps, v.shape[2])
                    out_latent["minimax_audio_start_tick"] = int(target_latent.get("minimax_audio_start_tick", 0)) + (audio_trim_steps if a_from_latent is not None else 0)
                    out_latent.pop("noise_mask", None)
                    out_latent["minimax_prefix_frames"] = 0
            else:
                out_latent = target_latent

        if out_images is None:
            out_images = images if images is not None else torch.empty((0, 768, 1344, 3), dtype=torch.float32)
        if out_audio is None:
            out_audio = audio

        return (out_images, out_audio, out_latent)



class MiniMaxLongVideoStitcherNode:
    """Seamlessly stitches previous long video and current newly generated clip in pixel & waveform space.

    Applies:
    1. Zero-VAE-distortion pixel-space joining with luminance gain matching and smooth cosine S-curve crossfade.
    2. Waveform-space sample-accurate audio concatenation with complementary cosine overlap gains.
    3. Handles initial clip mode gracefully when prev_images or prev_audio is empty or None.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "trim_frames": ("INT", {
                    "default": 0, "min": 0, "max": 192, "step": 1,
                    "tooltip": "当前片段在缝合前需要裁切的前缀帧数。设为 0 时若连接了 session/config 将自动获取"
                }),
                "crossfade_frames": ("INT", {
                    "default": 4, "min": 0, "max": 30, "step": 1,
                    "tooltip": "画面重叠接缝处的余弦 S 曲线混合平滑过渡帧数 (推荐 2~6 帧)"
                }),
                "luminance_match": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "自动检测并平滑纠正前后片段的全局亮度色差，杜绝接缝闪光"
                }),
                "luminance_fade_frames": ("INT", {
                    "default": 16, "min": 1, "max": 60, "step": 1,
                    "tooltip": "亮度增益向原生亮度平滑回退过渡的帧数"
                }),
                "crossfade_ms": ("FLOAT", {
                    "default": 15.0, "min": 0.0, "max": 500.0, "step": 1.0,
                    "tooltip": "音频接缝余弦淡化时长（毫秒）。保留重叠上下文时交叉淡化，否则在接缝两侧淡出/淡入，保持音画时长。"
                }),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0}),
            },
            "optional": {
                "prev_images": ("IMAGE", {"tooltip": "前置已累积的长视频画面。首段生成时可留空"}),
                "curr_images": ("IMAGE", {"tooltip": "当前生成的片段画面 (来自 VAEDecode 或 TrimPrefix)"}),
                "prev_audio": ("AUDIO", {"tooltip": "前置已累积的音频流。首段生成时可留空"}),
                "curr_audio": ("AUDIO", {"tooltip": "当前生成的音频流 (来自 VAEDecodeAudio 或 TrimPrefix)"}),
                "session": ("MINIMAX_SESSION",),
                "cache_config": ("MINIMAX_CACHE_CONFIG",),
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT")
    RETURN_NAMES = ("stitched_images", "stitched_audio", "total_frames")
    FUNCTION = "stitch"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def stitch(
        self,
        trim_frames: int = 0,
        crossfade_frames: int = 4,
        luminance_match: bool = True,
        luminance_fade_frames: int = 16,
        crossfade_ms: float = 15.0,
        fps: float = 24.0,
        prev_images: Optional[torch.Tensor] = None,
        curr_images: Optional[torch.Tensor] = None,
        prev_audio: Optional[Dict[str, Any]] = None,
        curr_audio: Optional[Dict[str, Any]] = None,
        session: Optional[LongVideoSession] = None,
        cache_config: Optional[KVCacheConfig] = None,
        **kwargs
    ) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, Any]], int]:
        # Determine trim frames for curr_images/audio
        actual_trim_frames = trim_frames
        if actual_trim_frames <= 0:
            if session is not None and getattr(session, "is_current_clip_trimmed", False):
                logger.info(
                    "[Long Video Stitcher] Input clip was already trimmed upstream by MiniMaxTrimPrefixLatent. "
                    "Skipping duplicate trimming (0 trim frames) to prevent audio/video loss."
                )
                actual_trim_frames = 0
            elif session is not None:
                actual_trim_frames = session.last_rolling_frames
            elif cache_config is not None and prev_images is not None and prev_images.shape[0] > 0:
                actual_trim_frames = cache_config.rolling_frames

        # Standardize inputs
        prev_img_std = _standardize_image_tensor(prev_images)
        curr_img_std = _standardize_image_tensor(curr_images)
        prev_aud_std = _standardize_audio_dict(prev_audio)
        curr_aud_std = _standardize_audio_dict(curr_audio)

        out_images = None
        if curr_img_std is not None and curr_img_std.shape[0] > 0:
            out_images = stitch_video_images(
                prev_images=prev_img_std,
                curr_images=curr_img_std,
                trim_frames=actual_trim_frames,
                crossfade_frames=crossfade_frames,
                luminance_match=luminance_match,
                luminance_fade_frames=luminance_fade_frames,
            )
        elif prev_img_std is not None:
            out_images = prev_img_std
        else:
            out_images = torch.empty((0, 768, 1344, 3), dtype=torch.float32)

        curr_total_f = curr_img_std.shape[0] if curr_img_std is not None else 0
        out_audio = None
        if curr_aud_std is not None:
            out_audio = stitch_audio_waveforms(
                prev_audio=prev_aud_std,
                curr_audio=curr_aud_std,
                curr_total_frames=curr_total_f,
                trim_frames=actual_trim_frames,
                crossfade_ms=crossfade_ms,
                fps=fps,
            )
        else:
            out_audio = prev_aud_std

        total_f = int(out_images.shape[0]) if out_images is not None else 0
        logger.info(
            "[Long Video Stitcher] Seamlessly stitched. Total video: %d frames (~%.2fs).",
            total_f, total_f / float(fps)
        )
        return (out_images, out_audio, total_f)


class MiniMaxCacheMonitorNode:
    """Provides operational telemetry for the current continuation session."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "session": ("MINIMAX_SESSION",),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("telemetry_report",)
    FUNCTION = "report"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def report(self, session: LongVideoSession) -> Tuple[str]:
        native_masked = session.config.is_native_masked_av_mode()
        status_str = "Native Masked AV" if native_masked else "Safe Native fallback"
        report_str = (
            f"=== MiniMax H3 Continuation Telemetry ===\n"
            f"Mode: {status_str}\n"
            f"Current Clip: #{session.current_clip_index}\n"
            f"Configured Protected Context: {session.config.rolling_frames} frames\n"
            f"Last Protected Context: {session.last_rolling_frames} frames ({session.last_rolling_steps} latent steps)\n"
            f"Accumulated Clips: {len(session.accumulated_video_latents)}"
        )
        return (report_str,)


def _stat_path_sig(path: str) -> str:
    try:
        st = os.stat(path, follow_symlinks=False)
        return f"{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        return "missing"


def _stat_clip_files_sig(
    project_name: str,
    clip_id: str,
    filenames: Tuple[str, ...] = ("latent.safetensors", "pass2_latent.safetensors", "meta.json"),
) -> str:
    try:
        folder = get_clip_dir(project_name, clip_id, ensure=False)
    except (OSError, ValueError):
        return f"{clip_id}:invalid"
    parts = [f"{fn}={_stat_path_sig(os.path.join(folder, fn))}" for fn in filenames]
    return f"{clip_id}:" + ",".join(parts)


def _stat_timeline_state_sig(project_name: str) -> str:
    p_name = (project_name or "Video_Edit_Project").strip()
    try:
        proj_dir = get_project_dir(p_name, ensure=False)
        tl_dir = os.path.join(proj_dir, ".timeline")
        sig_parts = [
            os.path.normcase(os.path.abspath(tl_dir)),
            f"meta={_stat_path_sig(os.path.join(tl_dir, 'session_meta.json'))}",
        ]
        if os.path.isdir(tl_dir):
            master_entries = []
            with os.scandir(tl_dir) as it:
                for entry in it:
                    if (
                        entry.is_file(follow_symlinks=False)
                        and entry.name.startswith("master")
                        and entry.name.endswith(".safetensors")
                    ):
                        st = entry.stat(follow_symlinks=False)
                        master_entries.append((entry.name, st.st_mtime_ns, st.st_size))
            sig_parts.append(f"masters={sorted(master_entries)}")
        else:
            sig_parts.append("no_masters")
        patches_dir = os.path.join(tl_dir, "patches")
        if os.path.isdir(patches_dir):
            entries = []
            with os.scandir(patches_dir) as it:
                for entry in it:
                    if entry.is_file(follow_symlinks=False):
                        st = entry.stat(follow_symlinks=False)
                        entries.append((entry.name, st.st_mtime_ns, st.st_size))
            sig_parts.append(f"patches={sorted(entries)}")
        else:
            sig_parts.append("no_patches")
        return "|".join(sig_parts)
    except Exception:
        return f"{p_name}|stat_err"


class MiniMaxSaveLatentNode:
    """Saves the complete joint MiniMax H3 AV latent to safetensors for seamless continuation.
    
    Guarantees 100% independent, standalone operation without requiring external continuation suites.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "Sampler output joint AV latent to save."}),
                "filename_prefix": ("STRING", {
                    "default": "minimax_h3/clip",
                    "tooltip": "Subfolder and filename prefix in ComfyUI output directory."
                }),
                "clip_index": ("INT", {
                    "default": 1, "min": 0, "max": 99999, "step": 1,
                    "tooltip": "Fixed chain slot (1, 2, 3...). 0 = auto-incrementing."
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("saved_path", "latent_info")
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "MiniMaxH3/PrefixStream"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def save(
        self,
        latent: Dict[str, Any],
        filename_prefix: str = "minimax_h3/clip",
        clip_index: int = 1,
        **kwargs
    ) -> Tuple[str, str]:
        if latent is None:
            raise ValueError("MiniMaxSaveLatent: 'latent' input is required.")

        latent = _restore_edit(latent)
        video, audio = _unpack_latent(latent)
        if video is None:
            raise ValueError("MiniMaxSaveLatent: latent contains no video samples.")

        video_cpu = video.detach().cpu().contiguous()
        audio_cpu = audio.detach().cpu().contiguous() if audio is not None else None

        try:
            import folder_paths
            base_dir = folder_paths.get_output_directory()
        except Exception:
            base_dir = "output"

        target_dir = os.path.join(base_dir, os.path.dirname(filename_prefix))
        os.makedirs(target_dir, exist_ok=True)

        base_name = os.path.basename(filename_prefix)
        if clip_index > 0:
            filename = f"{base_name}_{clip_index:05d}.safetensors"
        else:
            filename = f"{base_name}_temp.safetensors"
        full_path = os.path.join(target_dir, filename)

        tensors = {"video": video_cpu}
        if audio_cpu is not None:
            tensors["audio"] = audio_cpu
        state_tensors, state_metadata = encode_state(latent)
        tensors.update(state_tensors)

        frame_count = latent_steps_to_pixel_frames(video_cpu.shape[2])

        if st_save is not None:
            st_save(
                tensors,
                full_path,
                metadata={
                    "format": "minimax_h3_av_latent",
                    "frame_count": str(frame_count),
                    "clip_index": str(clip_index),
                    "video_shape": json.dumps(list(video_cpu.shape)),
                    "audio_shape": json.dumps(list(audio_cpu.shape)) if audio_cpu is not None else "none",
                    **state_metadata,
                }
            )
        else:
            tensors["minimax_metadata"] = state_metadata
            torch.save(tensors, full_path)

        info_str = f"{frame_count} frames | Video {tuple(video_cpu.shape)}"
        if audio_cpu is not None:
            info_str += f" | Audio {tuple(audio_cpu.shape)}"
        logger.info("[Save Latent] Successfully saved %s -> %s", info_str, full_path)
        return (full_path, info_str)


class MiniMaxLoadLatentNode:
    """Loads a saved MiniMax H3 joint AV latent for continuation and long-video stitching.
    
    Guarantees 100% independent, standalone operation: compatible with any saved H3 safetensors latent.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_path": ("STRING", {
                    "default": "minimax_h3/clip",
                    "tooltip": "Folder or filepath relative to ComfyUI output, or absolute path."
                }),
                "clip_index": ("INT", {
                    "default": 1, "min": 0, "max": 99999, "step": 1,
                    "tooltip": "Clip index to load (e.g. 1 to continue Clip 2). 0 = latest file."
                }),
            }
        }

    RETURN_TYPES = ("LATENT", "STRING", "STRING")
    RETURN_NAMES = ("latent", "loaded_path", "latent_info")
    FUNCTION = "load"
    CATEGORY = "MiniMaxH3/PrefixStream"

    @classmethod
    def _resolve_target_file(
        cls,
        latent_path: str = "minimax_h3/clip",
        clip_index: int = 1,
    ) -> Tuple[str, str]:
        try:
            import folder_paths
            base_dir = folder_paths.get_output_directory()
        except Exception:
            base_dir = "output"

        p = (latent_path or "").strip().strip('"').strip("'")
        if not os.path.isabs(p):
            full_target = os.path.join(base_dir, p)
        else:
            full_target = p

        parent_dir = os.path.dirname(full_target)
        if os.path.isfile(full_target):
            target_file = full_target
        else:
            base_name = os.path.basename(full_target)
            if os.path.isdir(parent_dir):
                if clip_index > 0:
                    candidates = [f for f in os.listdir(parent_dir) if f.startswith(base_name) and f.endswith(".safetensors")]
                    matched = [f for f in candidates if f"_{clip_index:05d}" in f or f"_{clip_index}." in f or f"_{clip_index}_" in f]
                    if matched:
                        target_file = os.path.join(parent_dir, matched[0])
                    else:
                        target_file = os.path.join(parent_dir, f"{base_name}_{clip_index:05d}.safetensors")
                else:
                    candidates = [os.path.join(parent_dir, f) for f in os.listdir(parent_dir) if f.endswith(".safetensors")]
                    if candidates:
                        target_file = max(candidates, key=os.path.getmtime)
                    else:
                        target_file = full_target
            else:
                target_file = full_target
        return target_file, parent_dir

    @classmethod
    def IS_CHANGED(
        cls,
        latent_path: str = "minimax_h3/clip",
        clip_index: int = 1,
        **kwargs,
    ) -> str:
        idx = int(clip_index or 0)
        try:
            target_file, parent_dir = cls._resolve_target_file(latent_path, idx)
            sig_parts = [
                str(latent_path or ""),
                str(idx),
                os.path.normcase(os.path.abspath(target_file)),
                _stat_path_sig(target_file),
            ]
            if (idx <= 0 or not os.path.isfile(target_file)) and os.path.isdir(parent_dir):
                entries = []
                with os.scandir(parent_dir) as it:
                    for entry in it:
                        if entry.name.endswith(".safetensors") and entry.is_file(follow_symlinks=False):
                            st = entry.stat(follow_symlinks=False)
                            entries.append((entry.name, st.st_mtime_ns, st.st_size))
                sig_parts.append(str(sorted(entries)))
            return "|".join(sig_parts)
        except OSError:
            return f"{latent_path or ''}|{idx}|stat_err"

    def load(
        self,
        latent_path: str = "minimax_h3/clip",
        clip_index: int = 1
    ) -> Tuple[Dict[str, Any], str, str]:
        target_file, _ = self._resolve_target_file(latent_path, clip_index)

        if not os.path.exists(target_file):
            raise FileNotFoundError(f"MiniMaxLoadLatent: file not found at '{target_file}'")

        if st_load is not None:
            tensors = st_load(target_file, device="cpu")
            with safe_open(target_file, framework="pt", device="cpu") as stored:
                state_metadata = stored.metadata() or {}
        else:
            try:
                tensors = torch.load(target_file, map_location="cpu")
            except RuntimeError as exc:
                if "safetensors is not installed" in str(exc):
                    with open(target_file, "rb") as f:
                        tensors = torch.load(f, map_location="cpu")
                else:
                    raise

        if "video" not in tensors:
            raise ValueError(f"MiniMaxLoadLatent: '{target_file}' does not contain 'video' tensor.")

        video = tensors["video"]
        audio = tensors.get("audio", None)

        out_latent = pack_av_latent(video, audio)
        out_latent.update(decode_state(tensors, state_metadata if st_load is not None else tensors.get("minimax_metadata", {})))
        frame_count = latent_steps_to_pixel_frames(video.shape[2])
        info_str = f"{frame_count} frames | Video {tuple(video.shape)}"
        if audio is not None:
            info_str += f" | Audio {tuple(audio.shape)}"

        logger.info("[Load Latent] Successfully loaded %s (%s)", target_file, info_str)
        return (out_latent, target_file, info_str)


class MiniMaxClipBinSaverNode:
    """Saves a unified MiniMax H3 AV Latent into the Clip Bin media pool with keyframes, preview card, and rich metadata."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "【核心音画潜空间】采样器输出的原生联合音画 Latent (支持 MiniMax H3 官方 NestedTensor，包含完整视频与音频潜空间)"}),
                "project_name": ("STRING", {
                    "default": "Default_Project",
                    "tooltip": "【项目/分镜箱名称】未连接 clip_context 时手动指定归档项目；连接 clip_context 后自动跟随媒体库当前项目"
                }),
            },
            "optional": {
                "clip_context": ("MINIMAX_CLIP_CONTEXT", {"tooltip": "【上下文总线（推荐）】直接连接媒体库选择器或二采准备节点的 clip_context 输出，自动同步当前项目名、父镜头血缘与原地补写目标。"}),
                "images": ("IMAGE", {"tooltip": "【渲染像素画面】连接当前片段解码后的画面，用于生成首尾帧缩略图。"}),
                "video_file_name": (any_type, {"forceInput": True, "tooltip": "【关联合成视频名】连接 VHS_VideoCombine 的 Filenames 输出，直接归档带音轨的 MP4。"}),
                "prompt": ("STRING", {"forceInput": True, "tooltip": "【本段正向提示词】连接提示词文本，自动记录到镜头详情中。"}),
            },
            "hidden": {"graph": "PROMPT", "node_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("clip_id", "preview_image", "bin_path")
    OUTPUT_NODE = True
    FUNCTION = "save_clip"
    CATEGORY = "MiniMaxH3/ClipBin"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def save_clip(
        self,
        latent: Dict[str, Any],
        project_name: str = "Default_Project",
        shot_tag: str = "Auto (自动编号)",
        rating: int = 3,
        images: Optional[torch.Tensor] = None,
        audio: Optional[Dict[str, Any]] = None,
        prompt: str = "",
        parent_clip_id: str = "",
        video_file_name: Any = "",
        save_video: bool = True,
        clip_context: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        if latent is None:
            raise ValueError("MiniMaxClipBinSaver: 'latent' input is required.")
        _check_edit_metadata(latent, "latent", kwargs.get("graph"), kwargs.get("node_id"), clip_context)
        latent = _restore_edit(latent)

        upgrade_clip_id = str(
            ((clip_context or {}).get("pass2_upgrade_clip_id") if isinstance(clip_context, dict) else "")
            or latent.get("minimax_pass2_upgrade_clip_id")
            or ""
        ).strip()
        if upgrade_clip_id == "[INITIAL_GENERATION]":
            upgrade_clip_id = ""
        upgrade_proj = str(
            ((clip_context or {}).get("pass2_upgrade_project") if isinstance(clip_context, dict) else "")
            or latent.get("minimax_pass2_upgrade_project")
            or (clip_context.get("project_name") if isinstance(clip_context, dict) else "")
            or project_name
        ).strip() or project_name

        # Handle video_file_name if passed as list/tuple from VHS_VideoCombine Filenames
        def _extract_filename(val: Any) -> str:
            if isinstance(val, (list, tuple)):
                if not val:
                    return ""
                for item in val:
                    if isinstance(item, (list, tuple)):
                        extracted = _extract_filename(item)
                        if extracted and any(extracted.lower().endswith(e) for e in (".mp4", ".webm", ".mov", ".mkv")):
                            return extracted
                    elif isinstance(item, str) and any(item.lower().endswith(e) for e in (".mp4", ".webm", ".mov", ".mkv")):
                        return item.strip()
                return _extract_filename(val[-1])
            s = str(val).strip()
            return s if s.lower() not in ("true", "false", "none") else ""

        def _build_saver_ui(clip_dir_path: str, cid: str):
            try:
                import folder_paths
                base_dir = folder_paths.get_output_directory()
                image_type = "output"
                try:
                    subfolder = os.path.relpath(clip_dir_path, base_dir)
                except ValueError:
                    subfolder = ""
                if not subfolder or subfolder == "." or subfolder.startswith("..") or os.path.isabs(subfolder):
                    import shutil as _shutil
                    temp_dir = folder_paths.get_temp_directory()
                    preview_sub = os.path.join("minimax_h3_previews", cid)
                    preview_dst_dir = os.path.join(temp_dir, preview_sub)
                    os.makedirs(preview_dst_dir, exist_ok=True)
                    _shutil.copy2(os.path.join(clip_dir_path, "preview.png"), os.path.join(preview_dst_dir, "preview.png"))
                    subfolder = preview_sub
                    image_type = "temp"
                return [{"filename": "preview.png", "subfolder": subfolder, "type": image_type}]
            except Exception:
                return []

        raw_tp_mode = (
            (clip_context.get("two_pass_mode") if isinstance(clip_context, dict) else None)
            or (latent.get("minimax_two_pass_mode") if isinstance(latent, dict) else None)
        )
        eff_tp_mode = raw_tp_mode if raw_tp_mode in ("full_refine", "truncated_x0", "split_warmup") else None

        if upgrade_clip_id:
            v2_upg, a2_upg = _unpack_latent(latent)
            if v2_upg is None:
                raise ValueError("MiniMaxClipBinSaver: Pass-2 upgrade latent contains no video samples.")
            bridge_upg = latent.get("minimax_bridge")
            if bridge_upg and int(v2_upg.shape[2]) > int(bridge_upg["keep_steps"]):
                v2_upg = v2_upg[:, :, :int(bridge_upg["keep_steps"])].contiguous()
                if a2_upg is not None and int(a2_upg.shape[-1]) > int(bridge_upg["keep_ticks"]):
                    a2_upg = a2_upg[..., :int(bridge_upg["keep_ticks"])].contiguous()
            images_upg = _standardize_image_tensor(images)
            audio_upg = _standardize_audio_dict(audio)
            resolved_vname_upg = _extract_filename(video_file_name) if video_file_name is not None else ""
            if resolved_vname_upg:
                resolved_vname_upg = os.path.basename(resolved_vname_upg)
            upg_meta, clip_dir, preview_pil = save_pass2_for_existing_clip(
                project_name=upgrade_proj,
                clip_id=upgrade_clip_id,
                video_tensor=v2_upg,
                audio_tensor=a2_upg,
                images=images_upg,
                associated_video_path=resolved_vname_upg,
                raw_video_source=video_file_name,
                audio_dict=audio_upg,
                save_video=save_video,
                prompt=prompt if isinstance(prompt, str) else str(prompt or ""),
                two_pass_mode=eff_tp_mode,
            )
            logger.info("[Clip Bin Saver] Upgraded clip '%s' in '%s' with Pass-2 HD (%s -> %s)",
                        upgrade_clip_id, upgrade_proj, upg_meta.get("pass1_resolution"), upg_meta.get("pass2_resolution"))
            return {
                "ui": {"images": _build_saver_ui(clip_dir, upgrade_clip_id)},
                "result": (upgrade_clip_id, pil_to_tensor(preview_pil), clip_dir),
            }

        (
            project_name,
            parent_clip_id,
            link_type,
            parent_end_steps,
            parent_end_frames,
            bridge,
            video,
            audio_lat,
            merged_state,
        ) = _resolve_archive_lineage(clip_context, latent, project_name, parent_clip_id)
        edit = latent.get("minimax_edit_provenance")
        p1_target_hw = (
            (clip_context.get("pass1_target_hw") if isinstance(clip_context, dict) else None)
            or merged_state.get("minimax_pass1_target_hw")
        )
        if (
            isinstance(p1_target_hw, (list, tuple))
            and len(p1_target_hw) == 2
            and PASS1_VIDEO_KEY not in merged_state
            and int(p1_target_hw[0]) > 0
            and int(p1_target_hw[1]) > 0
            and (int(p1_target_hw[0]), int(p1_target_hw[1])) != (int(video.shape[3]), int(video.shape[4]))
        ):
            clean_p1_video = resize_video_latent(video, int(p1_target_hw[0]), int(p1_target_hw[1]))
            merged_state = dict(merged_state)
            merged_state[PASS1_VIDEO_KEY] = clean_p1_video.detach().cpu().contiguous()
            logger.info(
                "[Clip Bin Saver] Mode-2 truncated x0: derived clean converged low-res Pass-1 (%dx%d) alongside HD Pass-2 (%dx%d).",
                int(p1_target_hw[1]) * 16, int(p1_target_hw[0]) * 16,
                int(video.shape[4]) * 16, int(video.shape[3]) * 16,
            )

        images = _standardize_image_tensor(images)
        audio = _standardize_audio_dict(audio)
        if merged_state.get("minimax_import_tail_frames") is not None and images is not None:
            full = latent_steps_to_pixel_frames(video.shape[2])
            extra = int(merged_state.get("minimax_prefix_frames") or 0) + merged_state["minimax_import_tail_frames"]
            if extra and len(images) == full:
                # A plain VAE decode still includes both context regions.
                images, audio = crop_import_window(images, audio, merged_state, full)
                video_file_name = ""

        actual_shot = (shot_tag or "").strip()
        if actual_shot.startswith("Auto") or not actual_shot:
            idx = load_project_index(project_name)
            actual_shot = f"Shot {len(idx.get('clips', [])) + 1}"

        resolved_video_name = ""
        if video_file_name is not None:
            resolved_video_name = _extract_filename(video_file_name)
            if resolved_video_name:
                resolved_video_name = os.path.basename(resolved_video_name)

        if not eff_tp_mode and merged_state.get("minimax_two_pass_mode") in ("full_refine", "truncated_x0", "split_warmup"):
            eff_tp_mode = merged_state.get("minimax_two_pass_mode")
        meta_obj, clip_dir, preview_pil = save_clip_asset(
            video_tensor=video,
            audio_tensor=audio_lat,
            images=images,
            project_name=project_name,
            shot_tag=actual_shot,
            prompt=prompt if isinstance(prompt, str) else str(prompt),
            rating=rating,
            parent_clip_id=parent_clip_id if isinstance(parent_clip_id, str) else str(parent_clip_id),
            associated_video_path=resolved_video_name,
            raw_video_source=video_file_name,
            audio_dict=audio,
            save_video=save_video,
            continuation_state=merged_state,
            parent_end_steps=parent_end_steps,
            parent_end_frames=parent_end_frames,
            link_type=link_type,
            bridge_links=edit.rejoin if edit is not None else bridge,
            mask_original_clip_id=edit.source["clip_id"] if edit is not None and edit.source else None,
            two_pass_mode=eff_tp_mode,
        )

        preview_tensor = pil_to_tensor(preview_pil)
        ui_images = _build_saver_ui(clip_dir, meta_obj.clip_id)

        logger.info("[Clip Bin Saver] Stored clip '%s' in '%s' (%s frames | ⭐%s | tag: %s | video: '%s' | pass2: %s)",
                    meta_obj.clip_id, project_name, meta_obj.frames, meta_obj.rating, actual_shot, resolved_video_name, meta_obj.has_pass2)

        return {
            "ui": {"images": ui_images},
            "result": (meta_obj.clip_id, preview_tensor, clip_dir)
        }


def _extract_video_frame_tensor(video_path: str, frame_index: int) -> Optional[torch.Tensor]:
    """Best-effort single-frame PNG extraction via ffmpeg for mid-clip branch tail preview."""
    if not video_path or not os.path.isfile(video_path) or frame_index < 0:
        return None
    import io
    import shutil
    import subprocess
    from PIL import Image

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None
    try:
        cmd = [
            ffmpeg_bin,
            "-v", "error",
            "-i", video_path,
            "-vf", f"select=eq(n\\,{int(frame_index)})",
            "-frames:v", "1",
            "-f", "image2pipe",
            "-vcodec", "png",
            "-",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
        if res.returncode == 0 and res.stdout:
            pil_img = Image.open(io.BytesIO(res.stdout))
            return pil_to_tensor(pil_img)
    except Exception:
        return None
    return None


class MiniMaxClipBinPickerNode:
    """Visually browses, filters, and loads clips from the Clip Bin with instant tail-frame output."""

    @classmethod
    def INPUT_TYPES(cls):
        projects = list_projects()
        default_proj = projects[0] if projects else "Default_Project"
        return {
            "required": {
                "project_name": ("STRING", {
                    "default": default_proj,
                    "tooltip": "【选择项目库】要读取素材的项目文件夹名称（如 Default_Project）。可在 ComfyUI 运行控制台查看已存在的项目名称列表"
                }),
                "mode": ([
                    "Auto (首段全新 / 后续自动接力)",
                    "Force Initial (强制新建首段，无上下文)",
                    "Strict Chaining (必须接力指定或最新镜头)"
                ], {
                    "default": "Auto (首段全新 / 后续自动接力)",
                    "tooltip": "【运行工作模式】\n• Auto（强烈推荐）：若项目库为空自动作为首段全新生成；后续运行时全自动接续上一段，无需任何拔线或手动操作！\n• Force Initial：强制开辟首段，忽略库内所有历史素材。\n• Strict Chaining：严格接力模式，库内无镜头时直接报错提示"
                }),
                "filter_rating": ([
                    "All (1-5 ⭐)",
                    "⭐⭐⭐+ (3+ ⭐)",
                    "⭐⭐⭐⭐+ (4+ ⭐)",
                    "⭐⭐⭐⭐⭐ (5 ⭐)"
                ], {
                    "default": "All (1-5 ⭐)",
                    "tooltip": "【星级过滤器】只读取大于等于该评级的镜头（如过滤掉 1~3 星的测试废案，只接续 4 星或 5 星的满意镜头）"
                }),
                "clip_selection": ("STRING", {
                    "default": "latest",
                    "tooltip": "【镜头定位】\n• 填 'latest'（默认）：自动调取最新生成的优质镜头进行无缝接续\n• 填 'initial'（树根节点）：Auto 模式下全新生成，无历史上下文\n• 填 clip_id（如 clip_20260908...）：精确跳转或回溯到指定的历史镜头开启新分支\n• 填 shot 名称：按镜头标签名称匹配"
                }),
            },
            "optional": {
                "custom_clip_path": ("STRING", {
                    "default": "",
                    "tooltip": "【自定义物理路径覆盖】可选高级选项。填入媒体库内某个 Clip Bin 镜头文件夹的绝对路径可直接载入该镜头；指向非镜头目录（如 LoRA 文件夹）时会被忽略并回退到当前项目选择"
                }),
                "export_start_clip_id": ("STRING", {
                    "default": "",
                    "tooltip": "【导出起点镜头 ID】留空默认从根镜头导出到当前选中镜头；在树谱上点击某张卡片的“起点”即可仅导出该区间（或单段）"
                }),
                "branch_cut_frames": ("INT", {
                    "default": 0, "min": 0, "max": 1024, "step": 1,
                    "tooltip": "【下一段从哪接续（帧数）】默认 0 表示从片尾完整接力；大于 0 时按 H3 相位自动截断当前镜头并从该处开启新分支"
                }),
                "scene_cut_after_id": ("STRING", {
                    "default": "",
                    "tooltip": "【切镜前置镜头 ID】在保持全新首段（不继承上一段潜空间）的同时，将其标记为接在该镜头之后的切镜新场景，便于故事板排序与全片一键导出"
                }),
                "view_mode": ([
                    "Deck (卡片流)",
                    "Tree (关系树)"
                ], {
                    "default": "Deck (卡片流)",
                    "tooltip": "【界面展现模式】卡片横向滚动流 或 分支血缘拓扑树（亦可在节点界面顶部一键切换）"
                }),
                "export_replacement": ("STRING", {
                    "default": "",
                    "tooltip": "【导出路线】媒体库选择的双端重生成版本与汇合片段。",
                }),
                "bridge_selection": ("STRING", {
                    "default": "",
                    "tooltip": "双端重生成设置，由媒体库的片段详情填写。",
                }),
                "mask_locks": ("STRING", {"default": "", "tooltip": "由重绘卡片的锁前和锁后按钮设置。"}),
                "sampling_stage": (["two_pass", "pass1_only", "pass2_only"], {
                    "default": "two_pass",
                    "tooltip": "【采样阶段】two_pass=一采+二采高清；pass1_only=仅一采草稿；pass2_only=跳过一采，为当前选中草稿补跑二采高清（由媒体库左侧面板切换）。"
                }),
            }
        }

    RETURN_TYPES = ("LATENT", "IMAGE", "IMAGE", "STRING", "STRING", "STRING", "MINIMAX_CLIP_CONTEXT", "LATENT")
    RETURN_NAMES = ("latent", "tail_frame", "first_frame", "prompt", "clip_id", "lineage", "clip_context", "pass2_latent")
    FUNCTION = "pick_clip"
    CATEGORY = "MiniMaxH3/ClipBin"

    @classmethod
    def IS_CHANGED(
        cls,
        project_name: str = "Default_Project",
        mode: str = "Auto (首段全新 / 后续自动接力)",
        filter_rating: str = "All (1-5 ⭐)",
        clip_selection: str = "latest",
        custom_clip_path: str = "",
        export_start_clip_id: str = "",
        branch_cut_frames: int = 0,
        scene_cut_after_id: str = "",
        export_replacement: str = "",
        bridge_selection: str = "",
        **kwargs,
    ) -> str:
        p_name = (project_name or "Default_Project").strip()
        sig_parts = [
            p_name,
            str(mode or ""),
            str(filter_rating or ""),
            str(clip_selection or ""),
            str(custom_clip_path or ""),
            str(export_start_clip_id or ""),
            str(int(branch_cut_frames or 0)),
            str(scene_cut_after_id or ""),
            str(export_replacement or ""),
            str(bridge_selection or ""),
            str(kwargs.get("mask_locks") or ""),
            str(kwargs.get("sampling_stage") or "two_pass"),
        ]
        try:
            proj_dir = get_project_dir(p_name, ensure=False)
            sig_parts.append(os.path.normcase(os.path.abspath(proj_dir)))
            idx_path = os.path.join(proj_dir, ".bin_index.json")
            try:
                locks = parse_mask_locks(kwargs.get("mask_locks"))
            except ValueError:
                locks = {}
            neighbors = [locks.get(side) for side in ("left", "right") if locks.get(side)]
            for neighbor in neighbors:
                try:
                    folder = get_clip_dir(p_name, neighbor, ensure=False)
                except (OSError, ValueError):
                    sig_parts.append("invalid_neighbor")
                    locks = {}
                    break
                for filename in ("latent.safetensors", "pass2_latent.safetensors", "meta.json"):
                    try:
                        st = os.stat(os.path.join(folder, filename), follow_symlinks=False)
                        sig_parts.append(f"{neighbor}/{filename}:{st.st_mtime_ns}:{st.st_size}")
                    except OSError:
                        sig_parts.append(f"{neighbor}/{filename}:missing")
            selected = (clip_selection or "").strip()
            if ((kwargs.get("frames_requested") or mode == MASK_MODE) and selected.startswith("clip_")
                    and (locks or not kwargs.get("mask_locks"))
                    and not custom_clip_path and not bridge_selection and not scene_cut_after_id
                    and not export_replacement and os.path.isfile(idx_path)):
                clips = load_project_index(p_name).get("clips", [])
                by_id = {item["clip_id"]: item for item in clips}
                if selected in by_id:
                    for neighbor in neighbors:
                        sig_parts.append(json.dumps(by_id.get(neighbor), sort_keys=True))
                    folder = get_clip_dir(p_name, selected, ensure=False)
                    signature = []
                    with os.scandir(folder) as files:
                        for entry in files:
                            if entry.is_file(follow_symlinks=False):
                                stat = entry.stat(follow_symlinks=False)
                                signature.append((entry.name, stat.st_mtime_ns, stat.st_size))
                    seen = set()
                    while selected in by_id and selected not in seen:
                        seen.add(selected)
                        item = by_id[selected]
                        sig_parts.append(json.dumps(item, sort_keys=True))
                        selected = item.get("parent_clip_id")
                    return "|".join(sig_parts + [folder, str(sorted(signature))])
            custom_p = (custom_clip_path or "").strip().strip('"').strip("'")
            if os.path.isfile(idx_path):
                st = os.stat(idx_path)
                sig_parts.append(f"{st.st_mtime_ns}:{st.st_size}")
                try:
                    clips = load_project_index(p_name).get("clips", [])
                except Exception:
                    clips = []
                ref_ids = set()
                mode_s = str(mode or "")
                sel_s = (clip_selection or "").strip()
                if not mode_s.startswith("Force Initial") and sel_s.lower() != "initial" and not custom_p:
                    rating_s = str(filter_rating or "")
                    min_stars = 1
                    if rating_s.startswith("⭐⭐⭐⭐⭐"):
                        min_stars = 5
                    elif rating_s.startswith("⭐⭐⭐⭐"):
                        min_stars = 4
                    elif rating_s.startswith("⭐⭐⭐"):
                        min_stars = 3
                    filtered = [c for c in clips if c.get("rating", 3) >= min_stars] or clips
                    if sel_s.lower() in ("latest", "", "0", "auto", "default"):
                        if filtered and filtered[0].get("clip_id"):
                            ref_ids.add(str(filtered[0]["clip_id"]))
                    else:
                        matched = [c for c in clips if c.get("clip_id") == sel_s]
                        if not matched:
                            matched = [c for c in clips if sel_s in c.get("clip_id", "") or sel_s in c.get("shot_tag", "")]
                        if matched and matched[0].get("clip_id"):
                            ref_ids.add(str(matched[0]["clip_id"]))
                        else:
                            ref_ids.add(sel_s)
                for raw_ref in (scene_cut_after_id, export_start_clip_id):
                    ref_s = (raw_ref or "").strip()
                    if not ref_s:
                        continue
                    if ref_s.lower() in ("latest", "auto", "0", "default"):
                        if clips and clips[0].get("clip_id"):
                            ref_ids.add(str(clips[0]["clip_id"]))
                    else:
                        ref_ids.add(ref_s)
                exp_rep_s = (export_replacement or "").strip()
                if exp_rep_s:
                    if exp_rep_s.startswith("{"):
                        try:
                            rep_obj = json.loads(exp_rep_s)
                        except Exception:
                            rep_obj = None
                        if isinstance(rep_obj, dict):
                            for key in ("merge_clip_id", "replacement_clip_id"):
                                val = rep_obj.get(key)
                                if isinstance(val, str) and val.strip():
                                    ref_ids.add(val.strip())
                            rep_map = rep_obj.get("replacements")
                            if isinstance(rep_map, dict):
                                for k, v in rep_map.items():
                                    if isinstance(k, str) and k.strip():
                                        ref_ids.add(k.strip())
                                    if isinstance(v, str) and v.strip():
                                        ref_ids.add(v.strip())
                    elif exp_rep_s.lower() in ("latest", "auto", "0", "default"):
                        if clips and clips[0].get("clip_id"):
                            ref_ids.add(str(clips[0]["clip_id"]))
                    else:
                        ref_ids.add(exp_rep_s)
                bridge_s = (bridge_selection or "").strip()
                if bridge_s:
                    try:
                        bridge_obj = json.loads(bridge_s)
                    except Exception:
                        bridge_obj = None
                    if isinstance(bridge_obj, dict):
                        for key in ("left_clip_id", "rejoin_clip_id", "clip_id", "original_clip_id"):
                            val = bridge_obj.get(key)
                            if isinstance(val, str) and val.strip():
                                ref_ids.add(val.strip())
                for cid in sorted(ref_ids):
                    if cid and cid != "[INITIAL_GENERATION]":
                        sig_parts.append(_stat_clip_files_sig(p_name, cid))
            else:
                sig_parts.append("no_index")
                if os.path.isdir(proj_dir):
                    dir_entries = []
                    with os.scandir(proj_dir) as it:
                        for entry in it:
                            if entry.is_dir(follow_symlinks=False):
                                dir_entries.append((
                                    entry.name,
                                    _stat_path_sig(os.path.join(entry.path, "latent.safetensors")),
                                    _stat_path_sig(os.path.join(entry.path, "pass2_latent.safetensors")),
                                    _stat_path_sig(os.path.join(entry.path, "meta.json")),
                                ))
                    sig_parts.append(str(sorted(dir_entries)))
            if custom_p:
                if os.path.isdir(custom_p):
                    for fn in ("latent.safetensors", "pass2_latent.safetensors", "meta.json", "first_frame.png", "tail_frame.png"):
                        sig_parts.append(f"custom_dir:{fn}={_stat_path_sig(os.path.join(custom_p, fn))}")
                elif os.path.isfile(custom_p):
                    sig_parts.append(f"custom_file:{_stat_path_sig(custom_p)}")
                else:
                    sig_parts.append("custom:missing")
        except Exception:
            sig_parts.append("stat_err")
        return "|".join(sig_parts)


    def pick_clip(
        self,
        project_name: str = "Default_Project",
        mode: str = "Auto (首段全新 / 后续自动接力)",
        filter_rating: str = "All (1-5 ⭐)",
        clip_selection: str = "latest",
        custom_clip_path: str = "",
        export_start_clip_id: str = "",
        branch_cut_frames: int = 0,
        view_mode: str = "Deck (卡片流)",
        scene_cut_after_id: str = "",
        export_replacement: str = "",
        bridge_selection: str = "",
        sampling_stage: str = "two_pass",
        **kwargs
    ) -> Dict[str, Any]:
        p_name = (project_name or "Default_Project").strip()
        custom_p = (custom_clip_path or "").strip().strip('"').strip("'")
        eff_stage = str(sampling_stage or "two_pass").strip()
        if eff_stage not in ("two_pass", "pass1_only", "pass2_only"):
            eff_stage = "two_pass"

        bridge_req_preview = None
        if bridge_selection:
            import json as _json_check
            try:
                bridge_req_preview = _json_check.loads(bridge_selection)
            except Exception:
                bridge_req_preview = {}
            is_tail_connect = isinstance(bridge_req_preview, dict) and bridge_req_preview.get("mode") == "tail_connect"
            if is_tail_connect:
                if custom_p:
                    raise ValueError("Tail-context generation cannot be combined with a custom clip path.")
            elif custom_p or branch_cut_frames or scene_cut_after_id or mode.startswith("Force Initial"):
                raise ValueError("Two-sided regeneration needs the original predecessor selected with no custom cut.")
        # Only honor custom_clip_path when it is an actual Clip Bin clip folder inside the media library.
        # Any other existing directory (e.g. a stale path to a LoRA folder) used to be mistaken for a clip
        # and failed later with "Asset directory not found".
        custom_ok = False
        if custom_p and os.path.isdir(custom_p):
            candidate_clip = os.path.basename(custom_p)
            candidate_proj = os.path.basename(os.path.dirname(custom_p)) or p_name
            has_clip_files = all(
                os.path.isfile(os.path.join(custom_p, name))
                for name in ("latent.safetensors", "meta.json")
            )
            if has_clip_files:
                try:
                    library_dir = get_clip_dir(candidate_proj, candidate_clip, ensure=False)
                    custom_ok = (
                        os.path.normcase(os.path.realpath(library_dir))
                        == os.path.normcase(os.path.realpath(custom_p))
                    )
                except (ValueError, OSError):
                    custom_ok = False
            if not custom_ok:
                logger.warning(
                    "[Clip Bin Picker] Ignoring custom_clip_path '%s': not a Clip Bin clip folder inside the media library. Falling back to project '%s'.",
                    custom_p, p_name,
                )
        if custom_ok:
            p_name = os.path.basename(os.path.dirname(custom_p)) or p_name
            target_clip_id = os.path.basename(custom_p)
        else:
            idx = load_project_index(p_name)
            clips = idx.get("clips", [])

            # Explicit root selection must not resolve to the latest saved clip.
            selected_initial = (clip_selection or "").strip().lower() == "initial"
            if mode == MASK_MODE and (selected_initial or not clips):
                raise ValueError("遮罩重绘需要先选中一个已有镜头。")
            if selected_initial and mode.startswith("Strict Chaining"):
                raise ValueError("Strict Chaining requires a clip; choose Auto or Force Initial to generate a new root.")
            is_initial_mode = mode.startswith("Force Initial") or (
                mode.startswith("Auto") and (selected_initial or not clips)
            )

            if is_initial_mode:
                if eff_stage == "pass2_only":
                    raise ValueError("补跑二采需要先在媒体库中选中一个已有镜头。")
                initial_bridge_latent = None
                initial_bridge_requested = False
                if bridge_selection:
                    import json as _json
                    request = _json.loads(bridge_selection)
                    if request.get("mode") != "tail_connect":
                        raise ValueError("Two-sided regeneration needs an archived predecessor.")
                    if request.get("project") != p_name or request.get("left_clip_id"):
                        raise ValueError("Tail-context opening mode source changed. Re-select the tail target clip.")
                    bridge = load_tail_connect_context(p_name, None, request["rejoin_clip_id"], "")
                    initial_bridge_latent = {"minimax_bridge_context": bridge}
                    initial_bridge_requested = True
                cut_req = (scene_cut_after_id or "").strip()
                resolved_cut_parent = ""
                if cut_req and clips:
                    clip_ids = {c.get("clip_id", "") for c in clips}
                    if cut_req.lower() in ("latest", "auto", "0", "default"):
                        resolved_cut_parent = clips[0].get("clip_id", "")
                    elif cut_req in clip_ids:
                        resolved_cut_parent = cut_req
                if resolved_cut_parent:
                    logger.info(
                        "[Clip Bin Picker] Operating in Scene-Cut New Shot mode for project '%s' after '%s' (Zero latent context).",
                        p_name,
                        resolved_cut_parent,
                    )
                    import json as _json
                    cut_lineage = _json.dumps({
                        "project": p_name,
                        "start_clip_id": (export_start_clip_id or "").strip(),
                        "end_clip_id": resolved_cut_parent,
                    }, ensure_ascii=False)
                    card = create_placeholder_card(
                        "✂️ Scene Cut (New Shot)",
                        f"Project: {p_name} | Follows: {resolved_cut_parent}",
                    )
                    placeholder_tensor = pil_to_tensor(card)
                    initial_ctx = {
                        "project_name": p_name,
                        "clip_id": "[INITIAL_GENERATION]",
                        "scene_cut_parent_id": resolved_cut_parent,
                        "link_type": "scene_cut",
                        "prev_latent": None,
                        "lineage": cut_lineage,
                    }
                    if initial_bridge_requested:
                        initial_ctx["bridge_requested"] = True
                    return {
                        "ui": {"images": []},
                        "result": (initial_bridge_latent, placeholder_tensor, placeholder_tensor, "", "[INITIAL_GENERATION]", cut_lineage, initial_ctx, initial_bridge_latent),
                    }
                logger.info("[Clip Bin Picker] Operating in Initial Generation mode for project '%s' (Zero prior context).", p_name)
                card = create_placeholder_card("✨ Initial Clip Mode", f"Project: {p_name} | Ready for First Clip (No Context)")
                placeholder_tensor = pil_to_tensor(card)
                initial_ctx = {
                    "project_name": p_name,
                    "clip_id": "[INITIAL_GENERATION]",
                    "prev_latent": None,
                    "lineage": "",
                }
                if initial_bridge_requested:
                    initial_ctx["bridge_requested"] = True
                return {
                    "ui": {"images": []},
                    "result": (initial_bridge_latent, placeholder_tensor, placeholder_tensor, "", "[INITIAL_GENERATION]", "", initial_ctx, initial_bridge_latent)
                }

            if not clips:
                raise ValueError(f"MiniMaxClipBinPicker: No clips found in project '{p_name}'. "
                                 f"Switch mode to 'Auto' to generate the first clip.")

            # Parse star rating filter
            min_stars = 1
            if filter_rating.startswith("⭐⭐⭐⭐⭐"):
                min_stars = 5
            elif filter_rating.startswith("⭐⭐⭐⭐"):
                min_stars = 4
            elif filter_rating.startswith("⭐⭐⭐"):
                min_stars = 3

            filtered = [c for c in clips if c.get("rating", 3) >= min_stars]
            if not filtered:
                logger.warning("[Clip Bin Picker] No clips match rating >= %s in '%s', falling back to all clips.",
                               min_stars, p_name)
                filtered = clips

            stale_fallback = False
            sel = (clip_selection or "latest").strip()
            if sel.lower() in ("latest", "", "0", "auto", "default"):
                target_clip = filtered[0]
                target_clip_id = target_clip["clip_id"]
            else:
                # Substring / exact match
                matched = [c for c in clips if c.get("clip_id") == sel]
                if not matched:
                    matched = [c for c in clips if sel in c.get("clip_id", "") or sel in c.get("shot_tag", "")]
                if matched:
                    target_clip_id = matched[0]["clip_id"]
                elif os.path.isdir(get_clip_dir(p_name, sel, ensure=False)):
                    target_clip_id = sel
                elif mode.startswith("Auto"):
                    target_clip_id = filtered[0]["clip_id"]
                    stale_fallback = True
                    logger.warning(
                        "[Clip Bin Picker] Selected clip '%s' was not found in project '%s'; falling back to latest clip '%s' (ignoring stale branch_cut_frames).",
                        sel, p_name, target_clip_id,
                    )
                else:
                    raise ValueError(
                        f"[Clip Bin] Selected clip '{sel}' was not found in project '{p_name}'. "
                        f"Please select an existing clip in the Clip Bin."
                    )

        video, audio, tail_tensor, first_tensor, meta_dict = load_clip_asset(p_name, target_clip_id)
        delivered_video = video
        raw_p1_meta = meta_dict.get(PASS1_VIDEO_KEY)
        has_p2_meta = bool(meta_dict.get("has_pass2")) or (torch.is_tensor(raw_p1_meta) and raw_p1_meta.ndim == 5)
        p2_video = delivered_video if has_p2_meta else None
        p1_video = raw_p1_meta if (torch.is_tensor(raw_p1_meta) and raw_p1_meta.ndim == 5) else delivered_video
        original_steps = int(delivered_video.shape[2])

        parent_end_steps: Optional[int] = None
        parent_end_frames: Optional[int] = None
        req_cut = 0 if (eff_stage == "pass2_only" or stale_fallback) else int(branch_cut_frames or 0)
        if meta_dict.get("minimax_import_tail_frames") is not None and req_cut >= int(meta_dict["frames"]):
            req_cut = 0
        if req_cut > 0:
            start_step = int(meta_dict.get("minimax_video_start_step", 0))
            prefix_frames = int(meta_dict.get("minimax_prefix_frames") or 0)
            snapped = snap_branch_cut(
                int(delivered_video.shape[2]),
                req_cut,
                prefix_frames=prefix_frames,
                start_step=start_step,
            )
            if snapped is not None:
                cut_body_frames, cut_steps, cut_full_frames = snapped
                p1_video = p1_video[:, :, :cut_steps].contiguous()
                if p2_video is not None:
                    p2_video = p2_video[:, :, :cut_steps].contiguous()
                delivered_video = p2_video if p2_video is not None else p1_video
                if audio is not None:
                    raw_g_audio = meta_dict.get("minimax_global_audio_start_tick")
                    if raw_g_audio is not None:
                        g_origin_f = int(meta_dict.get("minimax_global_origin_frame", 0) or 0)
                        cut_audio_ticks = min(
                            int(audio.shape[-1]),
                            max(1, int(round((g_origin_f + cut_full_frames) * 40.0 / 24.0)) - int(raw_g_audio)),
                        )
                    else:
                        cut_audio_ticks = min(int(audio.shape[-1]), int(round(cut_full_frames * 40.0 / 24.0)))
                    if cut_audio_ticks > 0:
                        audio = audio[..., :cut_audio_ticks].contiguous()
                video_path = clip_video_path(get_clip_dir(p_name, target_clip_id), meta_dict.get("video_file"))
                if video_path and not kwargs.get("frames_requested"):
                    try:
                        extracted = _extract_video_frame_tensor(
                            str(video_path),
                            max(0, cut_body_frames - 1),
                        )
                        if extracted is not None:
                            tail_tensor = extracted
                    except Exception:
                        pass
                parent_end_steps = int(cut_steps)
                parent_end_frames = int(cut_full_frames)
                logger.info(
                    "[Clip Bin Picker] Mid-clip branch cut on '%s': body=%df -> full=%df (%d latent steps)",
                    target_clip_id,
                    cut_body_frames,
                    cut_full_frames,
                    cut_steps,
                )

        state_dict = decode_state(meta_dict, meta_dict)
        state_dict.pop(PASS1_VIDEO_KEY, None)
        if parent_end_steps is not None and int(parent_end_steps) < int(original_steps):
            state_dict.pop("minimax_tail_overshoot", None)
        clip_source_info = {
            "project": p_name, "clip_id": target_clip_id,
            "original_steps": original_steps, "video_file": meta_dict.get("video_file"),
            "import_tail": int(meta_dict.get("minimax_import_tail_frames") or 0),
            "edit_tail": max(
                0, latent_steps_to_pixel_frames(delivered_video.shape[2])
                - int(meta_dict.get("minimax_prefix_frames") or 0) - int(meta_dict["frames"]))
            if meta_dict.get("minimax_import_tail_frames") is not None else 0,
            "mask_locks": kwargs.get("mask_locks", ""),
            "prefix": int(meta_dict.get("minimax_prefix_frames") or 0),
            "parent_clip_id": meta_dict.get("parent_clip_id") or "",
            "link_type": meta_dict.get("link_type") or "continue",
            "parent_end_steps": meta_dict.get("parent_end_steps"),
            "parent_end_frames": meta_dict.get("parent_end_frames"),
            "has_pass2": bool(p2_video is not None),
        }

        def _make_out_latent(vid_t):
            lat = pack_av_latent(vid_t, audio)
            lat.update(state_dict)
            if meta_dict.get("minimax_import_tail_frames") is not None:
                lat["minimax_prefix_frames"] = int(meta_dict.get("minimax_prefix_frames") or 0)
                lat["minimax_import_tail_frames"] = clip_source_info["edit_tail"]
            lat["minimax_clip_source"] = dict(clip_source_info)
            return lat

        out_p1_latent = _make_out_latent(p1_video)
        out_p2_latent = _make_out_latent(delivered_video) if p2_video is not None else out_p1_latent
        if mode == MASK_MODE:
            out_latent = out_p2_latent
            out_latent["minimax_mask_requested"] = True
        else:
            out_latent = out_p1_latent
        video = delivered_video if mode == MASK_MODE else p1_video

        # Legacy Clip Bin backfill: if this continuation clip predates 4-point framing-matched sink anchors
        # or v2.2 spectral/photometric baseline persistence, walk parent_clip_id back to Segment 1.
        _cur_spec = out_latent.get(ROOT_SPECTRAL_BASELINE_KEY)
        _needs_spec_backfill = (
            not isinstance(_cur_spec, dict)
            or "hf5_rms_p14" not in _cur_spec
            or "rgb_p95_p14" not in _cur_spec
            or "y_p15_p14" not in _cur_spec
        )
        _cur_sinks = out_latent.get(SINK_ANCHORS_KEY)
        _needs_sink_backfill = (not _cur_sinks) or (len(_cur_sinks) < 4)
        if meta_dict.get("parent_clip_id") and (
            _needs_sink_backfill or _needs_spec_backfill
        ):
            try:
                proj_idx = load_project_index(p_name)
                by_id = {c["clip_id"]: c for c in proj_idx.get("clips", []) if c.get("clip_id")}
                chain = []
                seen = set()
                cur_id = target_clip_id
                while cur_id and cur_id not in seen and cur_id in by_id:
                    seen.add(cur_id)
                    node_meta = by_id[cur_id]
                    chain.append(node_meta)
                    if str(node_meta.get("link_type") or "continue") == "scene_cut":
                        break
                    cur_id = node_meta.get("parent_clip_id")
                chain.reverse()
                if len(chain) >= 2:
                    root_meta = chain[0]
                    root_v, _, _, _, root_m = load_clip_asset(p_name, root_meta["clip_id"])
                    root_start_step = int(root_m.get("minimax_video_start_step", 0))
                    if _needs_sink_backfill:
                        out_latent[SINK_ANCHORS_KEY] = extract_sink_anchors(
                            root_v,
                            max_anchors=4,
                            source_start_step=root_start_step,
                        )
                    if _needs_spec_backfill:
                        root_spec = extract_root_spectral_baseline(
                            root_v,
                            source_start_step=root_start_step,
                        )
                        if root_spec:
                            out_latent[ROOT_SPECTRAL_BASELINE_KEY] = root_spec
                    if int(out_latent.get("minimax_global_origin_frame", 0) or 0) <= 0:
                        origin_acc = 0
                        for idx_c in range(len(chain) - 1):
                            prev_c = chain[idx_c]
                            next_c = chain[idx_c + 1]
                            p_end = next_c.get("parent_end_frames")
                            p_full = int(p_end) if (p_end and int(p_end) > 0) else int(
                                prev_c.get("latent_frames") or prev_c.get("frames") or 124
                            )
                            next_ov = int(next_c.get("minimax_prefix_frames") or 39)
                            origin_acc += max(0, p_full - next_ov)
                        out_latent["minimax_global_origin_frame"] = origin_acc
            except Exception as exc:
                logger.debug("[Clip Bin Picker] Skipping legacy root anchor backfill: %s", exc)

        prompt_str = meta_dict.get("prompt", "")
        frames = meta_dict.get("frames", latent_steps_to_pixel_frames(video.shape[2]))
        logger.info("[Clip Bin Picker] Loaded clip '%s' (%s frames | ⭐%s | tag: '%s')",
                    target_clip_id, frames, meta_dict.get("rating", 3), meta_dict.get("shot_tag", ""))

        import json as _json
        lineage = {
            "project": p_name,
            "start_clip_id": (export_start_clip_id or "").strip(),
            "end_clip_id": target_clip_id,
        }
        if export_replacement:
            route = _json.loads(export_replacement)
            if route.get("project", p_name) == p_name:
                if "replacements" in route:
                    lineage["replacements"] = route["replacements"]
                elif route.get("merge_clip_id"):
                    lineage.update(merge_clip_id=route["merge_clip_id"], replacement_clip_id=route["replacement_clip_id"])
        lineage_payload = _json.dumps(lineage, ensure_ascii=False)
        ctx_prev_latent = out_p1_latent if eff_stage == "pass1_only" else out_p2_latent
        if eff_stage == "pass2_only" and mode != MASK_MODE:
            upg_parent_id = str(meta_dict.get("parent_clip_id") or "").strip()
            upg_link_type = str(meta_dict.get("link_type") or "continue").strip()
            out_latent["minimax_pass2_upgrade"] = {
                "project": p_name,
                "clip_id": target_clip_id,
                "parent_clip_id": upg_parent_id,
                "link_type": upg_link_type,
                "parent_end_steps": meta_dict.get("parent_end_steps"),
                "parent_end_frames": meta_dict.get("parent_end_frames"),
                "prefix_frames": int(meta_dict.get("minimax_prefix_frames") or 0),
                "prefix_audio_ticks": int(meta_dict.get("minimax_prefix_audio_ticks") or 0),
                "global_origin_frame": int(meta_dict.get("minimax_global_origin_frame") or 0),
                "global_audio_start_tick": meta_dict.get("minimax_global_audio_start_tick"),
                "bridge_rejoin_clip_id": str(meta_dict.get("bridge_rejoin_clip_id") or "").strip(),
                "bridge_rejoin_overlap_frames": int(meta_dict.get("bridge_rejoin_overlap_frames") or 0),
            }
            ctx_prev_latent = None
            if upg_parent_id and upg_link_type != "scene_cut":
                try:
                    pv, pa, _, _, pmeta = load_clip_asset(p_name, upg_parent_id, prefer_pass2=True)
                    pes = meta_dict.get("parent_end_steps")
                    if pes is not None and 0 < int(pes) <= int(pv.shape[2]):
                        pv = pv[:, :, :int(pes)].contiguous()
                    ctx_prev_latent = pack_av_latent(pv, pa)
                    ctx_prev_latent.update(decode_state(pmeta, pmeta))
                except Exception as exc:
                    logger.warning("[Clip Bin Picker] Could not load parent prev_latent for Pass-2 upgrade: %s", exc)
        clip_context = {
            "project_name": p_name,
            "clip_id": target_clip_id,
            "prev_latent": ctx_prev_latent,
            "lineage": lineage_payload,
        }
        if eff_stage == "pass2_only" and mode != MASK_MODE:
            clip_context["pass2_upgrade_clip_id"] = target_clip_id
            clip_context["pass2_upgrade_project"] = p_name
        if bridge_selection:
            request = _json.loads(bridge_selection)
            if request.get("mode") == "tail_connect":
                if request["project"] != p_name or request["left_clip_id"] != target_clip_id:
                    raise ValueError("Tail-context continuation source changed. Re-select the tail target clip.")
                bridge = load_tail_connect_context(
                    p_name,
                    out_p2_latent,
                    request["rejoin_clip_id"],
                    target_clip_id,
                    left_end_steps=parent_end_steps,
                    left_end_frames=parent_end_frames,
                )
            else:
                if request["project"] != p_name or request["left_clip_id"] != target_clip_id:
                    raise ValueError("Two-sided regeneration source changed. Reopen the original clip to set it again.")
                bridge = load_bridge_context(
                    p_name, out_p2_latent, request["original_clip_id"], request["rejoin_clip_id"], target_clip_id,
                )
            out_latent["minimax_bridge_context"] = bridge
            clip_context["bridge_requested"] = True
        if parent_end_steps is not None:
            clip_context["parent_end_steps"] = parent_end_steps
            clip_context["parent_end_frames"] = parent_end_frames

        return {
            "ui": {"images": []},
            "result": (out_latent, tail_tensor, first_tensor, prompt_str, target_clip_id, lineage_payload, clip_context, out_p2_latent)
        }




class MiniMaxClipBinTreePickerNode(MiniMaxClipBinPickerNode):
    """Visual Tree & DAG Lineage Graph Picker for MiniMax Clip Bin.
    
    Identical pipeline compatibility with MiniMaxClipBinPickerNode, but defaults to
    an interactive branching DAG tree view for exploring non-linear story branches.
    """

    RETURN_TYPES = ("LATENT", "IMAGE", "IMAGE", "STRING", "STRING", "STRING", "MINIMAX_CLIP_CONTEXT", "IMAGE", "LATENT")
    RETURN_NAMES = ("latent", "tail_frame", "first_frame", "prompt", "clip_id", "lineage", "clip_context", "video_frames", "pass2_latent")

    @classmethod
    def INPUT_TYPES(cls):
        types = super().INPUT_TYPES()
        import copy
        types = copy.deepcopy(types)
        types["required"]["mode"][0].append(MASK_MODE)
        types["hidden"] = {"frames_requested": "BOOLEAN"}
        for port in ("video_vae", "audio_vae"):
            types["optional"][port] = ("VAE", {"tooltip": "H3 VAE for video import (optional)"})
        types["optional"]["view_mode"] = ([
            "Tree (关系树)",
            "Deck (卡片流)"
        ], {
            "default": "Tree (关系树)",
            "tooltip": "【界面展现模式】分支血缘拓扑树 或 卡片横向滚动流（亦可在节点界面顶部一键切换）"
        })
        return types

    def pick_clip(self, *args, **kwargs):
        if kwargs.get("video_vae") is not None or kwargs.get("audio_vae") is not None:
            register_last_h3_vaes(kwargs.get("video_vae"), kwargs.get("audio_vae"))
        output = super().pick_clip(*args, **kwargs)
        result = output["result"]
        out_p2_latent = result[7]
        base_7 = result[:7]
        frames = None
        if kwargs.get("frames_requested"):
            latent = out_p2_latent if out_p2_latent is not None else result[0]
            source = (latent or {}).get("minimax_clip_source")
            if not source:
                raise ValueError("视频帧输出需要选中已有镜头。请检查是否有独立预览在读取 video_frames。")
            video, _ = _unpack_latent(latent)
            phase = int(latent.get("minimax_video_start_step", 0))
            bounds = latent_boundaries(source["original_steps"], phase)
            directory = get_clip_dir(source["project"], source["clip_id"], ensure=False)
            path = clip_video_path(directory, source["video_file"])
            frames = visible_frames(path, video, bounds[-1], source["prefix"], bounds[video.shape[2]],
                                    kwargs.get("video_vae"), decode_video_continuous, source["import_tail"])
            if video.shape[2] < source["original_steps"]:
                base_7 = (base_7[0], frames[-1:].clone(), *base_7[2:])
        output["result"] = (*base_7, frames, out_p2_latent)
        return output

    CATEGORY = "MiniMaxH3/ClipBin"


class MiniMaxSafeVAEDecodeNode:
    """Safe VAE Video Decoder that gracefully handles None in Initial Clip Mode.
    
    When samples is None (e.g. initial generation with zero prior context),
    it safely returns an empty IMAGE tensor instead of crashing with TypeError.
    When samples is present, it delegates to vae.decode() with full fidelity.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
            },
            "optional": {
                "samples": ("LATENT",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "MiniMaxH3/ClipBin"

    def decode(self, vae: Any, samples: Optional[Dict[str, Any]] = None) -> Tuple[torch.Tensor]:
        if samples is None:
            logger.info("[Safe VAE Decode] No previous video latent provided (Initial Clip Mode). Passing through empty.")
            return (torch.empty((0, 768, 1344, 3), dtype=torch.float32),)

        samples = _restore_edit(samples)
        v, _ = _unpack_latent(samples)
        if v is None:
            raw_s = samples.get("samples")
            if raw_s is None:
                return (torch.empty((0, 768, 1344, 3), dtype=torch.float32),)
            v = raw_s

        try:
            images = vae.decode(v)
            images = _standardize_image_tensor(images)
            return (images,)
        except Exception as e:
            raise RuntimeError(f"Video VAE decode failed for shape {getattr(v, 'shape', None)}") from e


class MiniMaxSafeVAEDecodeAudioNode:
    """Safe VAE Audio Decoder that gracefully handles None in Initial Clip Mode.
    
    When samples is None (e.g. initial generation with zero prior context),
    it safely returns an empty AUDIO dict instead of crashing with TypeError.
    When samples is present, it delegates to vae.decode() with full audio fidelity.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
            },
            "optional": {
                "samples": ("LATENT",),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "decode"
    CATEGORY = "MiniMaxH3/ClipBin"

    def decode(self, vae: Any, samples: Optional[Dict[str, Any]] = None) -> Tuple[Optional[Dict[str, Any]]]:
        if samples is None:
            logger.info("[Safe VAE Decode Audio] No previous audio latent provided (Initial Clip Mode). Passing through None.")
            return (None,)

        samples = _restore_edit(samples)
        _, a = _unpack_latent(samples)
        if a is None:
            # Check if samples itself is an audio latent or dictionary
            raw_s = samples.get("samples")
            if raw_s is not None and hasattr(raw_s, "ndim") and raw_s.ndim <= 4:
                a = raw_s
            else:
                logger.info("[Safe VAE Decode Audio] No audio stream found in latent. Passing through None.")
                return (None,)

        try:
            audio = vae.decode(a)
            if isinstance(audio, torch.Tensor):
                # ComfyUI VAE.decode returns [batch, samples, channels].
                # AUDIO consumers require [batch, channels, samples].
                audio = audio.movedim(-1, 1)
                std = torch.std(audio, dim=[1, 2], keepdim=True) * 5.0
                audio = audio / std.clamp_min(1.0)
                sr = samples.get("sample_rate", getattr(vae, "audio_sample_rate_output",
                                 getattr(vae, "audio_sample_rate", 32000)))
                audio = {"waveform": audio, "sample_rate": int(sr)}
            else:
                audio = _standardize_audio_dict(audio)
            return (audio,)
        except Exception as e:
            raise RuntimeError(f"Audio VAE decode failed for shape {getattr(a, 'shape', None)}") from e


class MiniMaxVideoChunkSlicerNode:
    """Intelligent frame & audio slicer for long video editing (>15s).

    Supports:
    1. Direct on-demand video file streaming (Lazy Chunk Decoding) - Zero RAM/VRAM explosion!
    2. Optional connected images Tensor (100% backward compatible).
    3. Built-in target resolution scaling and force_fps locking.
    4. Emits slice_context so downstream reassembler seamlessly replaces original frames.
    """
    @classmethod
    def INPUT_TYPES(cls):
        video_files = get_input_video_files()
        return {
            "required": {
                "video_file": (video_files,),
                "project_name": ("STRING", {"default": "Video_Edit_Project"}),
                "chunk_length": ("INT", {"default": 124, "min": 16, "max": 2048, "step": 1}),
                "chunk_index": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1}),
                "target_width": ("INT", {"default": 0, "min": 0, "max": 7680, "step": 8}),
                "target_height": ("INT", {"default": 0, "min": 0, "max": 4320, "step": 8}),
                "force_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.01}),
                "slice_mode": ([
                    "Auto Chunk Grid (网格切分)",
                    "Custom Range (自由区间)",
                    "Next Unedited (自动下一未编辑段)",
                ],),
                "custom_start_frame": ("INT", {"default": 0, "min": 0, "max": 999999, "step": 1}),
                "custom_end_frame": ("INT", {"default": 124, "min": 1, "max": 999999, "step": 1}),
                "auto_advance": ([
                    "None (手动控制)",
                    "Next Chunk (顺序下一段)",
                    "Next Unedited (跳至下一未编辑)",
                ], {"default": "None (手动控制)"}),
                "prev_ref_frames_count": ("INT", {"default": 16, "min": 1, "max": 128, "step": 1}),
                "first_chunk_ref_mode": ([
                    "Current Chunk First Frame (当前片段首帧)",
                    "Black / Zero Frame (全黑空帧)",
                ], {"default": "Current Chunk First Frame (当前片段首帧)"}),
            },
            "optional": {
                "images": ("IMAGE",),
                "audio": ("AUDIO",),
                "fps": ("FLOAT", {"forceInput": True}),
                "optional_first_frame_ref": ("IMAGE",),
                "optional_prev_chunk_result": ("IMAGE",),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        # Allow backward-compatibility with saved workflows that had shifted widget indices
        return True

    @classmethod
    def IS_CHANGED(
        cls,
        video_file: str = "",
        project_name: str = "Video_Edit_Project",
        chunk_length: int = 124,
        chunk_index: int = 0,
        target_width: int = 0,
        target_height: int = 0,
        force_fps: float = 24.0,
        slice_mode: str = "Auto Chunk Grid (网格切分)",
        custom_start_frame: int = 0,
        custom_end_frame: int = 124,
        auto_advance: Any = "None (手动控制)",
        prev_ref_frames_count: int = 16,
        first_chunk_ref_mode: str = "Current Chunk First Frame (当前片段首帧)",
        **kwargs,
    ) -> str:
        sig_parts = [
            str(video_file or ""),
            str(project_name or ""),
            str(chunk_length),
            str(chunk_index),
            str(target_width),
            str(target_height),
            str(force_fps),
            str(slice_mode or ""),
            str(custom_start_frame),
            str(custom_end_frame),
            str(auto_advance),
            str(prev_ref_frames_count),
            str(first_chunk_ref_mode or ""),
        ]
        try:
            resolved = resolve_video_path(video_file, allow_external=True) if video_file else ""
            if resolved:
                sig_parts.append(f"video={os.path.normcase(os.path.abspath(resolved))}:{_stat_path_sig(resolved)}")
            else:
                sig_parts.append("video:missing")
        except Exception:
            sig_parts.append("video:stat_err")
        sig_parts.append(f"timeline={_stat_timeline_state_sig(project_name)}")
        return "|".join(sig_parts)

    RETURN_TYPES = (
        "IMAGE",
        "AUDIO",
        "SLICE_CONTEXT",
        "VHS_VIDEOINFO",
        "IMAGE",
        "FLOAT",
        "INT",
        "STRING",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
    )
    RETURN_NAMES = (
        "chunk_images",
        "chunk_audio",
        "slice_context",
        "video_info",
        "timeline_preview",
        "fps",
        "frame_count",
        "slice_info",
        "prev_last_frame",
        "prev_ref_frames",
        "prev_edited_last_frame",
        "prev_orig_last_frame",
        "prev_edited_ref_frames",
        "prev_orig_ref_frames",
    )
    FUNCTION = "slice_chunk"
    CATEGORY = "MiniMaxH3/VideoEdit"

    def slice_chunk(
        self,
        video_file: str,
        project_name: str,
        chunk_length: int = 124,
        chunk_index: int = 0,
        target_width: int = 0,
        target_height: int = 0,
        force_fps: float = 24.0,
        slice_mode: str = "Auto Chunk Grid (网格切分)",
        custom_start_frame: int = 0,
        custom_end_frame: int = 124,
        auto_advance: Any = "None (手动控制)",
        prev_ref_frames_count: int = 16,
        first_chunk_ref_mode: str = "Current Chunk First Frame (当前片段首帧)",
        images: Optional[torch.Tensor] = None,
        audio: Optional[Dict[str, Any]] = None,
        fps: Optional[Any] = None,
        optional_first_frame_ref: Optional[torch.Tensor] = None,
        optional_prev_chunk_result: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        # Sanitize auto_advance (gracefully handle legacy workflows where 24 was stored)
        valid_modes = [
            "None (手动控制)",
            "Next Chunk (顺序下一段)",
            "Next Unedited (跳至下一未编辑)",
        ]
        if not isinstance(auto_advance, str) or auto_advance not in valid_modes:
            auto_advance = "None (手动控制)"

        try:
            prev_ref_frames_count = max(1, int(prev_ref_frames_count))
        except Exception:
            prev_ref_frames_count = 16

        valid_first_modes = [
            "Current Chunk First Frame (当前片段首帧)",
            "Black / Zero Frame (全黑空帧)",
        ]
        if not isinstance(first_chunk_ref_mode, str) or first_chunk_ref_mode not in valid_first_modes:
            first_chunk_ref_mode = "Current Chunk First Frame (当前片段首帧)"

        # Robust FPS resolution
        effective_fps = 24.0
        try:
            if fps is not None and str(fps).strip() != "" and float(fps) > 0:
                effective_fps = float(fps)
            elif force_fps is not None and float(force_fps) > 0:
                effective_fps = float(force_fps)
        except (ValueError, TypeError):
            try:
                effective_fps = float(force_fps) if force_fps else 24.0
            except Exception:
                effective_fps = 24.0
        (
            chunk_imgs,
            chunk_aud,
            ctx,
            info,
            prev_last_frame,
            prev_ref_frames,
            prev_edited_last_frame,
            prev_orig_last_frame,
            prev_edited_ref_frames,
            prev_orig_ref_frames,
        ) = slice_video_and_audio(
            project_name=project_name,
            video_file=video_file,
            images=images,
            audio=audio,
            fps=effective_fps,
            chunk_length=chunk_length,
            chunk_index=chunk_index,
            slice_mode=slice_mode,
            custom_start_frame=custom_start_frame,
            custom_end_frame=custom_end_frame,
            target_width=target_width,
            target_height=target_height,
            prev_ref_frames_count=prev_ref_frames_count,
            first_chunk_ref_mode=first_chunk_ref_mode,
            optional_first_frame_ref=optional_first_frame_ref,
            optional_prev_chunk_result=optional_prev_chunk_result,
            return_ref_frames=True,
        )
        ctx["auto_advance"] = auto_advance
        session = get_or_create_timeline_session(project_name)
        preview_card = render_timeline_indicator_image(
            session=session,
            active_chunk_idx=ctx["chunk_index"],
            active_start=ctx["start_frame"],
            active_end=ctx["end_frame"],
        )

        # Construct standard VHS_VIDEOINFO compatible dictionary for downstream nodes (e.g. VHS_VideoInfo)
        total_f = session.meta.get("total_frames", chunk_imgs.shape[0])
        src_w = session.meta.get("width", chunk_imgs.shape[2])
        src_h = session.meta.get("height", chunk_imgs.shape[1])
        src_fps = float(session.meta.get("fps", effective_fps))
        cur_f = int(chunk_imgs.shape[0])
        cur_w = int(chunk_imgs.shape[2])
        cur_h = int(chunk_imgs.shape[1])

        video_info = {
            "source_fps": src_fps,
            "source_frame_count": total_f,
            "source_duration": round(total_f / src_fps, 4) if src_fps > 0 else 0.0,
            "source_width": src_w,
            "source_height": src_h,
            "loaded_fps": float(effective_fps),
            "loaded_frame_count": cur_f,
            "loaded_duration": round(cur_f / effective_fps, 4) if effective_fps > 0 else 0.0,
            "loaded_width": cur_w,
            "loaded_height": cur_h,
        }

        return {
            "ui": {
                "timeline_state": [{
                    "role": "slicer",
                    "project_name": session.project_name,
                    "chunk_index": int(ctx["chunk_index"]),
                    "start_frame": int(ctx["start_frame"]),
                    "end_frame": int(ctx["end_frame"]),
                    "auto_advance": auto_advance,
                    "meta": copy.deepcopy(session.meta),
                }]
            },
            "result": (
                chunk_imgs,
                chunk_aud,
                ctx,
                video_info,
                preview_card,
                float(effective_fps),
                cur_f,
                info,
                prev_last_frame,
                prev_ref_frames,
                prev_edited_last_frame,
                prev_orig_last_frame,
                prev_edited_ref_frames,
                prev_orig_ref_frames,
            ),
        }


class MiniMaxVideoPatchReassemblerNode:
    """Seamless in-place video patch reassembler & timeline progress tracker.

    Takes generated/edited clip and automatically replaces original frames in master video.
    Detects unedited gaps, supports seam micro-blending, and exports assembled long video.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "edited_images": ("IMAGE",),
                "slice_context": ("SLICE_CONTEXT",),
                "seam_blend_frames": ("INT", {"default": 2, "min": 0, "max": 16, "step": 1}),
                "output_mode": ([
                    "Full Assembled Video (完整拼装长视频)",
                    "Current Patch Only (仅当前片段)",
                ],),
                "save_to_session": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "edited_audio": ("AUDIO",),
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "BOOLEAN", "STRING")
    RETURN_NAMES = ("output_images", "output_audio", "is_all_completed", "timeline_summary")
    FUNCTION = "reassemble_patch"
    CATEGORY = "MiniMaxH3/VideoEdit"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(
        cls,
        slice_context: Optional[Dict[str, Any]] = None,
        seam_blend_frames: int = 2,
        output_mode: str = "Full Assembled Video (完整拼装长视频)",
        save_to_session: bool = True,
        **kwargs,
    ):
        if save_to_session:
            return float("nan")
        project_name = (
            slice_context.get("project_name", "Video_Edit_Project")
            if isinstance(slice_context, dict)
            else "Video_Edit_Project"
        )
        return "|".join([
            str(output_mode or ""),
            str(int(seam_blend_frames or 0)),
            f"timeline={_stat_timeline_state_sig(project_name)}",
        ])

    def reassemble_patch(
        self,
        edited_images: torch.Tensor,
        slice_context: Dict[str, Any],
        seam_blend_frames: int = 2,
        output_mode: str = "Full Assembled Video (完整拼装长视频)",
        save_to_session: bool = True,
        edited_audio: Optional[Dict[str, Any]] = None,
    ):
        project_name = slice_context.get("project_name", "Video_Edit_Project")
        chunk_index = slice_context.get("chunk_index", 0)
        start_frame = slice_context.get("start_frame", 0)
        end_frame = slice_context.get("end_frame", edited_images.shape[0])

        session = get_or_create_timeline_session(project_name)

        if save_to_session:
            session.patch_chunk(
                chunk_index=chunk_index,
                start_frame=start_frame,
                end_frame=end_frame,
                edited_images=edited_images,
                edited_audio=edited_audio,
                seam_blend_frames=seam_blend_frames,
            )

        # Decide output
        if "Current Patch Only" in output_mode:
            out_imgs = edited_images
            if isinstance(edited_audio, dict) and "waveform" in edited_audio:
                raw_aud = edited_audio
            else:
                raw_aud = session.get_range_audio(start_frame, end_frame)
        else:
            # Output master assembled frames
            out_imgs = session.get_assembled_frames()
            raw_aud = session.get_assembled_audio()

        fps = float(session.meta.get("fps", 24.0))
        dur_samples = int(round(out_imgs.shape[0] / fps * 44100))
        out_aud = standardize_audio_dict(raw_aud, default_sr=44100, fallback_samples=dur_samples)

        is_all_done = bool(session.meta.get("is_fully_assembled", False))
        cov_pct = session.meta.get("coverage_ratio", 0.0) * 100
        total_frames = session.meta.get("total_frames", out_imgs.shape[0])
        fps = session.meta.get("fps", 24.0)
        gaps = session.meta.get("gaps", [])

        if is_all_done:
            status_text = (
                f"✅ [全部完成 100%] 项目 '{project_name}' 已完成全部 {total_frames} 帧 "
                f"({total_frames/fps:.2f}s) 替换组装，无任何遗漏！"
            )
        else:
            gap_desc = ", ".join(f"#{g['chunk_index']}({g['start_frame']}~{g['end_frame']}帧)" for g in gaps[:3])
            if len(gaps) > 3:
                gap_desc += f"...共{len(gaps)}处"
            status_text = (
                f"⚡ [拼装进度: {cov_pct:.1f}%] 项目 '{project_name}' 已成功回填 Chunk #{chunk_index}！"
                f"\n⚠️ 尚未完成/漏编辑分段: {gap_desc}"
            )

        return {
            "ui": {
                "timeline_state": [{
                    "role": "reassembler",
                    "project_name": session.project_name,
                    "saved": bool(save_to_session),
                    "chunk_index": int(chunk_index),
                    "start_frame": int(start_frame),
                    "end_frame": int(end_frame),
                    "meta": copy.deepcopy(session.meta),
                }]
            },
            "result": (out_imgs, out_aud, is_all_done, status_text),
        }


class MiniMaxLoopTakeSelectorNode:
    """Compare complete tail-connect takes before saving the last clip."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"video_vae": ("VAE",), "take_a": ("LATENT",), "take_b": ("LATENT",)},
            "optional": {"take_c": ("LATENT",), "take_d": ("LATENT",)},
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("selected_latent", "seam_report")
    FUNCTION = "select"
    CATEGORY = "MiniMaxH3/ClipBin"

    def select(self, video_vae, take_a, take_b, take_c=None, take_d=None):
        return select_loop_take(video_vae, [("A", take_a), ("B", take_b), ("C", take_c), ("D", take_d)])


class MiniMaxClipBinLineageDecodeNode:
    """All-in-one seamless Clip Bin exporter: auto-detects per-window overlaps,
    supports full lineage, sub-range, or single-clip export with automatic
    leading/trailing context Halo, and runs one continuous chunked Video + Audio VAE decode.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_vae": ("VAE",),
                "lineage": ("STRING", {
                    "forceInput": True,
                    "tooltip": "直接连接 MiniMaxClipBinTreePicker / Picker 的 lineage（或 clip_id）输出。全自动识别项目、起点与终点区间及每段真实重叠帧数。",
                }),
            },
            "optional": {
                "audio_vae": ("VAE", {"tooltip": "可选：MiniMax H3 Audio VAE。未连接时仅导出视频。"}),
                "use_context_halo": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "借用相邻镜头的上下文做连续解码。完整的同场景循环会使用首尾双向上下文。",
                }),
                "repair_loop_seam": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "自动对完整同场景闭环执行防劣化首尾平滑与 WSOLA 音频收尾（非闭环自动跳过）。",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "total_frames", "export_report")
    FUNCTION = "export_lineage"
    CATEGORY = "MiniMaxH3/ClipBin"

    @classmethod
    def IS_CHANGED(
        cls,
        video_vae=None,
        lineage: str = "",
        audio_vae=None,
        use_context_halo: bool = True,
        repair_loop_seam: bool = True,
        **kwargs,
    ) -> str:
        raw = (lineage or "").strip()
        halo_flag = f"{bool(use_context_halo)}|{bool(repair_loop_seam)}"
        if not raw or raw == "[INITIAL_GENERATION]":
            return f"{raw}|{halo_flag}"

        project_name = ""
        start_clip_id = ""
        end_clip_id = raw
        replacement_clip_id = ""
        merge_clip_id = ""
        merge_choices: Dict[str, str] = {}
        if raw.startswith("{"):
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    return f"{raw}|{halo_flag}|invalid_json"
                project_name = str(parsed.get("project", "") or "").strip()
                start_clip_id = str(parsed.get("start_clip_id", "") or "").strip()
                end_clip_id = str(parsed.get("end_clip_id", "") or "").strip()
                replacement_clip_id = str(parsed.get("replacement_clip_id") or "").strip()
                merge_clip_id = str(parsed.get("merge_clip_id") or "").strip()
                raw_choices = parsed.get("replacements", {})
                if isinstance(raw_choices, dict):
                    merge_choices = {
                        str(k).strip(): str(v).strip()
                        for k, v in raw_choices.items()
                        if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()
                    }
            except Exception:
                return f"{raw}|{halo_flag}|invalid_json"

        sig_parts = [raw, halo_flag]
        if not end_clip_id or end_clip_id == "[INITIAL_GENERATION]":
            return "|".join(sig_parts)

        try:
            resolved_project = project_name
            by_id: Dict[str, Any] = {}
            if resolved_project:
                cand_dir = get_project_dir(resolved_project, ensure=False)
                if os.path.isfile(os.path.join(cand_dir, ".bin_index.json")):
                    idx = load_project_index(resolved_project)
                    by_id = {c["clip_id"]: c for c in idx.get("clips", []) if c.get("clip_id")}
            if end_clip_id not in by_id:
                for cand_proj in list_projects():
                    if cand_proj == resolved_project:
                        continue
                    cand_dir = get_project_dir(cand_proj, ensure=False)
                    if not os.path.isfile(os.path.join(cand_dir, ".bin_index.json")):
                        continue
                    cand_idx = load_project_index(cand_proj)
                    cand_map = {c["clip_id"]: c for c in cand_idx.get("clips", []) if c.get("clip_id")}
                    if end_clip_id in cand_map:
                        resolved_project = cand_proj
                        by_id = cand_map
                        break

            if not resolved_project:
                return "|".join(sig_parts + ["unresolved_project"])

            proj_dir = get_project_dir(resolved_project, ensure=False)
            sig_parts.extend([
                resolved_project,
                os.path.normcase(os.path.abspath(proj_dir)),
                f"index={_stat_path_sig(os.path.join(proj_dir, '.bin_index.json'))}",
            ])

            clip_ids = set()
            cursor: Optional[str] = end_clip_id
            seen = set()
            while cursor and cursor not in seen and len(seen) < 128:
                seen.add(cursor)
                clip_ids.add(cursor)
                meta = by_id.get(cursor)
                if meta is None:
                    break
                if cursor in merge_choices:
                    parent = merge_choices[cursor]
                else:
                    parent = meta.get("parent_clip_id")
                cursor = parent if parent and parent in by_id else None

            for extra_cid in (start_clip_id, replacement_clip_id, merge_clip_id):
                if extra_cid and extra_cid != "[INITIAL_GENERATION]":
                    clip_ids.add(extra_cid)
            for k, v in merge_choices.items():
                clip_ids.add(k)
                clip_ids.add(v)
            if use_context_halo:
                for cid, meta in by_id.items():
                    if meta.get("parent_clip_id") == end_clip_id:
                        clip_ids.add(cid)

            for cid in sorted(clip_ids):
                sig_parts.append(_stat_clip_files_sig(resolved_project, cid))
        except Exception:
            sig_parts.append("stat_err")
        return "|".join(sig_parts)

    def export_lineage(
        self,
        video_vae: Any,
        lineage: str,
        audio_vae: Optional[Any] = None,
        use_context_halo: bool = True,
        audio_chunk_core_ticks: int = DEFAULT_AUDIO_CHUNK_CORE_TICKS,
        audio_chunk_halo_ticks: int = DEFAULT_AUDIO_CHUNK_HALO_TICKS,
        global_audio_normalize: bool = True,
        repair_loop_seam: bool = True,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], int, str]:
        project_name, start_clip_id, end_clip_id, replacement_clip_id, merge_clip_id, merge_choices = _parse_lineage_input(lineage)

        register_last_h3_vaes(video_vae, audio_vae)
        images, audio_out, info = decode_clip_bin_lineage_range(
            project_name=project_name,
            end_clip_id=end_clip_id,
            video_vae=video_vae,
            audio_vae=audio_vae,
            start_clip_id=start_clip_id,
            replacement_clip_id=replacement_clip_id,
            merge_clip_id=merge_clip_id,
            merge_choices=merge_choices,
            use_context_halo=bool(use_context_halo),
            repair_loop_seam=bool(repair_loop_seam),
            audio_chunk_core_ticks=int(audio_chunk_core_ticks),
            audio_chunk_halo_ticks=int(audio_chunk_halo_ticks),
            global_audio_normalize=bool(global_audio_normalize),
        )
        out_frames = int(info["output_frames"])
        halo_desc = (
            f"lead_crop={info['lead_crop_frames']}f, tail_halo={info['tail_halo_video_steps']}v/{info['tail_halo_audio_ticks']}a"
        )
        if info.get("closed_loop"):
            halo_desc += " | loop=corrected" if info["loop_video_repaired"] else " | loop=continuous"
        scene_count = int(info.get("scene_count", 1) or 1)
        cut_count = int(info.get("scene_cut_count", 0) or 0)
        scene_desc = f" across {scene_count} scene(s) ({cut_count} cut)" if cut_count > 0 else ""
        report = (
            f"Exported {info['window_count']} clip(s){scene_desc} [{info['project_name']}] -> "
            f"{out_frames} frames (~{out_frames / 24.0:.2f}s) | {halo_desc}"
        )
        logger.info("[Clip Bin Lineage Decode] %s", report)
        return (images, audio_out, out_frames, report)


def _parse_lineage_input(lineage: str) -> Tuple[str, str, str, str, str, Dict[str, str]]:
    """Parse a Clip Bin lineage JSON string or bare clip_id into its routing components."""
    import json as _json

    raw = (lineage or "").strip()
    if not raw or raw == "[INITIAL_GENERATION]":
        raise ValueError("MiniMaxClipBinLineageDecode: 请先在媒体库中选择一个已生成的镜头作为导出目标")

    project_name = ""
    start_clip_id = ""
    end_clip_id = raw
    replacement_clip_id = merge_clip_id = ""
    merge_choices: Dict[str, str] = {}
    if raw.startswith("{"):
        try:
            parsed = _json.loads(raw)
            project_name = str(parsed.get("project", "") or "").strip()
            start_clip_id = str(parsed.get("start_clip_id", "") or "").strip()
            end_clip_id = str(parsed.get("end_clip_id", "") or "").strip()
            replacement_clip_id = str(parsed.get("replacement_clip_id") or "").strip()
            merge_clip_id = str(parsed.get("merge_clip_id") or "").strip()
            merge_choices = parsed.get("replacements", {})
            if not isinstance(merge_choices, dict) or any(
                not shared or not isinstance(take, str) or not take for shared, take in merge_choices.items()
            ):
                raise ValueError("replacements must map rejoin clip IDs to take clip IDs")
        except Exception as exc:
            raise ValueError(f"Invalid lineage JSON: {exc}") from exc

    if not end_clip_id or end_clip_id == "[INITIAL_GENERATION]":
        raise ValueError("MiniMaxClipBinLineageDecode: 未找到有效的末端 clip_id")
    return project_name, start_clip_id, end_clip_id, replacement_clip_id, merge_clip_id, merge_choices


class MiniMaxClipBinLoopRefineDecodeNode:
    """Dedicated optional closed-loop exporter running 4-step dual-end latent seam refinement."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "MiniMax H3 模型（用于闭环首尾跨缝 4 步双端潜空间联合重绘）。"}),
                "positive": ("CONDITIONING", {"tooltip": "闭环双端重绘的正向条件（提示词/参考图）。"}),
                "video_vae": ("VAE", {"tooltip": "MiniMax H3 视频 VAE 模型。"}),
                "lineage": ("STRING", {
                    "forceInput": True,
                    "tooltip": "连接媒体库选择器或树谱节点的故事线路径输出。",
                }),
                "refine_strength": ("FLOAT", {
                    "default": 0.55,
                    "min": 0.20,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "双端跨缝重绘强度（常规精修 0.40~0.50，硬切旧片返修推荐 0.55~0.75）。不修改媒体库原文件。",
                }),
            },
            "optional": {
                "audio_vae": ("VAE", {"tooltip": "可选：MiniMax H3 音频 VAE。未连接时仅导出视频。"}),
                "repair_loop_seam": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "在双端重绘后自动执行防劣化接缝平滑与 WSOLA 音频收尾。",
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xffffffffffffffff,
                    "tooltip": "双端跨缝重绘随机种子。",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "total_frames", "export_report")
    FUNCTION = "export_refined_loop"
    CATEGORY = "MiniMaxH3/ClipBin"

    @classmethod
    def IS_CHANGED(
        cls,
        model=None,
        positive=None,
        video_vae=None,
        lineage: str = "",
        refine_strength: float = 0.55,
        audio_vae=None,
        repair_loop_seam: bool = True,
        seed: int = 0,
        **kwargs,
    ) -> str:
        base_sig = MiniMaxClipBinLineageDecodeNode.IS_CHANGED(
            video_vae=video_vae,
            lineage=lineage,
            audio_vae=audio_vae,
            use_context_halo=True,
            repair_loop_seam=repair_loop_seam,
        )
        return f"{base_sig}|ring|{float(refine_strength):.3f}|{int(seed)}"

    def export_refined_loop(
        self,
        model: Any,
        positive: Any,
        video_vae: Any,
        lineage: str,
        refine_strength: float = 0.55,
        audio_vae: Optional[Any] = None,
        repair_loop_seam: bool = True,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], int, str]:
        project_name, start_clip_id, end_clip_id, replacement_clip_id, merge_clip_id, merge_choices = _parse_lineage_input(lineage)

        register_last_h3_vaes(video_vae, audio_vae)
        images, audio_out, info = decode_clip_bin_lineage_range(
            project_name=project_name,
            end_clip_id=end_clip_id,
            video_vae=video_vae,
            audio_vae=audio_vae,
            start_clip_id=start_clip_id,
            replacement_clip_id=replacement_clip_id,
            merge_clip_id=merge_clip_id,
            merge_choices=merge_choices,
            use_context_halo=True,
            repair_loop_seam=bool(repair_loop_seam),
            ring_seam_model=model,
            ring_seam_positive=positive,
            ring_seam_denoise=float(refine_strength),
            ring_seam_steps=4,
            ring_seam_seed=int(seed),
        )
        out_frames = int(info["output_frames"])
        halo_desc = (
            f"lead_crop={info['lead_crop_frames']}f, tail_halo={info['tail_halo_video_steps']}v/{info['tail_halo_audio_ticks']}a"
        )
        if info.get("closed_loop"):
            halo_desc += " | loop=corrected" if info["loop_video_repaired"] else " | loop=continuous"
            if info.get("ring_seam_refined"):
                halo_desc += "+ring_refine"
        scene_count = int(info.get("scene_count", 1) or 1)
        cut_count = int(info.get("scene_cut_count", 0) or 0)
        scene_desc = f" across {scene_count} scene(s) ({cut_count} cut)" if cut_count > 0 else ""
        report = (
            f"Exported {info['window_count']} clip(s){scene_desc} [{info['project_name']}] -> "
            f"{out_frames} frames (~{out_frames / 24.0:.2f}s) | {halo_desc}"
        )
        logger.info("[Clip Bin Loop Refine Decode] %s", report)
        return (images, audio_out, out_frames, report)


class MiniMaxContextAVVAEDecodeNode:
    """Single-clip AV VAE decoder that merges the full previous clip latent (when provided)
    into one continuous chunked Video + Audio VAE decode pass and crops out only the new clip body.

    Eliminates opening-frame flicker, boundary blur, and loudness jumps during live continuation
    sampling without requiring separate VAEDecode, VAEDecodeAudio, and TrimPrefix nodes.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_vae": ("VAE",),
                "curr_latent": ("LATENT", {
                    "tooltip": "当前采样器输出的联合 AV Latent。",
                }),
            },
            "optional": {
                "audio_vae": ("VAE", {
                    "tooltip": "可选：MiniMax H3 Audio VAE。未连接时仅解码视频。",
                }),
                "prev_latent": ("LATENT", {
                    "tooltip": "可选：上一段的完整 Latent（接自媒体库选择器）。连接后自动将完整上一段拼在前面合并解码再精准裁切，最大化消除首段画质与音量劣化；首段无上文时自动直出。",
                }),
                "clip_context": ("MINIMAX_CLIP_CONTEXT", {
                    "tooltip": "可选：连接媒体库选择器的 clip_context 总线（与 prev_latent 二选一），自动读取上一段完整 Latent 参与合并无损解码。",
                }),
            },
            "hidden": {"graph": "PROMPT", "node_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT")
    RETURN_NAMES = ("images", "audio", "total_frames")
    FUNCTION = "decode_with_context"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def decode_with_context(
        self,
        video_vae: Any,
        curr_latent: Dict[str, Any],
        audio_vae: Optional[Any] = None,
        prev_latent: Optional[Dict[str, Any]] = None,
        clip_context: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], int]:
        if prev_latent is None and isinstance(clip_context, dict):
            prev_latent = clip_context.get("prev_latent")
        _check_edit_metadata(curr_latent, "curr_latent", kwargs.get("graph"), kwargs.get("node_id"), clip_context)
        curr_latent = _restore_edit(curr_latent)
        edit = curr_latent.get("minimax_edit_provenance")
        if (edit is not None and edit.source) or curr_latent is prev_latent:
            prev_latent = None
        prev_latent = _restore_edit(prev_latent)
        register_last_h3_vaes(video_vae, audio_vae)
        images, audio_out, info = decode_single_clip_with_context(
            video_vae=video_vae,
            curr_latent=curr_latent,
            audio_vae=audio_vae,
            prev_latent=prev_latent,
        )
        out_frames = int(info["output_frames"])
        logger.info(
            "[Context AV VAE Decode] used_prev_context=%s, decoded_steps=%d, lead_crop=%df -> output=%df (~%.2fs)",
            info["used_prev_context"],
            info["decoded_video_steps"],
            info["lead_crop_frames"],
            out_frames,
            out_frames / 24.0,
        )
        return (images, audio_out, out_frames)


if __package__:
    from .engine.video_import import ImportVideo
    from .pipeline.refresh_v2 import RefreshV2
    from .pipeline.one_take import history_scores, root_interior_framing_score, should_refresh
    from .pipeline.rolling_scene_anchor import resolve_branch_chain, select_rolling_scene_root
else:
    from engine.video_import import ImportVideo
    from pipeline.refresh_v2 import RefreshV2
    from pipeline.one_take import history_scores, root_interior_framing_score, should_refresh
    from pipeline.rolling_scene_anchor import resolve_branch_chain, select_rolling_scene_root

def _resolve_lineage_metadata_chain(
    project_name: str,
    lineage_raw: str,
    max_depth: int = 128,
) -> Tuple[str, str, Dict[str, Any], List[Dict[str, Any]], str]:
    """Resolve lineage metadata chain without loading safetensors tensors."""
    import json as _json

    raw = (lineage_raw or "").strip()
    if not raw or raw == "[INITIAL_GENERATION]":
        return (project_name or "").strip(), "", {}, [], ""

    parsed_proj = (project_name or "").strip()
    start_clip_id = ""
    end_clip_id = raw
    merge_choices: Dict[str, str] = {}
    merge_clip_id = ""
    replacement_clip_id = ""

    if raw.startswith("{"):
        try:
            parsed = _json.loads(raw)
        except Exception:
            return parsed_proj, "", {}, [], raw
        if not isinstance(parsed, dict):
            return parsed_proj, "", {}, [], raw
        parsed_proj = str(parsed.get("project") or parsed_proj or "").strip()
        start_clip_id = str(parsed.get("start_clip_id") or "").strip()
        end_clip_id = str(parsed.get("end_clip_id") or "").strip()
        merge_clip_id = str(parsed.get("merge_clip_id") or "").strip()
        replacement_clip_id = str(parsed.get("replacement_clip_id") or "").strip()
        raw_choices = parsed.get("replacements", {})
        if isinstance(raw_choices, dict):
            for k, v in raw_choices.items():
                if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                    merge_choices[k.strip()] = v.strip()

    if not end_clip_id or end_clip_id == "[INITIAL_GENERATION]":
        return parsed_proj, "", {}, [], ""

    if merge_clip_id and replacement_clip_id and merge_clip_id not in merge_choices:
        merge_choices[merge_clip_id] = replacement_clip_id

    resolved_project = parsed_proj
    by_id: Dict[str, Any] = {}
    if resolved_project:
        try:
            cand_dir = get_project_dir(resolved_project, ensure=False)
            if os.path.isfile(os.path.join(cand_dir, ".bin_index.json")):
                idx = load_project_index(resolved_project)
                by_id = {c["clip_id"]: c for c in idx.get("clips", []) if c.get("clip_id")}
        except Exception:
            by_id = {}

    if end_clip_id not in by_id:
        try:
            for cand_proj in list_projects():
                if cand_proj == resolved_project:
                    continue
                cand_dir = get_project_dir(cand_proj, ensure=False)
                if not os.path.isfile(os.path.join(cand_dir, ".bin_index.json")):
                    continue
                cand_idx = load_project_index(cand_proj)
                cand_map = {c["clip_id"]: c for c in cand_idx.get("clips", []) if c.get("clip_id")}
                if end_clip_id in cand_map:
                    resolved_project = cand_proj
                    by_id = cand_map
                    break
        except Exception:
            pass

    norm_payload: Dict[str, Any] = {
        "project": resolved_project,
        "start_clip_id": start_clip_id,
        "end_clip_id": end_clip_id,
    }
    if merge_choices:
        norm_payload["replacements"] = merge_choices
    normalized_json = _json.dumps(norm_payload, ensure_ascii=False)

    if end_clip_id not in by_id:
        return resolved_project, end_clip_id, by_id, [], normalized_json

    try:
        from .engine.clip_bin_manager import get_merge_parents
    except (ImportError, ValueError):
        from engine.clip_bin_manager import get_merge_parents

    valid_parents = get_merge_parents(by_id) if merge_choices else {}
    chain_metas: List[Dict[str, Any]] = []
    seen = set()
    cursor: Optional[str] = end_clip_id
    while cursor and cursor not in seen and len(chain_metas) < max_depth:
        seen.add(cursor)
        meta = by_id.get(cursor)
        if meta is None:
            break
        chain_metas.append(meta)
        if cursor in merge_choices and merge_choices[cursor] in valid_parents.get(cursor, ()):
            parent = merge_choices[cursor]
        else:
            parent = meta.get("parent_clip_id")
        cursor = parent if parent and parent in by_id else None

    chain_metas.reverse()
    if start_clip_id:
        for i, m in enumerate(chain_metas):
            if m.get("clip_id") == start_clip_id:
                chain_metas = chain_metas[i:]
                break
    return resolved_project, end_clip_id, by_id, chain_metas, normalized_json


class MiniMaxClipContextUnpackNode:
    """Unpacks MINIMAX_CLIP_CONTEXT and/or lineage JSON into native ComfyUI types for third-party nodes."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "clip_context": ("MINIMAX_CLIP_CONTEXT", {"tooltip": "Optional Clip Bin context bus from Tree Picker or Second Pass Prepare."}),
                "lineage": ("STRING", {"default": "", "forceInput": True, "tooltip": "Optional lineage JSON string (overrides clip_context lineage when connected)."}),
            },
        }

    RETURN_TYPES = ("LATENT", "STRING", "STRING", "STRING", "BOOLEAN", "BOOLEAN", "INT", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = (
        "prev_latent",
        "project_name",
        "clip_id",
        "two_pass_mode",
        "is_initial",
        "is_pass2_upgrade",
        "chain_count",
        "chain_clip_ids",
        "chain_video_paths",
        "chain_prompts",
        "lineage_json",
    )
    FUNCTION = "unpack"
    CATEGORY = "MiniMaxH3/ClipBin"

    @classmethod
    def IS_CHANGED(cls, clip_context=None, lineage=""):
        ctx = clip_context if isinstance(clip_context, dict) else {}
        ctx_proj = str(ctx.get("project_name") or "").strip()
        ctx_cid = str(ctx.get("clip_id") or "").strip()
        ctx_upg = str(ctx.get("pass2_upgrade_clip_id") or "").strip()
        ctx_tp = str(ctx.get("two_pass_mode") or "").strip()
        ctx_link = str(ctx.get("link_type") or "").strip()
        eff_lineage = str(lineage or "").strip() or str(ctx.get("lineage") or "").strip()
        proj, end_cid, _, _, norm_json = _resolve_lineage_metadata_chain(ctx_proj, eff_lineage)
        idx_sig = ""
        if proj:
            try:
                idx_sig = _stat_path_sig(os.path.join(get_project_dir(proj, ensure=False), ".bin_index.json"))
            except Exception:
                idx_sig = "err"
        return f"{ctx_proj}|{ctx_cid}|{ctx_upg}|{ctx_tp}|{ctx_link}|{end_cid}|{norm_json}|{idx_sig}"

    def unpack(self, clip_context=None, lineage=""):
        ctx = clip_context if isinstance(clip_context, dict) else {}
        has_ctx = isinstance(clip_context, dict) and bool(clip_context)
        prev_latent = ctx.get("prev_latent") if has_ctx else None
        ctx_proj = str(ctx.get("project_name") or "").strip()
        raw_ctx_cid = str(ctx.get("clip_id") or "").strip()
        upg_cid = str(ctx.get("pass2_upgrade_clip_id") or "").strip()
        upg_proj = str(ctx.get("pass2_upgrade_project") or "").strip()
        eff_lineage = str(lineage or "").strip() or str(ctx.get("lineage") or "").strip()

        resolved_proj, end_cid, by_id, chain_metas, lineage_json = _resolve_lineage_metadata_chain(
            upg_proj or ctx_proj,
            eff_lineage,
        )
        final_proj = resolved_proj or upg_proj or ctx_proj
        is_pass2_upgrade = bool(upg_cid)
        clip_id = upg_cid or (raw_ctx_cid if raw_ctx_cid and raw_ctx_cid != "[INITIAL_GENERATION]" else "") or end_cid or raw_ctx_cid
        if not has_ctx and end_cid:
            is_initial = False
        else:
            is_initial = (not is_pass2_upgrade) and (
                raw_ctx_cid in ("", "[INITIAL_GENERATION]")
                or ctx.get("link_type") == "scene_cut"
            )

        target_meta = by_id.get(clip_id) or by_id.get(end_cid) or (chain_metas[-1] if chain_metas else {})
        explicit_tp = str(ctx.get("two_pass_mode") or "").strip()
        if explicit_tp in ("full_refine", "truncated_x0", "split_warmup"):
            two_pass_mode = explicit_tp
        elif isinstance(target_meta, dict) and target_meta.get("two_pass_mode") in ("full_refine", "truncated_x0", "split_warmup"):
            two_pass_mode = str(target_meta["two_pass_mode"])
        elif isinstance(target_meta, dict) and target_meta.get("has_pass2"):
            two_pass_mode = "full_refine"
        else:
            two_pass_mode = "single_pass"

        chain_clip_ids = "\n".join(str(m.get("clip_id") or "") for m in chain_metas if m.get("clip_id"))
        video_paths: List[str] = []
        if final_proj:
            for m in chain_metas:
                mcid = str(m.get("clip_id") or "").strip()
                if not mcid:
                    continue
                try:
                    cdir = get_clip_dir(final_proj, mcid, ensure=False)
                    vpath = clip_video_path(cdir, m.get("video_file"))
                    if vpath and os.path.isfile(vpath):
                        video_paths.append(os.path.abspath(str(vpath)))
                except Exception:
                    continue
        chain_video_paths = "\n".join(video_paths)
        chain_prompts = "\n\n".join(p for p in (str(m.get("prompt") or "").strip() for m in chain_metas) if p)

        return (
            prev_latent,
            final_proj,
            clip_id,
            two_pass_mode,
            bool(is_initial),
            bool(is_pass2_upgrade),
            int(len(chain_metas)),
            chain_clip_ids,
            chain_video_paths,
            chain_prompts,
            lineage_json,
        )


NODE_CLASS_MAPPINGS = {
    "MiniMaxRefreshV2": RefreshV2,
    "MiniMaxClipBinImportVideo": ImportVideo,
    "MiniMaxDiskVideoStream": MiniMaxDiskVideoStreamNode,
    "MiniMaxPrefixCacheConfig": MiniMaxPrefixCacheConfigNode,
    "MiniMaxPrefixCacheApplier": MiniMaxPrefixCacheApplierNode,
    "MiniMaxH3LatentUpscaleLoader": MiniMaxH3LatentUpscaleLoaderNode,
    "MiniMaxSecondPassPrepare": MiniMaxSecondPassPrepareNode,
    "MiniMaxTrimPrefix": MiniMaxTrimPrefixLatentNode,
    "MiniMaxTrimPrefixLatent": MiniMaxTrimPrefixLatentNode,
    "MiniMaxLongVideoStitcher": MiniMaxLongVideoStitcherNode,
    "MiniMaxClipBinLineageDecode": MiniMaxClipBinLineageDecodeNode,
    "MiniMaxClipBinLoopRefineDecode": MiniMaxClipBinLoopRefineDecodeNode,
    "MiniMaxLoopTakeSelector": MiniMaxLoopTakeSelectorNode,
    "MiniMaxContextAVVAEDecode": MiniMaxContextAVVAEDecodeNode,
    "MiniMaxCacheMonitor": MiniMaxCacheMonitorNode,
    "MiniMaxSaveLatent": MiniMaxSaveLatentNode,
    "MiniMaxLoadLatent": MiniMaxLoadLatentNode,
    "MiniMaxClipBinSaver": MiniMaxClipBinSaverNode,
    "PrefixStreamClipBinSaver": MiniMaxClipBinSaverNode,
    "MiniMaxClipBinPicker": MiniMaxClipBinPickerNode,
    "PrefixStreamClipBinPicker": MiniMaxClipBinPickerNode,
    "MiniMaxClipBinTreePicker": MiniMaxClipBinTreePickerNode,
    "MiniMaxClipContextUnpack": MiniMaxClipContextUnpackNode,
    "MiniMaxSafeVAEDecode": MiniMaxSafeVAEDecodeNode,
    "MiniMaxSafeVAEDecodeAudio": MiniMaxSafeVAEDecodeAudioNode,
    "MiniMaxVideoChunkSlicer": MiniMaxVideoChunkSlicerNode,
    "MiniMaxVideoPatchReassembler": MiniMaxVideoPatchReassemblerNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxRefreshV2": "MiniMax H3 Refresh V2 (Experimental)",
    "MiniMaxDiskVideoStream": "MiniMax H3 Disk Video Stream",
    "MiniMaxPrefixCacheConfig": "MiniMax H3 Continuation Config",
    "MiniMaxPrefixCacheApplier": "MiniMax H3 Continuation Applier",
    "MiniMaxH3LatentUpscaleLoader": "MiniMax H3 Latent Upscale Loader (2D/3D)",
    "MiniMaxSecondPassPrepare": "MiniMax H3 Second Pass (Upscale & Refine)",
    "MiniMaxTrimPrefix": "MiniMax H3 Trim Prefix (AV Master, Zero Flicker)",
    "MiniMaxTrimPrefixLatent": "MiniMax H3 Trim Prefix Latent (AV Master)",
    "MiniMaxLongVideoStitcher": "MiniMax H3 Long Video Stitcher (AV Seamless)",
    "MiniMaxClipBinLineageDecode": "🎬 MiniMax H3 Clip Bin Lineage Decode",
    "MiniMaxClipBinLoopRefineDecode": "🎬 MiniMax H3 Loop Ring Refine Decode",
    "MiniMaxLoopTakeSelector": "MiniMax H3 Loop Take Selector",
    "MiniMaxContextAVVAEDecode": "🎬 MiniMax H3 Context AV VAE Decode",
    "MiniMaxCacheMonitor": "MiniMax H3 Cache Telemetry Monitor",
    "MiniMaxSaveLatent": "MiniMax H3 Save AV Latent (Standalone)",
    "MiniMaxLoadLatent": "MiniMax H3 Load AV Latent (Standalone)",
    "MiniMaxClipBinSaver": "MiniMax H3 Clip Bin Saver (Media Pool)",
    "PrefixStreamClipBinSaver": "MiniMax H3 Clip Bin Saver (PrefixStream)",
    "MiniMaxClipBinPicker": "MiniMax H3 Clip Bin Picker (Gallery Loader)",
    "PrefixStreamClipBinPicker": "MiniMax H3 Clip Bin Picker (PrefixStream)",
    "MiniMaxClipBinTreePicker": "MiniMax H3 Clip Bin Tree Picker (Lineage Graph)",
    "MiniMaxClipContextUnpack": "MiniMax H3 Context & Lineage Unpack",
    "MiniMaxSafeVAEDecode": "MiniMax H3 Safe VAE Decode (Video)",
    "MiniMaxSafeVAEDecodeAudio": "MiniMax H3 Safe VAE Decode (Audio)",
    "MiniMaxVideoChunkSlicer": "🎬 MiniMax Video Chunk Slicer",
    "MiniMaxVideoPatchReassembler": "🧩 MiniMax Video Patch Reassembler",
}


