"""Append decoded clips to disk and export without retaining the full IMAGE timeline."""

import copy
import json
import math
import os
import re
import shutil
import subprocess
import uuid

try:
    from ..engine.clip_bin_manager import (
        atomic_write_json, encode_images_to_mp4, get_project_dir, project_locked,
    )
    from ..engine.timeline_session_manager import get_ffmpeg_path
except ImportError:
    from engine.clip_bin_manager import (
        atomic_write_json, encode_images_to_mp4, get_project_dir, project_locked,
    )
    from engine.timeline_session_manager import get_ffmpeg_path
from .seam_protector import trim_images_and_audio


@project_locked
def append_disk_clip(project_name, stream_name, images, audio=None, trim_frames=0,
                     fps=24.0, export=False):
    """Use PCM intermediate audio to avoid adding AAC encoder delay at every join."""
    if not re.fullmatch(r"[\w-]+", stream_name):
        raise ValueError("Stream name must contain only letters, digits, underscores or hyphens")
    fps_val = float(fps)
    if not math.isfinite(fps_val) or fps_val <= 0.0:
        raise ValueError("fps must be a positive finite number")
    directory = os.path.join(get_project_dir(project_name), ".streams", stream_name)
    if os.path.normcase(os.path.realpath(directory)) != os.path.normcase(os.path.abspath(directory)):
        raise ValueError("Linked stream directories are not supported")
    os.makedirs(directory, exist_ok=True)
    manifest_path = os.path.join(directory, "manifest.json")
    prev_manifest_exists = os.path.isfile(manifest_path)
    state = {"version": 1, "clips": [], "total_frames": 0}
    if prev_manifest_exists:
        with open(manifest_path, encoding="utf-8") as source:
            state = json.load(source)
    prev_state = copy.deepcopy(state)
    created_segment = None
    output_path = ""
    concat_path = None
    temp_output = None
    manifest_committed = False
    try:
        if images is not None:
            if images.ndim != 4:
                raise ValueError("Disk streams require 4D IMAGE tensor [T, H, W, C]")
            images, audio = trim_images_and_audio(images, audio, trim_frames, fps_val)
            if images.shape[0] == 0:
                raise ValueError("No frames remain after trimming")
            # The encoder uses even RGB dimensions and a single audio batch.
            if images.shape[-1] not in (3, 4) or any(n % 2 for n in images.shape[1:3]):
                raise ValueError("Disk streams require RGB/RGBA images with even height and width")
            if audio is not None and (audio["waveform"].ndim != 3 or audio["waveform"].shape[0] != 1):
                raise ValueError("Disk streams require audio shape [1, channels, samples]")
            geometry = {"fps": fps_val, "height": images.shape[1], "width": images.shape[2],
                        "sample_rate": int(audio["sample_rate"]) if audio else None,
                        "channels": audio["waveform"].shape[1] if audio else None}
            if state["clips"] and state["geometry"] != geometry:
                raise ValueError("Stream resolution, fps, sample rate and channels must remain consistent")
            filename = f"segment_{uuid.uuid4().hex}.mkv"
            path = os.path.join(directory, filename)
            created_segment = path
            if not encode_images_to_mp4(images, path, fps_val, audio):
                raise RuntimeError("Segment encoding failed; stream manifest was not changed")
            state["geometry"] = geometry
            state["clips"].append({"file": filename, "frames": int(images.shape[0])})
            state["total_frames"] += int(images.shape[0])

        if export:
            if not state["clips"]:
                raise ValueError("Cannot export an empty stream")
            ffmpeg = shutil.which("ffmpeg") or get_ffmpeg_path()
            if not ffmpeg:
                raise RuntimeError("ffmpeg executable is required for disk stream export")
            # Run concat with cwd=directory and relative filenames so special
            # characters such as '#' in directory paths are not parsed as URI fragments.
            concat_name = f"concat_{uuid.uuid4().hex}.txt"
            concat_path = os.path.join(directory, concat_name)
            temp_name = f"export_{uuid.uuid4().hex}.mp4"
            temp_output = os.path.join(directory, temp_name)
            with open(concat_path, "w", encoding="utf-8") as target:
                for clip in state["clips"]:
                    if not re.fullmatch(r"segment_[0-9a-f]{32}\.mkv", clip["file"]):
                        raise ValueError("Invalid segment filename in stream manifest")
                    target.write(f"file '{clip['file']}'\n")
                    target.write(f"duration {clip['frames'] / state['geometry']['fps']:.12f}\n")
            command = [ffmpeg, "-v", "error", "-f", "concat", "-safe", "1", "-i", concat_name,
                       "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", temp_name]
            subprocess.run(command, check=True, capture_output=True, timeout=3600, cwd=directory)
            if os.path.exists(concat_path):
                try:
                    os.remove(concat_path)
                except OSError:
                    pass
                concat_path = None
            output_path = os.path.join(directory, "video.mp4")

        # Commit manifest before replacing video.mp4 so a manifest write failure never
        # overwrites the previously exported video.mp4 with unindexed frames.
        if images is not None:
            atomic_write_json(manifest_path, state)
            manifest_committed = True
        if export and temp_output is not None:
            os.replace(temp_output, output_path)
            temp_output = None
    except BaseException:
        if manifest_committed:
            try:
                if prev_manifest_exists:
                    atomic_write_json(manifest_path, prev_state)
                elif os.path.exists(manifest_path):
                    os.remove(manifest_path)
            except OSError:
                pass
        if created_segment and os.path.exists(created_segment):
            try:
                os.remove(created_segment)
            except OSError:
                pass
        raise
    finally:
        for cleanup_path in (temp_output, concat_path):
            if cleanup_path and os.path.exists(cleanup_path):
                try:
                    os.remove(cleanup_path)
                except OSError:
                    pass
    return manifest_path, output_path, state["total_frames"]


class MiniMaxDiskVideoStreamNode:
    """Disk-backed hard-cut assembly; use the IMAGE stitcher for seam effects."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "project_name": ("STRING", {"default": "Default_Project"}),
            "stream_name": ("STRING", {"default": "long_video"}),
            "trim_frames": ("INT", {"default": 0, "min": 0, "max": 192}),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0}),
            "export": ("BOOLEAN", {"default": False}),
        }, "optional": {"images": ("IMAGE",), "audio": ("AUDIO",), "session": ("MINIMAX_SESSION",)}}

    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("manifest_path", "video_path", "total_frames")
    FUNCTION = "append"
    CATEGORY = "MiniMaxH3/PrefixStream"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def append(self, project_name, stream_name, trim_frames=0, fps=24.0, export=False,
               images=None, audio=None, session=None):
        if trim_frames == 0 and session is not None:
            trim_frames = session.last_rolling_frames
        return append_disk_clip(project_name, stream_name, images, audio, trim_frames, fps, export)
