"""Engine for MiniMax H3 Video Timeline & Patch Reassembly Session Management.

Provides:
- Project-isolated session state tracking for long video editing (>15s).
- Direct on-demand video file streaming (Lazy Chunk Decoding) via FFmpeg.
- Zero-drift integer frame slicing and sample-accurate audio locking.
- In-place video patch replacement with optional cosine seam micro-blending.
- Gap and coverage analysis to highlight missing/unedited chunks.
- CPU/Disk streaming storage to prevent VRAM explosion during long video assembly.
"""

import os
import copy
import json
import time
import math
import uuid
import shutil
import hashlib
import logging
import tempfile
import threading
import subprocess
from collections import OrderedDict
from .video_path_security import VIDEO_EXTENSIONS, validate_video_path
from typing import Dict, Any, List, Optional, Tuple, Union

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from safetensors import safe_open
    from safetensors.torch import load_file as st_load, save_file as st_save
except ImportError:
    safe_open = None
    st_load = None
    st_save = None

from .clip_bin_manager import (
    get_project_dir,
    project_locked,
    atomic_write_json,
    pil_to_tensor,
)
from .clip_bin_storage import get_bin_root

logger = logging.getLogger("minimax_timeline")

# In-memory LRU session cache for fast interactive ComfyUI execution
_SESSION_CACHE: Dict[str, "TimelineSession"] = {}
_SESSION_CACHE_LOCK = threading.RLock()
_SESSION_CACHE_ROOT: Optional[str] = None
_VIDEO_PROBE_CACHE: Dict[str, Dict[str, Any]] = {}

PATCH_CACHE_MAX_ENTRIES = 4
PATCH_CACHE_MAX_BYTES = 128 * 1024 * 1024


def _detach_compact_tensor(t: torch.Tensor) -> torch.Tensor:
    """Returns a contiguous CPU tensor that does not retain an oversized parent storage."""
    out = t.detach().cpu().contiguous()
    if out.untyped_storage().nbytes() > out.numel() * out.element_size():
        out = out.clone()
    return out


def _compute_tensor_signature(images: torch.Tensor, fps: float) -> str:
    """Computes an exact full-byte content digest across all frames and metadata."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{tuple(images.shape)}|{images.dtype}|{round(float(fps), 3)}".encode("utf-8"))
    if images.numel() > 0:
        t = images.detach()
        if t.ndim >= 1:
            for start in range(0, int(t.shape[0]), 16):
                chunk = t[start:start + 16].to(device="cpu", dtype=torch.float32).contiguous()
                h.update(memoryview(chunk.numpy()).cast("B"))
        else:
            sample = t.to(device="cpu", dtype=torch.float32).contiguous()
            h.update(memoryview(sample.numpy()).cast("B"))
    return h.hexdigest()


def _compute_audio_signature(audio: Optional[Dict[str, Any]]) -> str:
    """Computes an exact full-byte digest for base audio input."""
    if audio is None or not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        return "none"
    norm = standardize_audio_dict(audio)
    w = norm["waveform"].detach()
    sr = int(norm["sample_rate"])
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{tuple(w.shape)}|{sr}".encode("utf-8"))
    if w.numel() > 0:
        step = 262144
        for start in range(0, int(w.shape[-1]), step):
            seg = w[..., start:start + step].to(device="cpu", dtype=torch.float32).contiguous()
            h.update(memoryview(seg.numpy()).cast("B"))
    return h.hexdigest()


def _atomic_save_safetensors(tensors: Dict[str, torch.Tensor], target_path: str) -> None:
    """Atomically writes contiguous CPU tensors to a safetensors file."""
    if st_save is None:
        raise RuntimeError("safetensors is required to persist timeline patches")
    parent = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(parent, exist_ok=True)
    clean_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    tmp_path = os.path.join(parent, f".tmp_{uuid.uuid4().hex}.safetensors")
    try:
        st_save(clean_tensors, tmp_path)
        os.replace(tmp_path, target_path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise



def get_ffmpeg_path() -> Optional[str]:
    """Finds ffmpeg executable from PATH or common ComfyUI install locations."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    for cand in [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"f:\ComfyUI-aki-v3\ComfyUI\ffmpeg.exe",
        r"f:\ComfyUI-aki-v3\ffmpeg\bin\ffmpeg.exe",
        r"f:\ComfyUI-aki-v3\python_embeded\ffmpeg.exe",
    ]:
        if os.path.isfile(cand):
            return cand
    return None


def get_ffprobe_path() -> Optional[str]:
    """Finds ffprobe executable from PATH or common ComfyUI install locations."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        return ffprobe
    for cand in [
        r"C:\ffmpeg\bin\ffprobe.exe",
        r"f:\ComfyUI-aki-v3\ComfyUI\ffprobe.exe",
        r"f:\ComfyUI-aki-v3\ffmpeg\bin\ffprobe.exe",
        r"f:\ComfyUI-aki-v3\python_embeded\ffprobe.exe",
    ]:
        if os.path.isfile(cand):
            return cand
    return None


def get_input_video_files() -> List[str]:
    """Scans and returns all video files in ComfyUI input directory."""
    files = []
    try:
        import folder_paths
        input_dir = folder_paths.get_input_directory()
        if os.path.isdir(input_dir):
            for root, _, filenames in os.walk(input_dir):
                for fn in filenames:
                    if any(fn.lower().endswith(ext) for ext in VIDEO_EXTENSIONS):
                        rel = os.path.relpath(os.path.join(root, fn), input_dir)
                        files.append(rel.replace("\\", "/"))
    except Exception:
        pass
    return sorted(files) if files else ["none"]


def resolve_video_path(video_name_or_path: str, *, allow_external: bool = False) -> str:
    """Resolve an existing video; external paths require explicit local-node opt-in."""
    if not video_name_or_path or video_name_or_path == "none":
        return ""
    if allow_external:
        target = os.path.realpath(video_name_or_path)
        if target.lower().endswith(VIDEO_EXTENSIONS) and os.path.isfile(target):
            return target
    try:
        import folder_paths
        input_dir = folder_paths.get_input_directory()
        candidates = [video_name_or_path] if os.path.isabs(video_name_or_path) else [
            os.path.join(input_dir, video_name_or_path), video_name_or_path,
        ]
        for candidate in candidates:
            try:
                if allow_external:
                    target = os.path.realpath(candidate)
                    if not target.lower().endswith(VIDEO_EXTENSIONS):
                        continue
                else:
                    target = validate_video_path(candidate)
            except (ValueError, OSError):
                continue
            if os.path.isfile(target):
                return target
    except (ImportError, AttributeError, OSError, ValueError):
        return ""
    return ""


def probe_video_info(video_path: str) -> Dict[str, Any]:
    """Probes resolution, duration, fps, and total frames using ffprobe."""
    if not video_path or not os.path.isfile(video_path):
        return {"width": 0, "height": 0, "fps": 24.0, "total_frames": 0, "duration": 0.0, "has_audio": False}

    mtime = os.path.getmtime(video_path)
    cache_key = f"{video_path}:{mtime}"
    if cache_key in _VIDEO_PROBE_CACHE:
        return _VIDEO_PROBE_CACHE[cache_key]

    ffprobe = get_ffprobe_path()
    info = {"width": 0, "height": 0, "fps": 24.0, "total_frames": 0, "duration": 0.0, "has_audio": False}
    if ffprobe:
        try:
            cmd = [
                ffprobe, "-v", "error",
                "-show_streams",
                "-show_format",
                "-of", "json",
                video_path
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace", check=True, timeout=30)
            data = json.loads(res.stdout)
            streams = data.get("streams", [])
            for s in streams:
                if s.get("codec_type") == "video" and info["width"] == 0:
                    info["width"] = int(s.get("width", 0))
                    info["height"] = int(s.get("height", 0))
                    r_fps = s.get("r_frame_rate", "24/1")
                    try:
                        num, den = map(float, r_fps.split("/"))
                        info["fps"] = num / den if den != 0 else 24.0
                    except Exception:
                        info["fps"] = 24.0
                    if "nb_frames" in s and s["nb_frames"].isdigit():
                        info["total_frames"] = int(s["nb_frames"])
                    if "duration" in s:
                        try:
                            info["duration"] = float(s["duration"])
                        except Exception:
                            pass
                elif s.get("codec_type") == "audio":
                    info["has_audio"] = True
            if "format" in data and "duration" in data["format"]:
                try:
                    fmt_dur = float(data["format"]["duration"])
                    if fmt_dur > 0 and info["duration"] == 0:
                        info["duration"] = fmt_dur
                except Exception:
                    pass
            if info["total_frames"] == 0 and info["duration"] > 0 and info["fps"] > 0:
                info["total_frames"] = int(round(info["duration"] * info["fps"]))
        except Exception as e:
            logger.warning("[Timeline] ffprobe failed for %s: %s", video_path, e)

    if info["width"] > 0 or info["total_frames"] > 0:
        if len(_VIDEO_PROBE_CACHE) >= 256:
            _VIDEO_PROBE_CACHE.pop(next(iter(_VIDEO_PROBE_CACHE)), None)
        _VIDEO_PROBE_CACHE[cache_key] = info
    return info


def extract_video_chunk_ffmpeg(
    video_path: str,
    start_frame: int,
    chunk_length: int,
    force_fps: float = 24.0,
    target_width: int = 0,
    target_height: int = 0,
    as_uint8: bool = False,
) -> torch.Tensor:
    """Extracts on-demand chunk frames directly from video file via FFmpeg without loading full video into RAM."""
    ffmpeg = get_ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("ffmpeg executable not found in PATH or environment")

    probe = probe_video_info(video_path)
    src_w = probe.get("width", 1920) or 1920
    src_h = probe.get("height", 1080) or 1080

    out_w = target_width if target_width > 0 else src_w
    out_h = target_height if target_height > 0 else src_h
    # Even dimensions
    out_w = (out_w // 2) * 2
    out_h = (out_h // 2) * 2

    start_sec = max(0.0, start_frame / float(force_fps))
    vf_filters = [f"fps={force_fps}"]
    if target_width > 0 or target_height > 0:
        vf_filters.append(f"scale={out_w}:{out_h}:flags=bicubic")
    else:
        vf_filters.append("scale=trunc(iw/2)*2:trunc(ih/2)*2")

    cmd = [
        ffmpeg, "-v", "error",
        "-ss", f"{start_sec:.4f}",
        "-i", video_path,
        "-vf", ",".join(vf_filters),
        "-vframes", str(chunk_length),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "pipe:1"
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        raw_bytes, stderr_bytes = proc.communicate(timeout=300)
    except BaseException:
        proc.kill()
        proc.wait()
        raise

    if proc.returncode != 0 and len(raw_bytes) == 0:
        err_msg = stderr_bytes.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg video chunk extraction failed: {err_msg}")

    frame_size = out_w * out_h * 3
    num_frames = len(raw_bytes) // frame_size
    if num_frames == 0:
        if as_uint8:
            return torch.zeros((1, out_h, out_w, 3), dtype=torch.uint8)
        return torch.zeros((1, out_h, out_w, 3), dtype=torch.float32)

    arr = np.frombuffer(raw_bytes[:num_frames * frame_size], dtype=np.uint8).copy()
    arr = arr.reshape((num_frames, out_h, out_w, 3))
    if as_uint8:
        return torch.from_numpy(arr)
    tensor = torch.from_numpy(arr).float() / 255.0
    return tensor


def standardize_audio_dict(
    audio: Any,
    default_sr: int = 44100,
    fallback_samples: int = 0,
) -> Dict[str, Any]:
    """Ensures audio is in standard ComfyUI format:
    {"waveform": torch.Tensor [1, channels, samples], "sample_rate": int}
    
    1. Strictly guarantees waveform is 3-dimensional [1, C, N], so movedim(1, -1)
       in VAEEncodeAudio / NKDAVLatent never triggers 'IndexError: tuple index out of range'.
    2. If audio is None/empty, synthesizes silent stereo audio of length fallback_samples.
    """
    if audio is not None and isinstance(audio, dict) and "waveform" in audio:
        waveform = audio["waveform"]
        sr = int(audio.get("sample_rate", default_sr))
        if isinstance(waveform, torch.Tensor):
            if waveform.ndim == 1:
                waveform = waveform.unsqueeze(0).unsqueeze(0)
            elif waveform.ndim == 2:
                waveform = waveform.unsqueeze(0)
            elif waveform.ndim > 3:
                waveform = waveform.view(1, waveform.shape[-2], waveform.shape[-1])
            return {"waveform": waveform.float(), "sample_rate": sr}
    elif audio is not None and isinstance(audio, torch.Tensor):
        waveform = audio
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0).unsqueeze(0)
        elif waveform.ndim == 2:
            waveform = waveform.unsqueeze(0)
        elif waveform.ndim > 3:
            waveform = waveform.view(1, waveform.shape[-2], waveform.shape[-1])
        return {"waveform": waveform.float(), "sample_rate": default_sr}

    # Fallback silence for videos without audio stream
    samples = max(1024, int(fallback_samples)) if fallback_samples > 0 else 1024
    silent_wave = torch.zeros((1, 2, samples), dtype=torch.float32)
    return {"waveform": silent_wave, "sample_rate": default_sr}


def _resample_and_fit_audio_waveform(
    wave: torch.Tensor,
    src_sr: int,
    target_sr: int,
    target_channels: int,
    target_samples: int,
) -> torch.Tensor:
    """Normalizes audio to CPU float32 [1, target_channels, target_samples] at target_sr."""
    w = wave.detach().to(device="cpu", dtype=torch.float32)
    if w.ndim == 1:
        w = w.unsqueeze(0).unsqueeze(0)
    elif w.ndim == 2:
        w = w.unsqueeze(0)
    elif w.ndim > 3:
        w = w.view(1, w.shape[-2], w.shape[-1])
    if w.shape[0] != 1:
        w = w[:1]

    if src_sr > 0 and target_sr > 0 and src_sr != target_sr and w.shape[-1] > 0:
        resampled_len = max(1, int(round(w.shape[-1] * target_sr / float(src_sr))))
        if resampled_len != w.shape[-1]:
            w = torch.nn.functional.interpolate(
                w, size=resampled_len, mode="linear", align_corners=False
            )

    target_ch = max(1, int(target_channels))
    if w.shape[1] != target_ch:
        if w.shape[1] == 1:
            w = w.repeat(1, target_ch, 1)
        elif w.shape[1] > target_ch:
            w = w[:, :target_ch, :]
        else:
            pad_ch = w[:, -1:, :].repeat(1, target_ch - w.shape[1], 1)
            w = torch.cat([w, pad_ch], dim=1)

    target_len = max(0, int(target_samples))
    if w.shape[-1] != target_len:
        if w.shape[-1] > target_len:
            w = w[..., :target_len]
        else:
            pad = torch.zeros((1, target_ch, target_len - w.shape[-1]), device="cpu", dtype=w.dtype)
            w = torch.cat([w, pad], dim=-1)
    return w.contiguous()


def extract_audio_chunk_ffmpeg(
    video_path: str,
    start_frame: int,
    chunk_length: int,
    force_fps: float = 24.0,
    sample_rate: int = 44100,
) -> Optional[Dict[str, Any]]:
    """Extracts on-demand synchronized audio waveform for the chunk duration."""
    ffmpeg = get_ffmpeg_path()
    if not ffmpeg:
        return None

    start_sec = max(0.0, start_frame / float(force_fps))
    dur_sec = max(0.01, chunk_length / float(force_fps))

    cmd = [
        ffmpeg, "-v", "error",
        "-ss", f"{start_sec:.4f}",
        "-t", f"{dur_sec:.4f}",
        "-i", video_path,
        "-vn",
        "-ar", str(sample_rate),
        "-ac", "2",
        "-f", "f32le",
        "pipe:1"
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        raw_bytes, _ = proc.communicate(timeout=300)
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    usable = (len(raw_bytes) // 8) * 8
    if usable == 0:
        return None

    arr = np.frombuffer(raw_bytes[:usable], dtype=np.float32)
    num_samples = len(arr) // 2
    if num_samples == 0:
        return None

    arr = arr[:num_samples * 2].reshape((num_samples, 2)).T
    waveform = torch.from_numpy(arr.copy()).float()
    if waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)  # Standard ComfyUI AUDIO: [1, 2, num_samples]
    elif waveform.ndim == 1:
        waveform = waveform.unsqueeze(0).unsqueeze(0)
    return {"waveform": waveform, "sample_rate": sample_rate}


def _get_timeline_dir(project_name: str) -> str:
    """Returns directory path for timeline session assets."""
    p_dir = get_project_dir(project_name)
    tl_dir = os.path.join(p_dir, ".timeline")
    os.makedirs(tl_dir, exist_ok=True)
    return tl_dir


def _get_meta_path(project_name: str) -> str:
    return os.path.join(_get_timeline_dir(project_name), "session_meta.json")


def _get_master_safetensor_path(project_name: str) -> str:
    return os.path.join(_get_timeline_dir(project_name), "master_assembled.safetensors")


def _get_patches_dir(project_name: str) -> str:
    """Returns directory path for per-chunk incremental patch files."""
    p_dir = _get_timeline_dir(project_name)
    patches_dir = os.path.join(p_dir, "patches")
    os.makedirs(patches_dir, exist_ok=True)
    return patches_dir


def _get_chunk_patch_path(project_name: str, chunk_index: int) -> str:
    """Returns file path for a specific chunk's incremental patch safetensors."""
    return os.path.join(_get_patches_dir(project_name), f"chunk_{chunk_index}_patch.safetensors")


class TimelineSession:
    """Encapsulates the persistent assembly state of a single project's long video."""

    def __init__(self, project_name: str):
        self.project_name = project_name
        self._lock = threading.RLock()
        self.meta: Dict[str, Any] = {
            "project_name": project_name,
            "source_video_path": "",
            "source_tensor_signature": "",
            "source_audio_signature": "",
            "master_tensor_file": "",
            "base_tensor_file": "",
            "total_frames": 0,
            "fps": 24.0,
            "width": 0,
            "height": 0,
            "chunk_length": 124,
            "total_chunks": 0,
            "chunks": [],
            "edits": [],
            "gaps": [],
            "coverage_ratio": 0.0,
            "is_fully_assembled": False,
            "last_updated": time.time(),
        }
        self.master_frames: Optional[torch.Tensor] = None  # In-memory CPU tensor (used for tensor-input mode)
        self.master_audio: Optional[Dict[str, Any]] = None  # {"waveform": [1, C, S] (CPU), "sample_rate": int}
        self._base_frames: Optional[torch.Tensor] = None  # Fallback only when safetensors is unavailable
        self._base_audio: Optional[Dict[str, Any]] = None
        self._patch_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._patch_cache_bytes: int = 0
        self._patch_cache_max_entries: int = PATCH_CACHE_MAX_ENTRIES
        self._patch_cache_max_bytes: int = PATCH_CACHE_MAX_BYTES
        self._load_from_disk()

    def get_meta_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self.meta)

    def _master_file_path(self, filename: str = "") -> str:
        fname = os.path.basename(str(filename or self.meta.get("master_tensor_file") or ""))
        if fname:
            return os.path.join(_get_timeline_dir(self.project_name), fname)
        return _get_master_safetensor_path(self.project_name)

    def _base_file_path(self, filename: str = "") -> str:
        fname = os.path.basename(str(filename or self.meta.get("base_tensor_file") or ""))
        if not fname:
            return ""
        return os.path.join(_get_timeline_dir(self.project_name), fname)

    def _collect_all_asset_files(self) -> List[str]:
        paths: List[str] = []
        patches_dir = _get_patches_dir(self.project_name)
        if os.path.isdir(patches_dir):
            for fname in os.listdir(patches_dir):
                fpath = os.path.join(patches_dir, fname)
                if os.path.isfile(fpath):
                    paths.append(fpath)
        tl_dir = _get_timeline_dir(self.project_name)
        if os.path.isdir(tl_dir):
            for fname in os.listdir(tl_dir):
                if (
                    (fname.startswith("chunk_") and fname.endswith("_thumb.jpg"))
                    or (fname.startswith("master") and fname.endswith(".safetensors"))
                    or (fname.startswith("base_") and fname.endswith(".safetensors"))
                ):
                    fpath = os.path.join(tl_dir, fname)
                    if os.path.isfile(fpath):
                        paths.append(fpath)
        return paths

    @staticmethod
    def _delete_files_excluding(paths: List[str], keep_paths: Optional[set] = None) -> None:
        keep_norm = {os.path.normcase(os.path.abspath(p)) for p in (keep_paths or set()) if p}
        for p in paths:
            if not p or os.path.normcase(os.path.abspath(p)) in keep_norm:
                continue
            if os.path.isfile(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    def _load_base_slice(
        self, start_frame: int, end_frame: int
    ) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, Any]]]:
        """Loads unedited base frames and audio slice for [start_frame, end_frame) in tensor mode."""
        fps = max(float(self.meta.get("fps", 24.0)), 1e-4)
        base_path = self._base_file_path()
        if base_path and os.path.isfile(base_path):
            try:
                if safe_open is not None:
                    with safe_open(base_path, framework="pt", device="cpu") as f:
                        keys = set(f.keys())
                        frames = None
                        if "frames" in keys:
                            raw = f.get_slice("frames")[start_frame:end_frame]
                            frames = raw.float() / 255.0 if raw.dtype == torch.uint8 else raw.float()
                        aud = None
                        if "audio_waveform" in keys and "audio_sample_rate" in keys:
                            sr = int(f.get_tensor("audio_sample_rate").item())
                            w_full = f.get_tensor("audio_waveform").float()
                            if w_full.ndim == 1:
                                w_full = w_full.unsqueeze(0).unsqueeze(0)
                            elif w_full.ndim == 2:
                                w_full = w_full.unsqueeze(0)
                            elif w_full.ndim > 3:
                                w_full = w_full.view(1, w_full.shape[-2], w_full.shape[-1])
                            s_s = max(0, min(w_full.shape[-1], int(round(start_frame / fps * sr))))
                            s_e = max(s_s, min(w_full.shape[-1], int(round(end_frame / fps * sr))))
                            aud = {"waveform": w_full[..., s_s:s_e].clone(), "sample_rate": sr}
                        return frames, aud
                if st_load is not None:
                    tensors = st_load(base_path)
                    frames = None
                    if "frames" in tensors:
                        raw = tensors["frames"][start_frame:end_frame]
                        frames = raw.float() / 255.0 if raw.dtype == torch.uint8 else raw.float()
                    aud = None
                    if "audio_waveform" in tensors and "audio_sample_rate" in tensors:
                        sr = int(tensors["audio_sample_rate"].item())
                        w_full = standardize_audio_dict({"waveform": tensors["audio_waveform"], "sample_rate": sr})["waveform"]
                        s_s = max(0, min(w_full.shape[-1], int(round(start_frame / fps * sr))))
                        s_e = max(s_s, min(w_full.shape[-1], int(round(end_frame / fps * sr))))
                        aud = {"waveform": w_full[..., s_s:s_e].clone(), "sample_rate": sr}
                    return frames, aud
            except Exception as e:
                logger.warning("[Timeline] Failed to load base tensor slice for '%s': %s", self.project_name, e)

        frames = self._base_frames[start_frame:end_frame].clone() if self._base_frames is not None else None
        aud = None
        if self._base_audio is not None and "waveform" in self._base_audio:
            sr = int(self._base_audio["sample_rate"])
            w_full = self._base_audio["waveform"]
            s_s = max(0, min(w_full.shape[-1], int(round(start_frame / fps * sr))))
            s_e = max(s_s, min(w_full.shape[-1], int(round(end_frame / fps * sr))))
            aud = {"waveform": w_full[..., s_s:s_e].clone(), "sample_rate": sr}
        return frames, aud

    def _load_from_disk(self):
        meta_file = _get_meta_path(self.project_name)
        if os.path.isfile(meta_file):
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        self.meta.update(data)
            except Exception as e:
                logger.warning("[Timeline] Failed to load session meta for '%s': %s", self.project_name, e)
        if not isinstance(self.meta.get("edits"), list):
            self.meta["edits"] = []
        self.meta.setdefault("source_tensor_signature", "")
        self.meta.setdefault("source_audio_signature", "")
        self.meta.setdefault("master_tensor_file", "")
        self.meta.setdefault("base_tensor_file", "")

        # For video-file workflows, do NOT load legacy master safetensors into RAM upfront (prevents 120GB RAM spike)
        src_video = self.meta.get("source_video_path", "")
        if not src_video:
            st_path = self._master_file_path()
            if st_load is not None and os.path.isfile(st_path):
                try:
                    tensors = st_load(st_path)
                    if "frames" in tensors:
                        raw = tensors["frames"]
                        if raw.dtype == torch.uint8:
                            self.master_frames = raw.float() / 255.0
                        else:
                            self.master_frames = raw.float()
                    if "audio_waveform" in tensors and "audio_sample_rate" in tensors:
                        sr = int(tensors["audio_sample_rate"].item())
                        w = tensors["audio_waveform"].float()
                        if w.ndim == 1:
                            w = w.unsqueeze(0).unsqueeze(0)
                        elif w.ndim == 2:
                            w = w.unsqueeze(0)
                        elif w.ndim > 3:
                            w = w.view(1, w.shape[-2], w.shape[-1])
                        self.master_audio = {
                            "waveform": w,
                            "sample_rate": sr,
                        }
                except Exception as e:
                    logger.warning("[Timeline] Failed to load master tensor for '%s': %s", self.project_name, e)

        # Migrate legacy completed chunks into independent absolute frame-range edits.
        if not self.meta["edits"]:
            migrated: List[Dict[str, Any]] = []
            for c in self.meta.get("chunks", []):
                if c.get("status") != "completed":
                    continue
                c_idx = c.get("chunk_index")
                sf = int(c.get("start_frame", 0))
                ef = int(c.get("end_frame", sf))
                if ef <= sf or c_idx is None:
                    continue
                legacy_path = _get_chunk_patch_path(self.project_name, c_idx)
                if self.master_frames is not None or os.path.isfile(legacy_path):
                    migrated.append({
                        "edit_id": f"legacy_chunk_{c_idx}",
                        "file": os.path.basename(legacy_path),
                        "start_frame": sf,
                        "end_frame": ef,
                        "updated_at": float(c.get("updated_at", 0.0)),
                        "version": max(1, int(c.get("version", 1))),
                    })
            if migrated:
                self.meta["edits"] = migrated

    @staticmethod
    def _cache_entry_bytes(entry: Dict[str, Any]) -> int:
        total = 0
        frames = entry.get("frames")
        if isinstance(frames, torch.Tensor):
            total += max(int(frames.numel() * frames.element_size()), int(frames.untyped_storage().nbytes()))
        aud = entry.get("audio")
        if isinstance(aud, dict) and isinstance(aud.get("waveform"), torch.Tensor):
            w = aud["waveform"]
            total += max(int(w.numel() * w.element_size()), int(w.untyped_storage().nbytes()))
        return total

    def _cache_get(self, key: str) -> Optional[Dict[str, Any]]:
        if key in self._patch_cache:
            self._patch_cache.move_to_end(key)
            return self._patch_cache[key]
        return None

    def _cache_pop(self, key: str) -> None:
        old = self._patch_cache.pop(key, None)
        if old is not None:
            self._patch_cache_bytes = max(0, self._patch_cache_bytes - self._cache_entry_bytes(old))

    def _cache_clear(self) -> None:
        self._patch_cache.clear()
        self._patch_cache_bytes = 0

    def _cache_put(self, key: str, entry: Dict[str, Any]) -> None:
        self._cache_pop(key)
        size = self._cache_entry_bytes(entry)
        if st_save is not None and size > self._patch_cache_max_bytes:
            return
        self._patch_cache[key] = entry
        self._patch_cache.move_to_end(key)
        self._patch_cache_bytes += size
        while self._patch_cache and (
            len(self._patch_cache) > self._patch_cache_max_entries
            or self._patch_cache_bytes > self._patch_cache_max_bytes
        ):
            _, evicted = self._patch_cache.popitem(last=False)
            self._patch_cache_bytes = max(0, self._patch_cache_bytes - self._cache_entry_bytes(evicted))

    def _edit_patch_path(self, edit_rec: Dict[str, Any]) -> str:
        fname = os.path.basename(str(edit_rec.get("file") or ""))
        if not fname:
            return ""
        return os.path.join(_get_patches_dir(self.project_name), fname)

    def _has_edit_backing(self, edit_rec: Dict[str, Any]) -> bool:
        edit_id = str(edit_rec.get("edit_id") or "")
        if edit_id and edit_id in self._patch_cache:
            return True
        path = self._edit_patch_path(edit_rec)
        if path and os.path.isfile(path):
            return True
        return self.master_frames is not None

    def _valid_edits(self, total_frames: Optional[int] = None) -> List[Dict[str, Any]]:
        limit = int(total_frames) if total_frames is not None else int(self.meta.get("total_frames", 0))
        valid: List[Dict[str, Any]] = []
        for e in self.meta.get("edits", []):
            sf = int(e.get("start_frame", 0))
            ef = int(e.get("end_frame", 0))
            if limit > 0:
                sf = max(0, min(limit, sf))
                ef = max(sf, min(limit, ef))
            if ef <= sf or not self._has_edit_backing(e):
                continue
            valid.append(e)
        # Chronological ascending order so newer edits overwrite older ones.
        valid.sort(key=lambda e: (int(e.get("version", 0)), float(e.get("updated_at", 0.0)), int(e.get("start_frame", 0))))
        return valid

    @staticmethod
    def _merged_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        merged: List[List[int]] = []
        for s, e in sorted(intervals, key=lambda x: x[0]):
            if e <= s:
                continue
            if not merged or s > merged[-1][1]:
                merged.append([s, e])
            else:
                merged[-1][1] = max(merged[-1][1], e)
        return [(s, e) for s, e in merged]

    def _is_range_covered(
        self,
        start_frame: int,
        end_frame: int,
        valid_edits: Optional[List[Dict[str, Any]]] = None,
    ) -> bool:
        if end_frame <= start_frame:
            return False
        edits = self._valid_edits() if valid_edits is None else valid_edits
        limit = int(self.meta.get("total_frames", 0))
        intervals: List[Tuple[int, int]] = []
        for e in edits:
            sf = int(e.get("start_frame", 0))
            ef = int(e.get("end_frame", 0))
            if limit > 0:
                sf = max(0, min(limit, sf))
                ef = max(sf, min(limit, ef))
            if ef > sf:
                intervals.append((sf, ef))
        for ms, me in self._merged_intervals(intervals):
            if ms <= start_frame and me >= end_frame:
                return True
        return False

    @staticmethod
    def _fit_frames_u8(raw_f: torch.Tensor, expected_len: int, target_h: int, target_w: int) -> torch.Tensor:
        if raw_f is None or raw_f.shape[0] == 0:
            return torch.zeros((max(0, int(expected_len)), max(1, int(target_h)), max(1, int(target_w)), 3), dtype=torch.uint8)
        f = raw_f.detach().cpu()
        if f.shape[-1] > 3:
            f = f[..., :3]
        if f.dtype != torch.uint8:
            f = (torch.clamp(f, 0.0, 1.0) * 255.0).round().to(torch.uint8)
        if f.shape[0] != expected_len:
            if f.shape[0] > expected_len:
                f = f[:expected_len]
            else:
                f = torch.cat([f, f[-1:].repeat(expected_len - f.shape[0], 1, 1, 1)], dim=0)
        if target_h > 0 and target_w > 0 and (f.shape[1] != target_h or f.shape[2] != target_w):
            perm = f.float().permute(0, 3, 1, 2)
            f = torch.nn.functional.interpolate(
                perm, size=(target_h, target_w), mode="bilinear", align_corners=False
            ).permute(0, 2, 3, 1).round().clamp(0.0, 255.0).to(torch.uint8)
        return f.contiguous()

    def _save_edit_patch(
        self,
        edit_id: str,
        filename: str,
        patch_frames: torch.Tensor,
        patch_audio: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Atomically persists an absolute frame-range edit patch and updates the bounded LRU cache."""
        if patch_frames.dtype != torch.uint8:
            frames_u8 = (torch.clamp(patch_frames.detach().cpu(), 0.0, 1.0) * 255.0).round().to(torch.uint8)
        else:
            frames_u8 = patch_frames.detach().cpu()
        frames_u8 = _detach_compact_tensor(frames_u8)

        tensors: Dict[str, torch.Tensor] = {"frames": frames_u8}
        cached_entry: Dict[str, Any] = {"frames": frames_u8, "audio": None}

        if patch_audio is not None and isinstance(patch_audio, dict) and "waveform" in patch_audio:
            norm_aud = standardize_audio_dict(patch_audio)
            w = _detach_compact_tensor(norm_aud["waveform"].detach().cpu().float())
            sr = int(norm_aud["sample_rate"])
            tensors["audio_waveform"] = w
            tensors["audio_sample_rate"] = torch.tensor([sr], dtype=torch.int32)
            cached_entry["audio"] = {"waveform": w, "sample_rate": sr}

        patch_path = os.path.join(_get_patches_dir(self.project_name), os.path.basename(filename))
        if st_save is not None:
            _atomic_save_safetensors(tensors, patch_path)

        self._cache_put(edit_id, cached_entry)
        return patch_path

    def _load_edit_patch(
        self,
        edit_rec: Dict[str, Any],
        as_float: bool = True,
        cache: bool = True,
    ) -> Optional[Dict[str, Any]]:
        edit_id = str(edit_rec.get("edit_id") or "")
        cached = self._cache_get(edit_id) if edit_id else None
        if cached is not None:
            frames = cached["frames"]
            if as_float and frames.dtype == torch.uint8:
                frames = frames.float() / 255.0
            return {"frames": frames, "audio": cached.get("audio")}

        patch_path = self._edit_patch_path(edit_rec)
        if st_load is not None and patch_path and os.path.isfile(patch_path):
            try:
                tensors = st_load(patch_path)
                if "frames" in tensors:
                    raw_f = tensors["frames"]
                    raw_u8 = (
                        raw_f.contiguous()
                        if raw_f.dtype == torch.uint8
                        else (torch.clamp(raw_f, 0.0, 1.0) * 255.0).round().to(torch.uint8).contiguous()
                    )
                    aud = None
                    if "audio_waveform" in tensors and "audio_sample_rate" in tensors:
                        aud = {
                            "waveform": tensors["audio_waveform"].float().contiguous(),
                            "sample_rate": int(tensors["audio_sample_rate"].item()),
                        }
                    if cache and edit_id:
                        self._cache_put(edit_id, {"frames": raw_u8, "audio": aud})
                    out_f = raw_u8.float() / 255.0 if as_float else raw_u8
                    return {"frames": out_f, "audio": aud}
            except Exception as e:
                logger.warning("[Timeline] Failed to load edit patch '%s': %s", edit_id, e)

        if self.master_frames is not None:
            sf = max(0, int(edit_rec.get("start_frame", 0)))
            ef = min(int(self.master_frames.shape[0]), int(edit_rec.get("end_frame", sf)))
            if ef > sf:
                f = self.master_frames[sf:ef].detach().cpu()
                if not as_float and f.dtype != torch.uint8:
                    f = (torch.clamp(f, 0.0, 1.0) * 255.0).round().to(torch.uint8)
                return {"frames": f, "audio": None}
        return None

    def _load_edit_patch_audio(self, edit_rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        edit_id = str(edit_rec.get("edit_id") or "")
        if edit_id and edit_id in self._patch_cache:
            return self._patch_cache[edit_id].get("audio")

        patch_path = self._edit_patch_path(edit_rec)
        if not patch_path or not os.path.isfile(patch_path):
            return None
        try:
            if safe_open is not None:
                with safe_open(patch_path, framework="pt", device="cpu") as f:
                    keys = set(f.keys())
                    if "audio_waveform" in keys and "audio_sample_rate" in keys:
                        return {
                            "waveform": f.get_tensor("audio_waveform").float(),
                            "sample_rate": int(f.get_tensor("audio_sample_rate").item()),
                        }
                return None
            if st_load is not None:
                tensors = st_load(patch_path)
                if "audio_waveform" in tensors and "audio_sample_rate" in tensors:
                    return {
                        "waveform": tensors["audio_waveform"].float(),
                        "sample_rate": int(tensors["audio_sample_rate"].item()),
                    }
        except Exception as e:
            logger.warning("[Timeline] Failed to load edit patch audio '%s': %s", edit_id, e)
        return None

    def _compose_range_frames_u8(
        self,
        start_frame: int,
        end_frame: int,
        target_h: int,
        target_w: int,
        cache: bool = False,
    ) -> torch.Tensor:
        """Composes [start_frame, end_frame) uint8 frames by overlaying edits onto source video."""
        seg_len = max(0, int(end_frame) - int(start_frame))
        if seg_len == 0:
            return torch.zeros((0, target_h, target_w, 3), dtype=torch.uint8)

        src_video = self.meta.get("source_video_path", "")
        fps = float(self.meta.get("fps", 24.0))
        valid_edits = self._valid_edits()
        overlaps = [e for e in valid_edits if int(e["start_frame"]) < end_frame and int(e["end_frame"]) > start_frame]
        fully_covered = self._is_range_covered(start_frame, end_frame, overlaps)

        out_u8: Optional[torch.Tensor] = None
        covered = torch.zeros(seg_len, dtype=torch.bool)
        if not fully_covered:
            if src_video and os.path.isfile(src_video):
                raw_out = extract_video_chunk_ffmpeg(
                    video_path=src_video,
                    start_frame=start_frame,
                    chunk_length=seg_len,
                    force_fps=fps,
                    target_width=target_w,
                    target_height=target_h,
                    as_uint8=True,
                )
                out_u8 = self._fit_frames_u8(raw_out, seg_len, target_h, target_w)
            else:
                out_u8 = torch.zeros((seg_len, target_h, target_w, 3), dtype=torch.uint8)
            covered[:] = True

        for e in overlaps:
            e_sf = int(e["start_frame"])
            e_ef = int(e["end_frame"])
            e_len = e_ef - e_sf
            patch = self._load_edit_patch(e, as_float=False, cache=cache)
            if patch is None or patch.get("frames") is None:
                continue
            pf = self._fit_frames_u8(patch["frames"], e_len, target_h, target_w)
            if out_u8 is None:
                out_u8 = torch.zeros((seg_len, pf.shape[1], pf.shape[2], pf.shape[3]), dtype=torch.uint8)
            ov_s = max(start_frame, e_sf)
            ov_e = min(end_frame, e_ef)
            out_u8[ov_s - start_frame:ov_e - start_frame] = pf[ov_s - e_sf:ov_e - e_sf]
            covered[ov_s - start_frame:ov_e - start_frame] = True

        if out_u8 is None or not bool(covered.all().item()):
            if src_video and os.path.isfile(src_video):
                raw_base = extract_video_chunk_ffmpeg(
                    video_path=src_video,
                    start_frame=start_frame,
                    chunk_length=seg_len,
                    force_fps=fps,
                    target_width=target_w,
                    target_height=target_h,
                    as_uint8=True,
                )
                base_u8 = self._fit_frames_u8(raw_base, seg_len, target_h, target_w)
            else:
                base_u8 = torch.zeros((seg_len, target_h, target_w, 3), dtype=torch.uint8)
            if out_u8 is None:
                out_u8 = base_u8
            else:
                missing = ~covered
                out_u8[missing] = base_u8[missing]
        return out_u8.contiguous()

    def _load_edited_only_range(
        self,
        start_frame: int,
        end_frame: int,
        target_h: int,
        target_w: int,
        cache: bool = True,
    ) -> Optional[torch.Tensor]:
        """Returns float32 frames for [start_frame, end_frame) only when fully covered by edits."""
        seg_len = max(0, int(end_frame) - int(start_frame))
        if seg_len == 0:
            return None
        valid_edits = self._valid_edits()
        overlaps = [e for e in valid_edits if int(e["start_frame"]) < end_frame and int(e["end_frame"]) > start_frame]
        if not self._is_range_covered(start_frame, end_frame, overlaps):
            return None
        out_u8: Optional[torch.Tensor] = None
        covered = torch.zeros(seg_len, dtype=torch.bool)
        for e in overlaps:
            e_sf = int(e["start_frame"])
            e_ef = int(e["end_frame"])
            patch = self._load_edit_patch(e, as_float=False, cache=cache)
            if patch is None or patch.get("frames") is None:
                continue
            pf = self._fit_frames_u8(patch["frames"], e_ef - e_sf, target_h, target_w)
            if out_u8 is None:
                out_u8 = torch.zeros((seg_len, pf.shape[1], pf.shape[2], pf.shape[3]), dtype=torch.uint8)
            ov_s = max(start_frame, e_sf)
            ov_e = min(end_frame, e_ef)
            out_u8[ov_s - start_frame:ov_e - start_frame] = pf[ov_s - e_sf:ov_e - e_sf]
            covered[ov_s - start_frame:ov_e - start_frame] = True
        if out_u8 is None or not bool(covered.all().item()):
            return None
        return out_u8.float() / 255.0

    def _compose_range_audio(
        self,
        start_frame: int,
        end_frame: int,
        include_source: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Composes audio for [start_frame, end_frame) from optional source audio and overlapping edits."""
        start_frame = int(start_frame)
        end_frame = int(end_frame)
        seg_len = end_frame - start_frame
        if seg_len <= 0:
            return None

        src_video = self.meta.get("source_video_path", "")
        fps = max(float(self.meta.get("fps", 24.0)), 1e-4)

        base_aud = None
        if include_source and src_video and os.path.isfile(src_video):
            extracted = extract_audio_chunk_ffmpeg(
                video_path=src_video,
                start_frame=start_frame,
                chunk_length=seg_len,
                force_fps=fps,
            )
            if extracted is not None:
                base_aud = standardize_audio_dict(extracted)

        edit_audios: List[Tuple[int, int, Dict[str, Any]]] = []
        for e in self._valid_edits():
            e_sf = int(e["start_frame"])
            e_ef = int(e["end_frame"])
            if e_ef <= start_frame or e_sf >= end_frame:
                continue
            p_aud = self._load_edit_patch_audio(e)
            if p_aud is not None and isinstance(p_aud, dict) and "waveform" in p_aud:
                edit_audios.append((e_sf, e_ef, standardize_audio_dict(p_aud)))

        if base_aud is None and not edit_audios:
            return None
        if not edit_audios:
            return base_aud

        target_sr = int(base_aud["sample_rate"]) if base_aud is not None else int(edit_audios[0][2]["sample_rate"])
        target_ch = int(base_aud["waveform"].shape[1]) if base_aud is not None else int(edit_audios[0][2]["waveform"].shape[1])
        for _, _, p_aud in edit_audios:
            ch = int(p_aud["waveform"].shape[1])
            if ch > target_ch:
                target_ch = ch
        target_ch = max(1, target_ch)

        seg_samples = max(1, int(round(seg_len / fps * target_sr)))
        if base_aud is not None:
            assembled_wave = _resample_and_fit_audio_waveform(
                base_aud["waveform"],
                int(base_aud["sample_rate"]),
                target_sr,
                target_ch,
                seg_samples,
            )
        else:
            assembled_wave = torch.zeros((1, target_ch, seg_samples), dtype=torch.float32)

        for e_sf, e_ef, p_aud in edit_audios:
            e_len = e_ef - e_sf
            e_samples = max(1, int(round(e_len / fps * target_sr)))
            e_wave = _resample_and_fit_audio_waveform(
                p_aud["waveform"],
                int(p_aud["sample_rate"]),
                target_sr,
                target_ch,
                e_samples,
            )
            ov_s = max(start_frame, e_sf)
            ov_e = min(end_frame, e_ef)
            a_src_s = max(0, min(e_samples, int(round((ov_s - e_sf) / fps * target_sr))))
            a_src_e = max(a_src_s, min(e_samples, int(round((ov_e - e_sf) / fps * target_sr))))
            a_dst_s = max(0, min(seg_samples, int(round((ov_s - start_frame) / fps * target_sr))))
            a_dst_e = max(a_dst_s, min(seg_samples, int(round((ov_e - start_frame) / fps * target_sr))))
            copy_len = min(a_src_e - a_src_s, a_dst_e - a_dst_s)
            if copy_len > 0:
                assembled_wave[..., a_dst_s:a_dst_s + copy_len] = e_wave[..., a_src_s:a_src_s + copy_len]

        return {"waveform": assembled_wave, "sample_rate": target_sr}

    def _chunk_bounds(self, chunk_index: int) -> Optional[Tuple[int, int]]:
        for c in self.meta.get("chunks", []):
            if c.get("chunk_index") == chunk_index:
                sf = int(c.get("start_frame", 0))
                ef = int(c.get("end_frame", sf))
                if ef > sf:
                    return sf, ef
        return None

    def load_chunk_patch(
        self,
        chunk_index: int,
        as_float: bool = True,
        cache: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Loads a grid chunk patch composed from covering edits or legacy chunk patch storage."""
        bounds = self._chunk_bounds(chunk_index)
        if bounds is not None:
            sf, ef = bounds
            W = int(self.meta.get("width") or 0)
            H = int(self.meta.get("height") or 0)
            if self._is_range_covered(sf, ef):
                frames = self._load_edited_only_range(sf, ef, H, W, cache=cache)
                if frames is not None:
                    out_f = frames if as_float else (torch.clamp(frames, 0.0, 1.0) * 255.0).round().to(torch.uint8)
                    aud = self._compose_range_audio(sf, ef, include_source=False)
                    return {"frames": out_f, "audio": aud}

        cache_key = f"chunk:{chunk_index}"
        cached = self._cache_get(cache_key)
        if cached is not None:
            frames = cached["frames"]
            if as_float and frames.dtype == torch.uint8:
                frames = frames.float() / 255.0
            return {"frames": frames, "audio": cached.get("audio")}

        patch_path = _get_chunk_patch_path(self.project_name, chunk_index)
        if st_load is not None and os.path.isfile(patch_path):
            try:
                tensors = st_load(patch_path)
                if "frames" in tensors:
                    raw_f = tensors["frames"]
                    raw_u8 = (
                        raw_f.contiguous()
                        if raw_f.dtype == torch.uint8
                        else (torch.clamp(raw_f, 0.0, 1.0) * 255.0).round().to(torch.uint8).contiguous()
                    )
                    aud = None
                    if "audio_waveform" in tensors and "audio_sample_rate" in tensors:
                        aud = {
                            "waveform": tensors["audio_waveform"].float().contiguous(),
                            "sample_rate": int(tensors["audio_sample_rate"].item()),
                        }
                    if cache:
                        self._cache_put(cache_key, {"frames": raw_u8, "audio": aud})
                    out_f = raw_u8.float() / 255.0 if as_float else raw_u8
                    return {"frames": out_f, "audio": aud}
            except Exception as e:
                logger.warning("[Timeline] Failed to load chunk patch %d: %s", chunk_index, e)
        return None

    def load_chunk_patch_audio(self, chunk_index: int) -> Optional[Dict[str, Any]]:
        """Loads only the audio tensors for a single grid chunk patch."""
        bounds = self._chunk_bounds(chunk_index)
        if bounds is not None:
            sf, ef = bounds
            aud = self._compose_range_audio(sf, ef, include_source=False)
            if aud is not None:
                return aud

        cache_key = f"chunk:{chunk_index}"
        if cache_key in self._patch_cache:
            return self._patch_cache[cache_key].get("audio")

        patch_path = _get_chunk_patch_path(self.project_name, chunk_index)
        if not os.path.isfile(patch_path):
            return None
        try:
            if safe_open is not None:
                with safe_open(patch_path, framework="pt", device="cpu") as f:
                    keys = set(f.keys())
                    if "audio_waveform" in keys and "audio_sample_rate" in keys:
                        return {
                            "waveform": f.get_tensor("audio_waveform").float(),
                            "sample_rate": int(f.get_tensor("audio_sample_rate").item()),
                        }
                return None
            if st_load is not None:
                tensors = st_load(patch_path)
                if "audio_waveform" in tensors and "audio_sample_rate" in tensors:
                    return {
                        "waveform": tensors["audio_waveform"].float(),
                        "sample_rate": int(tensors["audio_sample_rate"].item()),
                    }
        except Exception as e:
            logger.warning("[Timeline] Failed to load chunk patch audio %d: %s", chunk_index, e)
        return None

    def get_range_audio(self, start_frame: int, end_frame: int) -> Optional[Dict[str, Any]]:
        """Returns audio strictly for [start_frame, end_frame) in tensor or streaming mode."""
        with self._lock:
            return self._get_range_audio_locked(start_frame, end_frame)

    def _get_range_audio_locked(self, start_frame: int, end_frame: int) -> Optional[Dict[str, Any]]:
        start_frame = max(0, int(start_frame))
        end_frame = max(start_frame, int(end_frame))
        if end_frame <= start_frame:
            return None

        if self.master_frames is not None:
            if self.master_audio is None or "waveform" not in self.master_audio:
                return None
            fps = max(float(self.meta.get("fps", 24.0)), 1e-4)
            norm_aud = standardize_audio_dict(self.master_audio)
            sr = int(norm_aud["sample_rate"])
            wave = norm_aud["waveform"].detach().to(device="cpu", dtype=torch.float32)
            s_start = max(0, min(wave.shape[-1], int(round(start_frame / fps * sr))))
            s_end = max(s_start, min(wave.shape[-1], int(round(end_frame / fps * sr))))
            seg_samples = max(1, int(round((end_frame - start_frame) / fps * sr)))
            sliced = _resample_and_fit_audio_waveform(
                wave[..., s_start:s_end], sr, sr, int(wave.shape[1]), seg_samples
            )
            return {"waveform": sliced, "sample_rate": sr}

        return self._compose_range_audio(start_frame, end_frame, include_source=True)

    def get_assembled_audio(self) -> Optional[Dict[str, Any]]:
        """Returns master audio or composes source audio with edited patch audio."""
        with self._lock:
            if self.master_frames is not None:
                return self.master_audio
            total_frames = int(self.meta.get("total_frames", 0))
            if total_frames <= 0:
                return None
            return self._get_range_audio_locked(0, total_frames)

    def has_chunk_patch(self, chunk_index: int) -> bool:
        bounds = self._chunk_bounds(chunk_index)
        if bounds is not None and self._is_range_covered(bounds[0], bounds[1]):
            return True
        if f"chunk:{chunk_index}" in self._patch_cache:
            return True
        patch_path = _get_chunk_patch_path(self.project_name, chunk_index)
        return os.path.isfile(patch_path)

    def _remove_range_from_edits(
        self, start_frame: int, end_frame: int
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], List[str]]:
        """Computes edits after removing [start_frame, end_frame), creating split patch files atomically.

        Does NOT mutate self.meta["edits"], pop old cache entries, or delete old files so callers
        can persist metadata first and roll back created split files on failure.
        """
        remaining: List[Dict[str, Any]] = []
        created_records: List[Dict[str, Any]] = []
        removed_ids: List[str] = []
        obsolete_files: List[str] = []
        fps = max(float(self.meta.get("fps", 24.0)), 1e-4)

        try:
            for e in list(self.meta.get("edits", [])):
                e_sf = int(e.get("start_frame", 0))
                e_ef = int(e.get("end_frame", e_sf))
                if e_ef <= start_frame or e_sf >= end_frame:
                    remaining.append(e)
                    continue

                old_id = str(e.get("edit_id") or "")
                old_path = self._edit_patch_path(e)
                if e_sf >= start_frame and e_ef <= end_frame:
                    if old_id:
                        removed_ids.append(old_id)
                    if old_path:
                        obsolete_files.append(old_path)
                    continue

                # Partially overlapping edit: split into surviving prefix/suffix before discarding old file.
                loaded = self._load_edit_patch(e, as_float=False, cache=False)
                if loaded is None or loaded.get("frames") is None:
                    if old_id:
                        removed_ids.append(old_id)
                    if old_path:
                        obsolete_files.append(old_path)
                    continue
                frames = loaded["frames"]
                e_len = e_ef - e_sf
                fitted = self._fit_frames_u8(frames, e_len, int(frames.shape[1]), int(frames.shape[2]))
                old_aud = loaded.get("audio")
                sub_ranges: List[Tuple[int, int]] = []
                if e_sf < start_frame:
                    sub_ranges.append((e_sf, start_frame))
                if e_ef > end_frame:
                    sub_ranges.append((end_frame, e_ef))
                for s_sf, s_ef in sub_ranges:
                    sub_frames = fitted[s_sf - e_sf:s_ef - e_sf].clone()
                    sub_aud = None
                    if old_aud is not None and isinstance(old_aud, dict) and "waveform" in old_aud:
                        norm = standardize_audio_dict(old_aud)
                        sr = int(norm["sample_rate"])
                        e_samples = max(1, int(round(e_len / fps * sr)))
                        e_wave = _resample_and_fit_audio_waveform(
                            norm["waveform"], sr, sr, int(norm["waveform"].shape[1]), e_samples
                        )
                        a_s = max(0, min(e_samples, int(round((s_sf - e_sf) / fps * sr))))
                        a_e = max(a_s, min(e_samples, int(round((s_ef - e_sf) / fps * sr))))
                        sub_aud = {"waveform": e_wave[..., a_s:a_e].clone(), "sample_rate": sr}
                    new_id = f"edit_{uuid.uuid4().hex[:12]}"
                    new_file = f"{new_id}.safetensors"
                    self._save_edit_patch(new_id, new_file, sub_frames, sub_aud)
                    new_rec = {
                        "edit_id": new_id,
                        "file": new_file,
                        "start_frame": s_sf,
                        "end_frame": s_ef,
                        "updated_at": float(e.get("updated_at", time.time())),
                        "version": max(1, int(e.get("version", 1))),
                    }
                    created_records.append(new_rec)
                    remaining.append(new_rec)
                if old_id:
                    removed_ids.append(old_id)
                if old_path:
                    obsolete_files.append(old_path)
        except BaseException:
            self._rollback_edit_records(created_records)
            raise

        still_used = {self._edit_patch_path(e) for e in remaining}
        return remaining, created_records, removed_ids, [p for p in obsolete_files if p and p not in still_used]

    def _rollback_edit_records(self, records: List[Dict[str, Any]]) -> None:
        for rec in records:
            rid = str(rec.get("edit_id") or "")
            if rid:
                self._cache_pop(rid)
            p = self._edit_patch_path(rec)
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    def save_to_disk(
        self,
        base_frames_to_save: Optional[torch.Tensor] = None,
        base_audio_to_save: Optional[Dict[str, Any]] = None,
    ):
        """Atomically commits versioned master/base tensors first, then switches active pointers in JSON."""
        with self._lock:
            return self._save_to_disk_locked(base_frames_to_save, base_audio_to_save)

    def _save_to_disk_locked(
        self,
        base_frames_to_save: Optional[torch.Tensor] = None,
        base_audio_to_save: Optional[Dict[str, Any]] = None,
    ):
        src_video = self.meta.get("source_video_path", "")
        old_master_file = str(self.meta.get("master_tensor_file") or "")
        old_base_file = str(self.meta.get("base_tensor_file") or "")
        old_last_updated = self.meta.get("last_updated")
        new_master_path: Optional[str] = None
        new_base_path: Optional[str] = None

        try:
            if not src_video and st_save is not None and self.master_frames is not None:
                new_master_file = f"master_{uuid.uuid4().hex[:12]}.safetensors"
                new_master_path = self._master_file_path(new_master_file)
                tensors: Dict[str, torch.Tensor] = {}
                clamped = torch.clamp(self.master_frames, 0.0, 1.0)
                tensors["frames"] = (clamped * 255.0).round().to(torch.uint8)
                if self.master_audio is not None and "waveform" in self.master_audio:
                    tensors["audio_waveform"] = self.master_audio["waveform"].cpu()
                    tensors["audio_sample_rate"] = torch.tensor([int(self.master_audio["sample_rate"])], dtype=torch.int32)
                _atomic_save_safetensors(tensors, new_master_path)
                self.meta["master_tensor_file"] = new_master_file

                if base_frames_to_save is not None:
                    new_base_file = f"base_{uuid.uuid4().hex[:12]}.safetensors"
                    new_base_path = self._base_file_path(new_base_file)
                    b_tensors: Dict[str, torch.Tensor] = {}
                    b_clamped = torch.clamp(base_frames_to_save.detach().cpu(), 0.0, 1.0)
                    b_tensors["frames"] = (b_clamped * 255.0).round().to(torch.uint8)
                    if base_audio_to_save is not None and "waveform" in base_audio_to_save:
                        b_tensors["audio_waveform"] = base_audio_to_save["waveform"].detach().cpu().float()
                        b_tensors["audio_sample_rate"] = torch.tensor(
                            [int(base_audio_to_save["sample_rate"])], dtype=torch.int32
                        )
                    _atomic_save_safetensors(b_tensors, new_base_path)
                    self.meta["base_tensor_file"] = new_base_file

            meta_file = _get_meta_path(self.project_name)
            self.meta["last_updated"] = time.time()
            atomic_write_json(meta_file, self.meta)
        except BaseException:
            self.meta["master_tensor_file"] = old_master_file
            self.meta["base_tensor_file"] = old_base_file
            self.meta["last_updated"] = old_last_updated
            for tmp_p in (new_master_path, new_base_path):
                if tmp_p and os.path.isfile(tmp_p):
                    try:
                        os.remove(tmp_p)
                    except OSError:
                        pass
            raise

        keep_paths = set()
        if self.meta.get("master_tensor_file"):
            keep_paths.add(self._master_file_path())
        if self.meta.get("base_tensor_file"):
            keep_paths.add(self._base_file_path())
        obsolete: List[str] = []
        if new_master_path is not None:
            if old_master_file:
                obsolete.append(self._master_file_path(old_master_file))
            obsolete.append(_get_master_safetensor_path(self.project_name))
        if new_base_path is not None and old_base_file:
            obsolete.append(self._base_file_path(old_base_file))
        if obsolete:
            self._delete_files_excluding(obsolete, keep_paths)

    def _rebuild_chunks_grid(self, total_frames: int, chunk_length: int) -> List[Dict[str, Any]]:
        """Rebuilds the display/scheduling grid without modifying or deleting any edit patches."""
        total_frames = max(0, int(total_frames))
        chunk_length = max(16, int(chunk_length))
        valid_edits = self._valid_edits(total_frames)
        merged = self._merged_intervals([
            (max(0, min(total_frames, int(e["start_frame"]))), max(0, min(total_frames, int(e["end_frame"]))))
            for e in valid_edits
        ])

        total_chunks = math.ceil(total_frames / chunk_length) if total_frames > 0 else 0
        new_chunks: List[Dict[str, Any]] = []
        for i in range(total_chunks):
            sf = i * chunk_length
            ef = min(total_frames, sf + chunk_length)

            is_completed = any(ms <= sf and me >= ef for ms, me in merged)
            matching_version = 0
            matching_updated_at = 0.0
            if is_completed:
                for e in reversed(valid_edits):
                    if int(e["start_frame"]) < ef and int(e["end_frame"]) > sf:
                        matching_version = max(1, int(e.get("version", 1)))
                        matching_updated_at = float(e.get("updated_at", time.time()))
                        break

            new_chunks.append({
                "chunk_index": i,
                "start_frame": sf,
                "end_frame": ef,
                "frame_count": ef - sf,
                "status": "completed" if is_completed else "unprocessed",
                "updated_at": matching_updated_at,
                "version": matching_version,
            })
        return new_chunks

    def initialize_from_video_file(
        self,
        video_path: str,
        force_fps: float,
        chunk_length: int,
        target_width: int = 0,
        target_height: int = 0,
    ) -> bool:
        """Initializes session directly from video file metadata without loading all frames into RAM."""
        with self._lock:
            return self._initialize_from_video_file_locked(
                video_path, force_fps, chunk_length, target_width, target_height
            )

    def _initialize_from_video_file_locked(
        self,
        video_path: str,
        force_fps: float,
        chunk_length: int,
        target_width: int = 0,
        target_height: int = 0,
    ) -> bool:
        probe = probe_video_info(video_path)
        fps = float(force_fps) if force_fps > 0 else (probe.get("fps", 24.0) or 24.0)
        dur = float(probe.get("duration", 0.0))
        total_frames = int(round(dur * fps)) if dur > 0 else probe.get("total_frames", 0)
        total_frames = max(1, total_frames)

        w = target_width if target_width > 0 else (probe.get("width", 1920) or 1920)
        h = target_height if target_height > 0 else (probe.get("height", 1080) or 1080)
        w = (w // 2) * 2
        h = (h // 2) * 2

        chunk_length = max(16, int(chunk_length))
        total_chunks = math.ceil(total_frames / chunk_length)

        fps_changed = (round(float(self.meta.get("fps", 24.0)), 3) != round(fps, 3))
        video_metadata_changed = (
            self.meta.get("source_video_path") != video_path
            or self.meta.get("total_frames") != total_frames
            or self.meta.get("width") != w
            or self.meta.get("height") != h
            or fps_changed
        )
        chunk_len_changed = (self.meta.get("chunk_length") != chunk_length)
        chunks_structure_invalid = (
            not self.meta.get("chunks")
            or len(self.meta.get("chunks", [])) != total_chunks
            or any(
                c.get("start_frame") != idx * chunk_length or c.get("end_frame") != min(total_frames, (idx + 1) * chunk_length)
                for idx, c in enumerate(self.meta.get("chunks", []))
            )
        )

        if video_metadata_changed:
            prev_meta = copy.deepcopy(self.meta)
            prev_master_frames = self.master_frames
            prev_master_audio = self.master_audio
            prev_base_frames = self._base_frames
            prev_base_audio = self._base_audio
            old_files = self._collect_all_asset_files()

            chunks = []
            for i in range(total_chunks):
                sf = i * chunk_length
                ef = min(total_frames, sf + chunk_length)
                chunks.append({
                    "chunk_index": i,
                    "start_frame": sf,
                    "end_frame": ef,
                    "frame_count": ef - sf,
                    "status": "unprocessed",
                    "updated_at": 0.0,
                    "version": 0,
                })

            try:
                self.master_frames = None
                self.master_audio = None
                self._base_frames = None
                self._base_audio = None
                self.meta.update({
                    "source_video_path": video_path,
                    "source_tensor_signature": "",
                    "source_audio_signature": "",
                    "master_tensor_file": "",
                    "base_tensor_file": "",
                    "total_frames": total_frames,
                    "fps": round(fps, 3),
                    "width": w,
                    "height": h,
                    "chunk_length": chunk_length,
                    "total_chunks": total_chunks,
                    "chunks": chunks,
                    "edits": [],
                })
                self._update_gap_analysis()
                self.save_to_disk()
            except BaseException:
                self.meta = prev_meta
                self.master_frames = prev_master_frames
                self.master_audio = prev_master_audio
                self._base_frames = prev_base_frames
                self._base_audio = prev_base_audio
                raise

            self._cache_clear()
            self._delete_files_excluding(old_files)
            return True
        elif chunk_len_changed or chunks_structure_invalid:
            new_chunks = self._rebuild_chunks_grid(total_frames, chunk_length)
            self.meta.update({
                "chunk_length": chunk_length,
                "total_chunks": len(new_chunks),
                "chunks": new_chunks,
                "fps": round(fps, 3),
                "width": w,
                "height": h,
                "total_frames": total_frames,
            })
            self._update_gap_analysis()
            self.save_to_disk()
            return True
        return False

    def initialize_base(
        self,
        images: torch.Tensor,
        audio: Optional[Dict[str, Any]],
        fps: float,
        chunk_length: int,
    ) -> bool:
        """Initializes or updates base video reference from raw Tensor."""
        with self._lock:
            return self._initialize_base_locked(images, audio, fps, chunk_length)

    def _initialize_base_locked(
        self,
        images: torch.Tensor,
        audio: Optional[Dict[str, Any]],
        fps: float,
        chunk_length: int,
    ) -> bool:
        T, H, W, C = images.shape
        fps = float(fps) if fps > 0 else 24.0
        chunk_length = max(16, int(chunk_length))
        total_chunks = math.ceil(T / chunk_length) if T > 0 else 0

        sig = _compute_tensor_signature(images, fps)
        aud_sig = _compute_audio_signature(audio)
        switched_from_video = bool(self.meta.get("source_video_path"))
        fps_changed = (round(float(self.meta.get("fps", 24.0)), 3) != round(fps, 3))
        prev_sig = str(self.meta.get("source_tensor_signature") or "")
        prev_aud_sig = str(self.meta.get("source_audio_signature") or "")
        content_changed = bool(prev_sig) and prev_sig != sig
        audio_changed = bool(prev_aud_sig) and prev_aud_sig != aud_sig

        tensor_changed = (
            self.master_frames is None
            or self.master_frames.shape != (T, H, W, C)
            or self.meta.get("total_frames") != T
            or switched_from_video
            or fps_changed
            or content_changed
        )
        chunk_len_changed = (self.meta.get("chunk_length") != chunk_length)
        chunks_structure_invalid = (
            not self.meta.get("chunks")
            or len(self.meta.get("chunks", [])) != total_chunks
            or any(
                c.get("start_frame") != idx * chunk_length or c.get("end_frame") != min(T, (idx + 1) * chunk_length)
                for idx, c in enumerate(self.meta.get("chunks", []))
            )
        )

        def _make_base_audio() -> Dict[str, Any]:
            if audio is not None and "waveform" in audio and "sample_rate" in audio:
                norm_aud = standardize_audio_dict(audio)
                sr = int(norm_aud["sample_rate"])
                w = norm_aud["waveform"].detach().to(device="cpu", dtype=torch.float32).clone()
                expected_samples = max(1, int(round(T / fps * sr)))
                if w.shape[-1] < expected_samples:
                    pad = torch.zeros(
                        (w.shape[0], w.shape[1], expected_samples - w.shape[-1]),
                        dtype=w.dtype,
                    )
                    w = torch.cat([w, pad], dim=-1)
                return {
                    "waveform": w,
                    "sample_rate": sr,
                }
            total_samples = int(round(T / fps * 44100))
            return {
                "waveform": torch.zeros((1, 2, max(1024, total_samples)), dtype=torch.float32),
                "sample_rate": 44100,
            }

        if tensor_changed:
            prev_meta = copy.deepcopy(self.meta)
            prev_master_frames = self.master_frames
            prev_master_audio = self.master_audio
            prev_base_frames = self._base_frames
            prev_base_audio = self._base_audio
            old_files = self._collect_all_asset_files()

            new_master_frames = images.detach().to(device="cpu", dtype=torch.float32).clone()
            new_master_audio = _make_base_audio()
            chunks = []
            for i in range(total_chunks):
                sf = i * chunk_length
                ef = min(T, sf + chunk_length)
                chunks.append({
                    "chunk_index": i,
                    "start_frame": sf,
                    "end_frame": ef,
                    "frame_count": ef - sf,
                    "status": "unprocessed",
                    "updated_at": 0.0,
                    "version": 0,
                })

            try:
                self.master_frames = new_master_frames
                self.master_audio = new_master_audio
                self._base_frames = new_master_frames.clone() if st_save is None else None
                self._base_audio = (
                    {"waveform": new_master_audio["waveform"].clone(), "sample_rate": int(new_master_audio["sample_rate"])}
                    if st_save is None else None
                )
                self.meta.update({
                    "source_video_path": "",
                    "source_tensor_signature": sig,
                    "source_audio_signature": aud_sig,
                    "total_frames": T,
                    "fps": round(fps, 3),
                    "width": W,
                    "height": H,
                    "chunk_length": chunk_length,
                    "total_chunks": total_chunks,
                    "chunks": chunks,
                    "edits": [],
                })
                self._update_gap_analysis()
                self.save_to_disk(base_frames_to_save=new_master_frames, base_audio_to_save=new_master_audio)
            except BaseException:
                self.meta = prev_meta
                self.master_frames = prev_master_frames
                self.master_audio = prev_master_audio
                self._base_frames = prev_base_frames
                self._base_audio = prev_base_audio
                raise

            self._cache_clear()
            keep_paths = set()
            if self.meta.get("master_tensor_file"):
                keep_paths.add(self._master_file_path())
            if self.meta.get("base_tensor_file"):
                keep_paths.add(self._base_file_path())
            self._delete_files_excluding(old_files, keep_paths)
            return True
        elif audio_changed or chunk_len_changed or chunks_structure_invalid:
            prev_master_audio = (
                {"waveform": self.master_audio["waveform"].clone(), "sample_rate": int(self.master_audio["sample_rate"])}
                if self.master_audio is not None and "waveform" in self.master_audio
                else None
            )
            prev_base_audio = self._base_audio
            prev_meta = copy.deepcopy(self.meta)
            base_frames_to_save = None
            base_audio_to_save = None
            try:
                if audio_changed:
                    new_base_audio = _make_base_audio()
                    new_master_audio = {
                        "waveform": new_base_audio["waveform"].clone(),
                        "sample_rate": int(new_base_audio["sample_rate"]),
                    }
                    master_sr = int(new_master_audio["sample_rate"])
                    master_wave = new_master_audio["waveform"]
                    for e in self._valid_edits(T):
                        p_aud = self._load_edit_patch_audio(e)
                        if p_aud is None or not isinstance(p_aud, dict) or "waveform" not in p_aud:
                            continue
                        norm_ed = standardize_audio_dict(p_aud)
                        src_sr = int(norm_ed["sample_rate"])
                        raw_w = norm_ed["waveform"].detach().to(device="cpu", dtype=torch.float32)
                        if master_wave.shape[1] == 1 and raw_w.shape[1] == 2:
                            master_wave = master_wave.repeat(1, 2, 1)
                            new_master_audio["waveform"] = master_wave
                        e_sf = max(0, min(T, int(e.get("start_frame", 0))))
                        e_ef = max(e_sf, min(T, int(e.get("end_frame", e_sf))))
                        s_start = int(round(e_sf / fps * master_sr))
                        s_end = int(round(e_ef / fps * master_sr))
                        seg_samples = max(0, s_end - s_start)
                        if seg_samples > 0:
                            if s_end > master_wave.shape[-1]:
                                pad = torch.zeros(
                                    (master_wave.shape[0], master_wave.shape[1], s_end - master_wave.shape[-1]),
                                    dtype=master_wave.dtype,
                                )
                                master_wave = torch.cat([master_wave, pad], dim=-1)
                                new_master_audio["waveform"] = master_wave
                            master_wave[..., s_start:s_end] = _resample_and_fit_audio_waveform(
                                raw_w, src_sr, master_sr, int(master_wave.shape[1]), seg_samples
                            )
                    self.master_audio = new_master_audio
                    self.meta["source_audio_signature"] = aud_sig
                    orig_base_frames, _ = self._load_base_slice(0, T)
                    if orig_base_frames is None:
                        orig_base_frames = images.detach().to(device="cpu", dtype=torch.float32)
                    base_frames_to_save = orig_base_frames
                    base_audio_to_save = new_base_audio
                    if st_save is None:
                        self._base_audio = new_base_audio
                if not prev_sig:
                    self.meta["source_tensor_signature"] = sig
                if not prev_aud_sig:
                    self.meta["source_audio_signature"] = aud_sig
                if chunk_len_changed or chunks_structure_invalid:
                    new_chunks = self._rebuild_chunks_grid(T, chunk_length)
                    self.meta.update({
                        "chunk_length": chunk_length,
                        "total_chunks": len(new_chunks),
                        "chunks": new_chunks,
                        "fps": round(fps, 3),
                        "width": W,
                        "height": H,
                        "total_frames": T,
                    })
                self._update_gap_analysis()
                self.save_to_disk(base_frames_to_save=base_frames_to_save, base_audio_to_save=base_audio_to_save)
            except BaseException:
                self.master_audio = prev_master_audio
                self._base_audio = prev_base_audio
                self.meta = prev_meta
                raise
            return True
        elif not prev_sig or not prev_aud_sig:
            if not prev_sig:
                self.meta["source_tensor_signature"] = sig
            if not prev_aud_sig:
                self.meta["source_audio_signature"] = aud_sig
            self.save_to_disk()
        return False

    def _update_gap_analysis(self):
        """Computes coverage and locates any unedited gaps using interval merging."""
        chunks = self.meta.get("chunks", [])
        total_frames = int(self.meta.get("total_frames", 0))
        if total_frames == 0 or not chunks:
            self.meta["gaps"] = []
            self.meta["coverage_ratio"] = 0.0
            self.meta["is_fully_assembled"] = False
            return

        valid_edits = self._valid_edits(total_frames)
        completed_intervals: List[Tuple[int, int]] = []
        if valid_edits:
            for e in valid_edits:
                sf = max(0, min(total_frames, int(e.get("start_frame", 0))))
                ef = max(sf, min(total_frames, int(e.get("end_frame", 0))))
                if ef > sf:
                    completed_intervals.append((sf, ef))
        elif not self.meta.get("edits"):
            for c in chunks:
                if c.get("status") == "completed":
                    sf = max(0, min(total_frames, int(c.get("start_frame", 0))))
                    ef = max(sf, min(total_frames, int(c.get("end_frame", 0))))
                    if ef > sf:
                        completed_intervals.append((sf, ef))

        merged = self._merged_intervals(completed_intervals)

        completed_frames = sum(e - s for s, e in merged)

        # Compute gaps in [0, total_frames]
        gaps = []
        curr = 0
        gap_idx = 0
        for s, e in merged:
            if s > curr:
                matched_idx = gap_idx
                for c in chunks:
                    if c.get("start_frame") == curr or (c.get("start_frame") <= curr < c.get("end_frame")):
                        matched_idx = c.get("chunk_index", gap_idx)
                        break
                gaps.append({
                    "chunk_index": matched_idx,
                    "start_frame": curr,
                    "end_frame": s,
                    "frame_count": s - curr,
                })
                gap_idx += 1
            curr = max(curr, e)
        if curr < total_frames:
            matched_idx = gap_idx
            for c in chunks:
                if c.get("start_frame") == curr or (c.get("start_frame") <= curr < c.get("end_frame")):
                    matched_idx = c.get("chunk_index", gap_idx)
                    break
            gaps.append({
                "chunk_index": matched_idx,
                "start_frame": curr,
                "end_frame": total_frames,
                "frame_count": total_frames - curr,
            })

        ratio = completed_frames / float(total_frames) if total_frames > 0 else 0.0
        self.meta["coverage_ratio"] = round(ratio, 4)
        self.meta["gaps"] = gaps
        self.meta["is_fully_assembled"] = (len(gaps) == 0 and ratio >= 0.999)

    def patch_chunk(
        self,
        chunk_index: int,
        start_frame: int,
        end_frame: int,
        edited_images: torch.Tensor,
        edited_audio: Optional[Dict[str, Any]] = None,
        seam_blend_frames: int = 2,
    ) -> Dict[str, Any]:
        """In-place replaces frames in the master video tensor or saves incremental chunk patch."""
        with self._lock:
            return self._patch_chunk_locked(
                chunk_index, start_frame, end_frame, edited_images, edited_audio, seam_blend_frames
            )

    def _patch_chunk_locked(
        self,
        chunk_index: int,
        start_frame: int,
        end_frame: int,
        edited_images: torch.Tensor,
        edited_audio: Optional[Dict[str, Any]] = None,
        seam_blend_frames: int = 2,
    ) -> Dict[str, Any]:
        if edited_images is None or edited_images.shape[0] == 0:
            raise ValueError("Cannot patch chunk with an empty image tensor")
        total_frames = int(self.meta.get("total_frames") or edited_images.shape[0])
        meta_w = int(self.meta.get("width") or 0)
        meta_h = int(self.meta.get("height") or 0)
        W = meta_w if meta_w > 0 else int(edited_images.shape[2])
        H = meta_h if meta_h > 0 else int(edited_images.shape[1])
        src_video = self.meta.get("source_video_path", "")

        start_frame = max(0, min(start_frame, total_frames))
        end_frame = max(start_frame, min(end_frame, total_frames))
        expected_len = end_frame - start_frame
        if expected_len <= 0:
            raise ValueError(f"Invalid patch frame range [{start_frame}, {end_frame}) for total_frames={total_frames}")

        if edited_images.shape[0] != expected_len:
            if edited_images.shape[0] > expected_len:
                edited_images = edited_images[:expected_len]
            else:
                pad_count = expected_len - edited_images.shape[0]
                last_frame = edited_images[-1:].repeat(pad_count, 1, 1, 1)
                edited_images = torch.cat([edited_images, last_frame], dim=0)

        patch_cpu = edited_images.detach().to(device="cpu", dtype=torch.float32).clone()

        # Spatial resolution matching:
        target_w = W if W > 0 else patch_cpu.shape[2]
        target_h = H if H > 0 else patch_cpu.shape[1]
        if patch_cpu.shape[1] != target_h or patch_cpu.shape[2] != target_w:
            logger.info(
                "[Timeline] Auto-resizing patch from (%d, %d) to match master timeline (%d, %d)",
                patch_cpu.shape[2], patch_cpu.shape[1], target_w, target_h
            )
            perm = patch_cpu.permute(0, 3, 1, 2)
            resized = torch.nn.functional.interpolate(
                perm,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False
            )
            patch_cpu = resized.permute(0, 2, 3, 1).contiguous().clamp(0.0, 1.0)

        blend = max(0, int(seam_blend_frames))
        if blend > 0 and expected_len > 0:
            blend = min(blend, expected_len // 2)

        if blend > 0:
            # Left seam: blend with edited frames immediately before start_frame (or fallback source frames)
            if start_frame > 0 and blend <= expected_len:
                orig_left = None
                if start_frame >= blend:
                    orig_left = self._load_edited_only_range(start_frame - blend, start_frame, target_h, target_w, cache=True)

                if orig_left is None:
                    if self.master_frames is not None and self.master_frames.shape[0] >= start_frame + blend:
                        orig_left = self.master_frames[start_frame:start_frame + blend]
                    elif src_video and os.path.isfile(src_video):
                        fps = float(self.meta.get("fps", 24.0))
                        try:
                            orig_left = extract_video_chunk_ffmpeg(
                                video_path=src_video,
                                start_frame=start_frame,
                                chunk_length=blend,
                                force_fps=fps,
                                target_width=target_w,
                                target_height=target_h,
                            )
                        except Exception as e:
                            logger.warning("[Timeline] Failed to extract seam blend frames from video: %s", e)

                if orig_left is not None and orig_left.shape[0] == blend:
                    t = torch.linspace(
                        math.pi / (blend + 1),
                        math.pi * blend / (blend + 1),
                        blend,
                        device="cpu",
                        dtype=torch.float32,
                    )
                    alpha = (0.5 - 0.5 * torch.cos(t)).view(blend, 1, 1, 1)
                    left_f = orig_left.to(device="cpu", dtype=torch.float32)
                    min_c = min(int(left_f.shape[-1]), int(patch_cpu.shape[-1]))
                    patch_cpu[:blend, ..., :min_c] = left_f[..., :min_c] * (1.0 - alpha) + patch_cpu[:blend, ..., :min_c] * alpha

            # Right seam: Only blend if frames immediately after end_frame are ALREADY edited.
            # NEVER blend into unedited video on the right, because that would force the chunk's tail to revert
            # to unedited video, destroying the reference frame for the next sequential chunk!
            if end_frame + blend <= total_frames and blend <= expected_len:
                orig_right = self._load_edited_only_range(end_frame, end_frame + blend, target_h, target_w, cache=True)
                if orig_right is None and self.master_frames is not None and self._is_range_covered(end_frame, end_frame + blend) and self.master_frames.shape[0] >= end_frame:
                    orig_right = self.master_frames[end_frame - blend:end_frame]

                if orig_right is not None and orig_right.shape[0] == blend:
                    t = torch.linspace(
                        math.pi / (blend + 1),
                        math.pi * blend / (blend + 1),
                        blend,
                        device="cpu",
                        dtype=torch.float32,
                    )
                    alpha = (0.5 + 0.5 * torch.cos(t)).view(blend, 1, 1, 1)
                    right_f = orig_right.to(device="cpu", dtype=torch.float32)
                    min_c = min(int(right_f.shape[-1]), int(patch_cpu.shape[-1]))
                    patch_cpu[-blend:, ..., :min_c] = right_f[..., :min_c] * (1.0 - alpha) + patch_cpu[-blend:, ..., :min_c] * alpha

        # Persist the absolute frame-range edit patch FIRST; any write error aborts before state mutation.
        edit_id = f"edit_{uuid.uuid4().hex[:12]}"
        edit_file = f"{edit_id}.safetensors"
        edit_path = self._save_edit_patch(edit_id, edit_file, patch_cpu, edited_audio)

        prev_meta = copy.deepcopy(self.meta)
        prev_master_frames = self.master_frames.clone() if self.master_frames is not None else None
        prev_master_audio = (
            {"waveform": self.master_audio["waveform"].clone(), "sample_rate": int(self.master_audio["sample_rate"])}
            if self.master_audio is not None and "waveform" in self.master_audio
            else None
        )
        shadowed_ids: List[str] = []
        shadowed_files: List[str] = []

        try:
            # If in tensor mode (self.master_frames is present), update self.master_frames in-place
            if self.master_frames is not None:
                if self.master_frames.shape[0] != total_frames:
                    if self.master_frames.shape[0] > total_frames:
                        self.master_frames = self.master_frames[:total_frames]
                    else:
                        pad_count = total_frames - self.master_frames.shape[0]
                        last_frame = self.master_frames[-1:].repeat(pad_count, 1, 1, 1)
                        self.master_frames = torch.cat([self.master_frames, last_frame], dim=0)
                if patch_cpu.shape[-1] > self.master_frames.shape[-1]:
                    self.master_frames[start_frame:end_frame] = patch_cpu[..., :self.master_frames.shape[-1]]
                elif patch_cpu.shape[-1] < self.master_frames.shape[-1]:
                    self.master_frames[start_frame:end_frame, ..., :patch_cpu.shape[-1]] = patch_cpu
                else:
                    self.master_frames[start_frame:end_frame] = patch_cpu

            # Audio handling for tensor mode
            fps = float(self.meta.get("fps", 24.0))
            if self.master_audio is not None and edited_audio is not None and isinstance(edited_audio, dict) and "waveform" in edited_audio:
                norm_edited = standardize_audio_dict(edited_audio)
                src_sr = int(norm_edited["sample_rate"])
                raw_wave = norm_edited["waveform"].detach().to(device="cpu", dtype=torch.float32)
                master_sr = int(self.master_audio.get("sample_rate", 44100))
                master_wave = self.master_audio["waveform"]
                if master_wave.shape[1] == 1 and raw_wave.shape[1] == 2:
                    master_wave = master_wave.repeat(1, 2, 1)
                    self.master_audio["waveform"] = master_wave
                s_start = int(round(start_frame / fps * master_sr))
                s_end = int(round(end_frame / fps * master_sr))
                target_samples = max(0, s_end - s_start)
                wave = _resample_and_fit_audio_waveform(
                    raw_wave, src_sr, master_sr, int(master_wave.shape[1]), target_samples
                )
                if target_samples > 0:
                    if s_end > master_wave.shape[-1]:
                        pad = torch.zeros(
                            (master_wave.shape[0], master_wave.shape[1], s_end - master_wave.shape[-1]),
                            dtype=master_wave.dtype,
                        )
                        master_wave = torch.cat([master_wave, pad], dim=-1)
                        self.master_audio["waveform"] = master_wave
                    master_wave[..., s_start:s_end] = wave

            now_ts = time.time()
            existing_edits = list(self.meta.get("edits", []))
            next_ver = max((int(e.get("version", 0)) for e in existing_edits), default=0) + 1
            new_edit: Dict[str, Any] = {
                "edit_id": edit_id,
                "file": edit_file,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "updated_at": now_ts,
                "version": next_ver,
            }

            kept_edits: List[Dict[str, Any]] = []
            for e in existing_edits:
                e_sf = int(e.get("start_frame", 0))
                e_ef = int(e.get("end_frame", e_sf))
                if e_sf >= start_frame and e_ef <= end_frame:
                    old_id = str(e.get("edit_id") or "")
                    if old_id:
                        shadowed_ids.append(old_id)
                    old_p = self._edit_patch_path(e)
                    if old_p:
                        shadowed_files.append(old_p)
                else:
                    kept_edits.append(e)
            kept_edits.append(new_edit)
            self.meta["edits"] = kept_edits

            # Keep display/scheduling grid bounds intact; only sync completion flags from edits.
            chunk_len = max(16, int(self.meta.get("chunk_length") or 124))
            self.meta["chunks"] = self._rebuild_chunks_grid(total_frames, chunk_len)
            self.meta["total_chunks"] = len(self.meta["chunks"])

            updated_chunk = None
            for c in self.meta["chunks"]:
                if c.get("start_frame") == start_frame and c.get("end_frame") == end_frame:
                    updated_chunk = c
                    break
            if updated_chunk is None:
                updated_chunk = {
                    "chunk_index": chunk_index,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "frame_count": expected_len,
                    "status": "completed",
                    "updated_at": now_ts,
                    "version": next_ver,
                }

            self._update_gap_analysis()
            self.save_to_disk()
        except BaseException:
            self.meta = prev_meta
            self.master_frames = prev_master_frames
            self.master_audio = prev_master_audio
            self._cache_pop(edit_id)
            if edit_path and os.path.exists(edit_path):
                try:
                    os.remove(edit_path)
                except OSError:
                    pass
            raise

        for old_id in shadowed_ids:
            self._cache_pop(old_id)
        for c in self.meta["chunks"]:
            if c.get("status") == "completed" and c["start_frame"] < end_frame and c["end_frame"] > start_frame:
                c_idx = c["chunk_index"]
                ov_s = max(start_frame, c["start_frame"])
                ov_e = min(end_frame, c["end_frame"])
                if ov_e > ov_s:
                    self._save_chunk_thumbnail(c_idx, patch_cpu[ov_s - start_frame:ov_e - start_frame])

        still_used = {self._edit_patch_path(e) for e in self.meta["edits"]}
        for p in shadowed_files:
            if p not in still_used and os.path.isfile(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        return updated_chunk

    def _save_chunk_thumbnail(self, chunk_index: int, patch_cpu: torch.Tensor):
        try:
            tl_dir = _get_timeline_dir(self.project_name)
            thumb_path = os.path.join(tl_dir, f"chunk_{chunk_index}_thumb.jpg")
            mid_idx = patch_cpu.shape[0] // 2
            mid_frame = patch_cpu[mid_idx].clamp(0.0, 1.0).numpy()
            img = Image.fromarray((mid_frame * 255).astype("uint8"))
            img.thumbnail((320, 180), Image.Resampling.BILINEAR)
            img.save(thumb_path, "JPEG", quality=85)
        except Exception as e:
            logger.debug("[Timeline] Failed to save chunk thumbnail: %s", e)

    def reset_chunk(self, chunk_index: int) -> bool:
        with self._lock:
            return self._reset_chunk_locked(chunk_index)

    def _reset_chunk_locked(self, chunk_index: int) -> bool:
        chunks = self.meta.get("chunks", [])
        found = any(c.get("chunk_index") == chunk_index for c in chunks)
        if not found:
            return False

        bounds = self._chunk_bounds(chunk_index)
        prev_meta = copy.deepcopy(self.meta)
        prev_master_frames = self.master_frames.clone() if self.master_frames is not None else None
        prev_master_audio = (
            {"waveform": self.master_audio["waveform"].clone(), "sample_rate": int(self.master_audio["sample_rate"])}
            if self.master_audio is not None and "waveform" in self.master_audio
            else None
        )
        created_records: List[Dict[str, Any]] = []
        removed_ids: List[str] = []
        obsolete_files: List[str] = []
        try:
            if bounds is not None:
                sf, ef = bounds
                remaining, created_records, removed_ids, obsolete_files = self._remove_range_from_edits(sf, ef)
                self.meta["edits"] = remaining
                if self.master_frames is not None and ef > sf:
                    base_frames, base_aud = self._load_base_slice(sf, ef)
                    if base_frames is not None and base_frames.shape[0] > 0:
                        target_len = min(ef, int(self.master_frames.shape[0])) - sf
                        if target_len > 0:
                            restored = base_frames[:target_len].to(device="cpu", dtype=self.master_frames.dtype)
                            self.master_frames[sf:sf + target_len] = restored
                    if self.master_audio is not None and "waveform" in self.master_audio and base_aud is not None and "waveform" in base_aud:
                        fps = max(float(self.meta.get("fps", 24.0)), 1e-4)
                        master_sr = int(self.master_audio.get("sample_rate", 44100))
                        master_wave = self.master_audio["waveform"]
                        s_start = max(0, int(round(sf / fps * master_sr)))
                        s_end = max(s_start, min(int(master_wave.shape[-1]), int(round(ef / fps * master_sr))))
                        seg_samples = s_end - s_start
                        if seg_samples > 0:
                            master_wave[..., s_start:s_end] = _resample_and_fit_audio_waveform(
                                base_aud["waveform"],
                                int(base_aud["sample_rate"]),
                                master_sr,
                                int(master_wave.shape[1]),
                                seg_samples,
                            )
            total_frames = int(self.meta.get("total_frames", 0))
            chunk_len = max(16, int(self.meta.get("chunk_length") or 124))
            self.meta["chunks"] = self._rebuild_chunks_grid(total_frames, chunk_len)
            self.meta["total_chunks"] = len(self.meta["chunks"])
            self._update_gap_analysis()
            self.save_to_disk()
        except BaseException:
            self.meta = prev_meta
            self.master_frames = prev_master_frames
            self.master_audio = prev_master_audio
            self._rollback_edit_records(created_records)
            raise

        self._cache_pop(f"chunk:{chunk_index}")
        for rid in removed_ids:
            self._cache_pop(rid)
        still_used = {self._edit_patch_path(e) for e in self.meta.get("edits", [])}
        for p in obsolete_files:
            if p not in still_used and os.path.isfile(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        legacy_patch = _get_chunk_patch_path(self.project_name, chunk_index)
        if legacy_patch not in still_used and os.path.isfile(legacy_patch):
            try:
                os.remove(legacy_patch)
            except OSError:
                pass
        thumb_path = os.path.join(_get_timeline_dir(self.project_name), f"chunk_{chunk_index}_thumb.jpg")
        if os.path.isfile(thumb_path):
            try:
                os.remove(thumb_path)
            except OSError:
                pass
        return True

    def reset_project(self):
        with self._lock:
            return self._reset_project_locked()

    def _reset_project_locked(self):
        prev_meta = copy.deepcopy(self.meta)
        prev_master_frames = self.master_frames
        prev_master_audio = self.master_audio
        prev_base_frames = self._base_frames
        prev_base_audio = self._base_audio
        old_files = self._collect_all_asset_files()
        try:
            for c in self.meta.get("chunks", []):
                c["status"] = "unprocessed"
                c["updated_at"] = 0.0
                c["version"] = 0
            self.master_frames = None
            self.master_audio = None
            self._base_frames = None
            self._base_audio = None
            self.meta["edits"] = []
            self.meta["master_tensor_file"] = ""
            self.meta["base_tensor_file"] = ""
            self._update_gap_analysis()
            self.save_to_disk()
        except BaseException:
            self.meta = prev_meta
            self.master_frames = prev_master_frames
            self.master_audio = prev_master_audio
            self._base_frames = prev_base_frames
            self._base_audio = prev_base_audio
            raise
        self._cache_clear()
        self._delete_files_excluding(old_files)

    def get_previous_reference_frames(
        self,
        start_frame: int,
        ref_frames_count: int = 16,
        first_chunk_mode: str = "Current Chunk First Frame (当前片段首帧)",
        current_chunk_images: Optional[torch.Tensor] = None,
        optional_first_frame_ref: Optional[torch.Tensor] = None,
        optional_prev_chunk_result: Optional[torch.Tensor] = None,
        target_width: int = 0,
        target_height: int = 0,
        force_fps: float = 24.0,
        base_images: Optional[torch.Tensor] = None,
        return_all: bool = False,
    ) -> Any:
        """Extracts reference frames preceding start_frame for both original video and LLM-edited results.

        If return_all is True:
            Returns (smart_last_f, smart_ref_frames, edited_last_f, orig_last_f, edited_ref_frames, orig_ref_frames, is_edited)
        If return_all is False (default for direct callers):
            Returns (smart_last_f, smart_ref_frames, is_edited)
        """
        with self._lock:
            return self._get_previous_reference_frames_locked(
                start_frame=start_frame,
                ref_frames_count=ref_frames_count,
                first_chunk_mode=first_chunk_mode,
                current_chunk_images=current_chunk_images,
                optional_first_frame_ref=optional_first_frame_ref,
                optional_prev_chunk_result=optional_prev_chunk_result,
                target_width=target_width,
                target_height=target_height,
                force_fps=force_fps,
                base_images=base_images,
                return_all=return_all,
            )

    def _get_previous_reference_frames_locked(
        self,
        start_frame: int,
        ref_frames_count: int = 16,
        first_chunk_mode: str = "Current Chunk First Frame (当前片段首帧)",
        current_chunk_images: Optional[torch.Tensor] = None,
        optional_first_frame_ref: Optional[torch.Tensor] = None,
        optional_prev_chunk_result: Optional[torch.Tensor] = None,
        target_width: int = 0,
        target_height: int = 0,
        force_fps: float = 24.0,
        base_images: Optional[torch.Tensor] = None,
        return_all: bool = False,
    ) -> Any:
        N = max(1, int(ref_frames_count))

        # Determine target spatial resolution
        if current_chunk_images is not None and current_chunk_images.ndim == 4:
            H, W = int(current_chunk_images.shape[1]), int(current_chunk_images.shape[2])
        else:
            H = target_height if target_height > 0 else int(self.meta.get("height") or 1080)
            W = target_width if target_width > 0 else int(self.meta.get("width") or 1920)
        H = max(16, (H // 2) * 2)
        W = max(16, (W // 2) * 2)

        def _standardize(t: Any, out_h: int, out_w: int) -> torch.Tensor:
            if not isinstance(t, torch.Tensor):
                return torch.zeros((1, out_h, out_w, 3), dtype=torch.float32)
            t = t.detach().to(device="cpu", dtype=torch.float32)
            if t.ndim == 3:
                t = t.unsqueeze(0)
            elif t.ndim == 4 and t.shape[-1] != 3 and t.shape[1] == 3:
                t = t.permute(0, 2, 3, 1)
            if t.shape[1] != out_h or t.shape[2] != out_w:
                perm = t.permute(0, 3, 1, 2)
                resized = torch.nn.functional.interpolate(
                    perm, size=(out_h, out_w), mode="bilinear", align_corners=False
                )
                t = resized.permute(0, 2, 3, 1).contiguous()
            return t.clamp(0.0, 1.0)

        # -------------------------------------------------------------
        # 1. Extract strictly ORIGINAL video reference frames
        # -------------------------------------------------------------
        e_prev = int(start_frame)
        s_prev = max(0, e_prev - N)
        k_len = max(1, e_prev - s_prev)
        orig_raw: Optional[torch.Tensor] = None

        if base_images is not None and isinstance(base_images, torch.Tensor):
            if start_frame <= 0:
                orig_raw = base_images[0:1].clone()
            else:
                orig_raw = base_images[s_prev:e_prev].clone()
        elif start_frame <= 0:
            if current_chunk_images is not None and current_chunk_images.shape[0] > 0:
                orig_raw = current_chunk_images[0:1].clone()
            else:
                src_video = self.meta.get("source_video_path", "")
                if src_video and os.path.isfile(src_video):
                    try:
                        fps = float(self.meta.get("fps", force_fps) or force_fps)
                        orig_raw = extract_video_chunk_ffmpeg(
                            video_path=src_video,
                            start_frame=0,
                            chunk_length=1,
                            force_fps=fps,
                            target_width=W,
                            target_height=H,
                        )
                    except Exception as e:
                        logger.warning("[Timeline] Failed to extract chunk 0 orig frame: %s", e)
            if orig_raw is None:
                orig_raw = torch.zeros((1, H, W, 3), dtype=torch.float32)
        else:
            src_video = self.meta.get("source_video_path", "")
            if src_video and os.path.isfile(src_video):
                fps = float(self.meta.get("fps", force_fps) or force_fps)
                try:
                    orig_raw = extract_video_chunk_ffmpeg(
                        video_path=src_video,
                        start_frame=s_prev,
                        chunk_length=k_len,
                        force_fps=fps,
                        target_width=W,
                        target_height=H,
                    )
                except Exception as e:
                    logger.warning("[Timeline] Failed to extract orig prev reference frames: %s", e)
            elif self.master_frames is not None and self.master_frames.shape[0] >= e_prev:
                orig_raw = self.master_frames[s_prev:e_prev].clone()
            elif current_chunk_images is not None and current_chunk_images.shape[0] > 0:
                orig_raw = current_chunk_images[0:1].repeat(k_len, 1, 1, 1)

            if orig_raw is None:
                orig_raw = torch.zeros((k_len, H, W, 3), dtype=torch.float32)

        orig_raw = _standardize(orig_raw, H, W)
        if orig_raw.shape[0] < N:
            pad = orig_raw[0:1].repeat(N - orig_raw.shape[0], 1, 1, 1)
            orig_seq_f = torch.cat([pad, orig_raw], dim=0)
        else:
            orig_seq_f = orig_raw[-N:].clone()
        orig_last_f = orig_seq_f[-1:].clone()

        # -------------------------------------------------------------
        # 2. Extract EDITED reference frames (from LLM result)
        # -------------------------------------------------------------
        is_edited = False
        edited_raw: Optional[torch.Tensor] = None

        # Priority 2A: Explicit user-connected previous chunk result
        if optional_prev_chunk_result is not None and isinstance(optional_prev_chunk_result, torch.Tensor) and optional_prev_chunk_result.numel() > 0:
            res_std = _standardize(optional_prev_chunk_result, H, W)
            if res_std.shape[0] >= k_len:
                edited_raw = res_std[-k_len:].clone()
            else:
                edited_raw = res_std.clone()
            is_edited = True

        # Priority 2B: In session edit storage or master frames
        if edited_raw is None and start_frame > 0:
            total_frames = int(self.meta.get("total_frames", 0))
            valid_edits = self._valid_edits(total_frames)
            merged_edits = self._merged_intervals([
                (
                    max(0, min(total_frames, int(e["start_frame"]))) if total_frames > 0 else int(e["start_frame"]),
                    max(0, min(total_frames, int(e["end_frame"]))) if total_frames > 0 else int(e["end_frame"]),
                )
                for e in valid_edits
            ])
            covering = next(((ms, me) for ms, me in merged_edits if ms <= (e_prev - 1) < me), None)
            if covering is not None:
                is_edited = True
                if self.master_frames is not None and self.master_frames.shape[0] >= e_prev:
                    edited_raw = self.master_frames[s_prev:e_prev].clone()
                else:
                    ed_s = max(s_prev, covering[0])
                    edited_raw = self._load_edited_only_range(ed_s, e_prev, H, W, cache=True)
            else:
                for c in self.meta.get("chunks", []):
                    if c.get("start_frame", -1) <= (e_prev - 1) < c.get("end_frame", -1) and c.get("status") == "completed":
                        is_edited = True
                        if self.master_frames is not None and self.master_frames.shape[0] >= e_prev:
                            edited_raw = self.master_frames[s_prev:e_prev].clone()
                        break

        # Fallback for edited frames if not edited or first chunk
        if edited_raw is not None and is_edited:
            edited_raw = _standardize(edited_raw, H, W)
            if edited_raw.shape[0] < N:
                pad = edited_raw[0:1].repeat(N - edited_raw.shape[0], 1, 1, 1)
                edited_seq_f = torch.cat([pad, edited_raw], dim=0)
            else:
                edited_seq_f = edited_raw[-N:].clone()
            edited_last_f = edited_seq_f[-1:].clone()
        else:
            # Graceful fallback when chunk result is not yet available
            is_edited = False
            if optional_first_frame_ref is not None:
                ref_t = _standardize(optional_first_frame_ref, H, W)
                edited_last_f = ref_t[-1:].clone()
                if ref_t.shape[0] >= N:
                    edited_seq_f = ref_t[-N:].clone()
                else:
                    pad = ref_t[0:1].repeat(N - ref_t.shape[0], 1, 1, 1)
                    edited_seq_f = torch.cat([pad, ref_t], dim=0)
            elif "Black" in str(first_chunk_mode) or "Zero" in str(first_chunk_mode):
                edited_last_f = torch.zeros((1, H, W, 3), dtype=torch.float32)
                edited_seq_f = torch.zeros((N, H, W, 3), dtype=torch.float32)
            else:
                edited_last_f = orig_last_f.clone()
                edited_seq_f = orig_seq_f.clone()

        # -------------------------------------------------------------
        # 3. Construct SMART reference frames (preserving backward-compatibility)
        # -------------------------------------------------------------
        if is_edited:
            smart_last_f = edited_last_f.clone()
            smart_seq_f = edited_seq_f.clone()
        elif optional_first_frame_ref is not None and start_frame <= 0:
            smart_last_f = edited_last_f.clone()
            smart_seq_f = edited_seq_f.clone()
        elif ("Black" in str(first_chunk_mode) or "Zero" in str(first_chunk_mode)) and start_frame <= 0:
            smart_last_f = edited_last_f.clone()
            smart_seq_f = edited_seq_f.clone()
        else:
            smart_last_f = orig_last_f.clone()
            smart_seq_f = orig_seq_f.clone()

        if return_all:
            return smart_last_f, smart_seq_f, edited_last_f, orig_last_f, edited_seq_f, orig_seq_f, is_edited
        return smart_last_f, smart_seq_f, is_edited

    def get_assembled_frames(self) -> torch.Tensor:
        """Assembles and returns long video frames [T, H, W, 3] on-demand without growing cache."""
        with self._lock:
            if self.master_frames is not None:
                return self.master_frames

            total_frames = int(self.meta.get("total_frames", 0))
            W = int(self.meta.get("width") or 1920)
            H = int(self.meta.get("height") or 1080)
            if total_frames <= 0:
                return torch.zeros((1, H, W, 3), dtype=torch.float32)

            step = max(16, int(self.meta.get("chunk_length") or 124))
            assembled = []
            for sf in range(0, total_frames, step):
                ef = min(total_frames, sf + step)
                chunk_u8 = self._compose_range_frames_u8(sf, ef, H, W, cache=False)
                assembled.append(chunk_u8.float() / 255.0)

            if assembled:
                return torch.cat(assembled, dim=0)
            return torch.zeros((total_frames, H, W, 3), dtype=torch.float32)


@project_locked
def get_or_create_timeline_session(project_name: str) -> TimelineSession:
    global _SESSION_CACHE_ROOT
    p_name = (project_name or "Video_Edit_Project").strip()
    with _SESSION_CACHE_LOCK:
        # The library directory is read from clip_bin_config.json, so it can
        # change while the server is running.  Cached sessions belong to the
        # root they were loaded from; drop them when that root changes.
        root = get_bin_root(ensure=False)
        if _SESSION_CACHE_ROOT != root:
            _SESSION_CACHE.clear()
            _SESSION_CACHE_ROOT = root
        if p_name not in _SESSION_CACHE:
            _SESSION_CACHE[p_name] = TimelineSession(p_name)
        return _SESSION_CACHE[p_name]


def slice_video_and_audio(
    project_name: str,
    video_file: Optional[str] = None,
    images: Optional[torch.Tensor] = None,
    audio: Optional[Dict[str, Any]] = None,
    fps: float = 24.0,
    chunk_length: int = 124,
    chunk_index: int = 0,
    slice_mode: str = "Auto Chunk Grid (网格切分)",
    custom_start_frame: int = 0,
    custom_end_frame: int = 124,
    target_width: int = 0,
    target_height: int = 0,
    prev_ref_frames_count: int = 16,
    first_chunk_ref_mode: str = "Current Chunk First Frame (当前片段首帧)",
    optional_first_frame_ref: Optional[torch.Tensor] = None,
    optional_prev_chunk_result: Optional[torch.Tensor] = None,
    return_ref_frames: bool = False,
) -> Any:
    """Smart slicing supporting both direct lazy video file decoding and pre-loaded image tensors."""
    session = get_or_create_timeline_session(project_name)
    # Local workflow nodes retain their explicit file-path input capability.
    # HTTP handlers use the resolver's restricted default instead.
    resolved_video_path = resolve_video_path(video_file, allow_external=True) if video_file else ""

    # Mode 1: Lazy direct video file loading (Zero RAM/VRAM explosion)
    if images is None and resolved_video_path:
        session.initialize_from_video_file(
            video_path=resolved_video_path,
            force_fps=fps,
            chunk_length=chunk_length,
            target_width=target_width,
            target_height=target_height,
        )
        total_frames = session.meta.get("total_frames", 124)
        effective_fps = float(session.meta.get("fps", 24.0))
        chunk_length = max(16, int(chunk_length))

        # Calculate frame window
        if "Custom Range" in slice_mode:
            start_frame = max(0, min(int(custom_start_frame), total_frames - 1))
            end_frame = max(start_frame + 1, min(int(custom_end_frame), total_frames))
            effective_chunk_idx = chunk_index
        elif "Next Unedited" in slice_mode:
            gaps = session.meta.get("gaps", [])
            if gaps:
                chosen = gaps[0]
                start_frame = int(chosen["start_frame"])
                end_frame = min(int(chosen["end_frame"]), start_frame + chunk_length)
                effective_chunk_idx = chosen["chunk_index"]
            else:
                raise ValueError(
                    f"Project '{session.project_name}' is already 100% assembled with no remaining unedited gaps. "
                    "Switch slice_mode to 'Auto Chunk Grid' or 'Custom Range' to re-edit a specific range."
                )
        else:
            effective_chunk_idx = max(0, int(chunk_index))
            start_frame = effective_chunk_idx * chunk_length
            if start_frame >= total_frames:
                effective_chunk_idx = max(0, math.ceil(total_frames / chunk_length) - 1)
                start_frame = effective_chunk_idx * chunk_length
            end_frame = min(total_frames, start_frame + chunk_length)

        cur_len = max(1, end_frame - start_frame)
        chunk_images = extract_video_chunk_ffmpeg(
            video_path=resolved_video_path,
            start_frame=start_frame,
            chunk_length=cur_len,
            force_fps=effective_fps,
            target_width=session.meta.get("width", target_width),
            target_height=session.meta.get("height", target_height),
        )
        chunk_raw_audio = extract_audio_chunk_ffmpeg(
            video_path=resolved_video_path,
            start_frame=start_frame,
            chunk_length=cur_len,
            force_fps=effective_fps,
        )
        dur_samples = int(round(cur_len / effective_fps * 44100))
        chunk_audio = standardize_audio_dict(chunk_raw_audio, default_sr=44100, fallback_samples=dur_samples)

        slice_context = {
            "project_name": session.project_name,
            "source_video_path": resolved_video_path,
            "chunk_index": effective_chunk_idx,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "frame_count": chunk_images.shape[0],
            "chunk_length": chunk_length,
            "total_frames": total_frames,
            "fps": effective_fps,
            "width": chunk_images.shape[2],
            "height": chunk_images.shape[1],
            "timestamp": time.time(),
        }

    # Mode 2: Ingest from connected PyTorch Tensor
    elif images is not None:
        session.initialize_base(images, audio, fps, chunk_length)
        total_frames = images.shape[0]
        effective_fps = float(fps) if fps > 0 else 24.0
        chunk_length = max(16, int(chunk_length))

        if "Custom Range" in slice_mode:
            start_frame = max(0, min(int(custom_start_frame), total_frames - 1))
            end_frame = max(start_frame + 1, min(int(custom_end_frame), total_frames))
            effective_chunk_idx = chunk_index
        elif "Next Unedited" in slice_mode:
            gaps = session.meta.get("gaps", [])
            if gaps:
                chosen = gaps[0]
                start_frame = int(chosen["start_frame"])
                end_frame = min(int(chosen["end_frame"]), start_frame + chunk_length)
                effective_chunk_idx = chosen["chunk_index"]
            else:
                raise ValueError(
                    f"Project '{session.project_name}' is already 100% assembled with no remaining unedited gaps. "
                    "Switch slice_mode to 'Auto Chunk Grid' or 'Custom Range' to re-edit a specific range."
                )
        else:
            effective_chunk_idx = max(0, int(chunk_index))
            start_frame = effective_chunk_idx * chunk_length
            if start_frame >= total_frames:
                effective_chunk_idx = max(0, math.ceil(total_frames / chunk_length) - 1)
                start_frame = effective_chunk_idx * chunk_length
            end_frame = min(total_frames, start_frame + chunk_length)

        chunk_images = images[start_frame:end_frame].clone()
        dur_samples = int(round((end_frame - start_frame) / effective_fps * 44100))
        if audio is not None and "waveform" in audio and "sample_rate" in audio:
            norm_in = standardize_audio_dict(audio)
            sr = int(norm_in["sample_rate"])
            waveform = norm_in["waveform"]
            sample_start = int(round(start_frame / effective_fps * sr))
            sample_end = int(round(end_frame / effective_fps * sr))
            sample_start = max(0, min(sample_start, waveform.shape[-1]))
            sample_end = max(sample_start, min(sample_end, waveform.shape[-1]))
            sliced_wave = waveform[..., sample_start:sample_end].clone()
            chunk_audio = standardize_audio_dict({"waveform": sliced_wave, "sample_rate": sr}, default_sr=sr, fallback_samples=dur_samples)
        else:
            chunk_audio = standardize_audio_dict(None, default_sr=44100, fallback_samples=dur_samples)

        slice_context = {
            "project_name": session.project_name,
            "source_video_path": resolved_video_path,
            "chunk_index": effective_chunk_idx,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "frame_count": end_frame - start_frame,
            "chunk_length": chunk_length,
            "total_frames": total_frames,
            "fps": effective_fps,
            "width": images.shape[2],
            "height": images.shape[1],
            "timestamp": time.time(),
        }
    else:
        raise ValueError("Either 'video_file' or 'images' input must be provided to MiniMaxVideoChunkSlicer")

    # Extract previous reference frames (single tail frame & multi-frame sequence)
    (
        prev_last_frame,
        prev_ref_frames,
        prev_edited_last_frame,
        prev_orig_last_frame,
        prev_edited_ref_frames,
        prev_orig_ref_frames,
        is_prev_edited,
    ) = session.get_previous_reference_frames(
        start_frame=start_frame,
        ref_frames_count=prev_ref_frames_count,
        first_chunk_mode=first_chunk_ref_mode,
        current_chunk_images=chunk_images,
        optional_first_frame_ref=optional_first_frame_ref,
        optional_prev_chunk_result=optional_prev_chunk_result,
        target_width=session.meta.get("width", target_width),
        target_height=session.meta.get("height", target_height),
        force_fps=effective_fps,
        base_images=images,
        return_all=True,
    )

    slice_context["prev_ref_info"] = {
        "has_prev_chunk": bool(start_frame > 0),
        "is_edited": bool(is_prev_edited),
        "prev_frame_index": max(0, start_frame - 1),
        "ref_frames_count": int(prev_ref_frames.shape[0]),
        "source": "session_patch (edited)" if is_prev_edited else ("base_video" if start_frame > 0 else "first_chunk_fallback"),
    }

    total_chunks = session.meta.get("total_chunks", 1)
    duration_sec = (end_frame - start_frame) / effective_fps
    total_duration = total_frames / effective_fps
    cov = session.meta.get("coverage_ratio", 0.0) * 100
    info_text = (
        f"🎬 [{session.project_name}] Chunk #{effective_chunk_idx + 1}/{total_chunks} "
        f"(Frames: {start_frame}~{end_frame}, {duration_sec:.2f}s/{total_duration:.2f}s) | "
        f"全片完成度: {cov:.1f}%"
    )
    if start_frame > 0:
        if is_prev_edited:
            info_text += f" | 🔗 上段成果尾帧: 帧 #{start_frame - 1} (已加载大模型成果 ✅)"
        else:
            info_text += f" | ⚠️ 上段成果尾帧: 尚未回填成果 (已平稳回退)"
        info_text += f" | 🎞️ 上段原片尾帧: 原始帧 #{start_frame - 1}"
    else:
        info_text += f" | 🔗 上段参考: 首段第0帧"

    if return_ref_frames:
        return (
            chunk_images,
            chunk_audio,
            slice_context,
            info_text,
            prev_last_frame,
            prev_ref_frames,
            prev_edited_last_frame,
            prev_orig_last_frame,
            prev_edited_ref_frames,
            prev_orig_ref_frames,
        )

    return chunk_images, chunk_audio, slice_context, info_text


def render_timeline_indicator_image(
    session: TimelineSession,
    active_chunk_idx: int,
    active_start: int,
    active_end: int,
    width: int = 768,
    height: int = 128,
) -> torch.Tensor:
    """Renders a standalone visual timeline preview card for ComfyUI canvas inspection."""
    img = Image.new("RGB", (width, height), color=(20, 22, 29))
    draw = ImageDraw.Draw(img)

    total_frames = max(1, session.meta.get("total_frames", 1))
    fps = session.meta.get("fps", 24.0)
    chunks = session.meta.get("chunks", [])

    cov = session.meta.get("coverage_ratio", 0.0) * 100
    gaps_count = len(session.meta.get("gaps", []))
    src_title = os.path.basename(session.meta.get("source_video_path", "")) or session.project_name
    header_str = (
        f"[{src_title}] {total_frames} Frames ({total_frames/fps:.1f}s) | "
        f"Progress: {cov:.0f}%"
    )
    if gaps_count > 0:
        header_str += f" | ⚠️ {gaps_count} 处未完成"
    else:
        header_str += " | ✅ 全部已就绪"
    draw.text((16, 12), header_str, fill=(226, 232, 240))

    track_x = 16
    track_y = 44
    track_w = width - 32
    track_h = 42

    draw.rectangle([track_x, track_y, track_x + track_w, track_y + track_h], fill=(30, 41, 59), outline=(51, 65, 85))

    for c in chunks:
        sf = c["start_frame"]
        ef = c["end_frame"]
        x1 = track_x + int((sf / total_frames) * track_w)
        x2 = track_x + max(x1 + 2, int((ef / total_frames) * track_w))
        status = c.get("status", "unprocessed")
        c_idx = c.get("chunk_index", -1)
        is_active = (c_idx == active_chunk_idx)

        if status == "completed":
            fill_color = (22, 163, 74) if not is_active else (34, 197, 94)
            outline_color = (134, 239, 172) if is_active else (21, 128, 61)
        else:
            fill_color = (71, 85, 105) if not is_active else (234, 179, 8)
            outline_color = (250, 204, 21) if is_active else (51, 65, 85)

        draw.rectangle([x1, track_y + 2, x2 - 1, track_y + track_h - 2], fill=fill_color, outline=outline_color)
        if (x2 - x1) > 28:
            draw.text((x1 + 4, track_y + 12), f"#{c_idx}", fill=(255, 255, 255))

    ax1 = track_x + int((active_start / total_frames) * track_w)
    ax2 = track_x + max(ax1 + 2, int((active_end / total_frames) * track_w))
    draw.rectangle([ax1, track_y - 2, ax2 - 1, track_y + track_h + 2], outline=(250, 204, 21), width=2)

    draw.rectangle([16, height - 26, 26, height - 16], fill=(22, 163, 74))
    draw.text((32, height - 28), "已编辑 (Completed)", fill=(148, 163, 184))

    draw.rectangle([170, height - 26, 180, height - 16], fill=(71, 85, 105))
    draw.text((186, height - 28), "原片 (Unprocessed)", fill=(148, 163, 184))

    draw.rectangle([320, height - 26, 330, height - 16], fill=(234, 179, 8))
    draw.text((336, height - 28), "当前选中 (Active)", fill=(148, 163, 184))

    return pil_to_tensor(img)


def export_master_to_video_file(
    project_name: str,
    output_dir: Optional[str] = None,
    filename: Optional[str] = None,
    crf: int = 18,
    preset: str = "fast",
) -> Dict[str, Any]:
    """Exports the full assembled master video and audio directly to an H.264/AAC MP4 file.

    Zero-loss pipeline: streams frames and audio directly into FFmpeg without extra ComfyUI nodes.
    """
    session = get_or_create_timeline_session(project_name)
    with session._lock:
        has_completed_chunk = bool(session._valid_edits(int(session.meta.get("total_frames", 0)))) or any(
            c.get("status") == "completed" for c in session.meta.get("chunks", [])
        )
        has_master = session.master_frames is not None
        if not has_completed_chunk and not has_master:
            raise ValueError(f"Project '{project_name}' has no assembled frames to export. Please run at least one chunk first.")

        if output_dir is None:
            try:
                import folder_paths
                output_dir = folder_paths.get_output_directory()
            except Exception:
                output_dir = "output"

        os.makedirs(output_dir, exist_ok=True)

        fps = float(session.meta.get("fps", 24.0))
        if session.master_frames is not None:
            total_frames = int(session.master_frames.shape[0])
            H = int(session.master_frames.shape[1])
            W = int(session.master_frames.shape[2])
        else:
            total_frames = int(session.meta.get("total_frames", 0))
            W = int(session.meta.get("width") or 1920)
            H = int(session.meta.get("height") or 1080)

        W = max(16, (W // 2) * 2)
        H = max(16, (H // 2) * 2)

        if not filename:
            safe_p = "".join(c for c in project_name if c.isalnum() or c in ("-", "_")).strip() or "Video"
            ts = time.strftime("%Y%m%d_%H%M%S")
            filename = f"{safe_p}_assembled_{ts}.mp4"

        out_path = os.path.join(output_dir, filename)
        temp_out = os.path.join(output_dir, f"._tmp_export_{uuid.uuid4().hex}.mp4")

        ffmpeg = get_ffmpeg_path()
        if not ffmpeg:
            raise RuntimeError("ffmpeg executable not found in PATH or environment")

        # Audio handling: compose master/source audio with any edited chunk patch audio
        export_audio = session.get_assembled_audio()
        has_audio = export_audio is not None and "waveform" in export_audio

        temp_wav = None

        try:
            cmd = [
                ffmpeg, "-y",
                "-v", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-s", f"{W}x{H}",
                "-pix_fmt", "rgb24",
                "-r", f"{fps}",
                "-i", "pipe:0",
            ]

            if has_audio and export_audio is not None:
                try:
                    import wave
                    sr = int(export_audio.get("sample_rate", 44100))
                    wave_t = export_audio["waveform"].detach().cpu().float()
                    if wave_t.ndim == 1:
                        wave_t = wave_t.unsqueeze(0)
                    elif wave_t.ndim == 3:
                        wave_t = wave_t.squeeze(0)
                    n_channels = int(wave_t.shape[0])

                    temp_wav = os.path.join(output_dir, f"_temp_export_{uuid.uuid4().hex}.wav")
                    audio_np = np.clip(wave_t.numpy(), -1.0, 1.0)
                    audio_int16 = (audio_np * 32767.0).astype(np.int16)
                    pcm_bytes = np.ascontiguousarray(audio_int16.T).tobytes()

                    with wave.open(temp_wav, "wb") as wf:
                        wf.setnchannels(n_channels)
                        wf.setsampwidth(2)
                        wf.setframerate(sr)
                        wf.writeframes(pcm_bytes)

                    cmd.extend(["-i", temp_wav, "-c:a", "aac", "-b:a", "192k", "-shortest"])
                except Exception as e:
                    logger.warning("[Export Video] Audio processing failed, exporting video only: %s", e)
                    has_audio = False

            cmd.extend([
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", str(crf),
                "-preset", preset,
                temp_out
            ])

            with tempfile.TemporaryFile() as errors:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=errors,
                )
                try:
                    # Mode A: Master frames already present in RAM (tensor mode)
                    if session.master_frames is not None:
                        frames = session.master_frames
                        n_frames = int(frames.shape[0])
                        for start in range(0, n_frames, 16):
                            raw_chunk = frames[start:start + 16]
                            chunk_u8 = session._fit_frames_u8(raw_chunk, int(raw_chunk.shape[0]), H, W)
                            proc.stdin.write(memoryview(chunk_u8.numpy()).cast("B"))
                    # Mode B: Stream chunk-by-chunk from edits and source video (zero cache growth!)
                    else:
                        step = max(16, int(session.meta.get("chunk_length") or 124))
                        for sf in range(0, total_frames, step):
                            ef = min(total_frames, sf + step)
                            chunk_u8 = session._compose_range_frames_u8(sf, ef, H, W, cache=False)
                            proc.stdin.write(memoryview(chunk_u8.contiguous().numpy()).cast("B"))

                    proc.stdin.close()
                    proc.wait()
                except BaseException:
                    try:
                        if proc.stdin:
                            proc.stdin.close()
                    except (OSError, ValueError):
                        pass
                    finally:
                        proc.kill()
                        proc.wait()
                    raise

                if proc.returncode != 0:
                    errors.seek(0)
                    stderr_data = errors.read()
                    err = stderr_data.decode("utf-8", errors="replace")
                    raise RuntimeError(f"FFmpeg export failed: {err}")

            os.replace(temp_out, out_path)
            temp_out = None
            dur = total_frames / max(fps, 1e-4)
            file_size = os.path.getsize(out_path) if os.path.isfile(out_path) else 0

            return {
                "success": True,
                "file_name": filename,
                "file_path": out_path,
                "duration": round(dur, 2),
                "total_frames": total_frames,
                "fps": fps,
                "width": W,
                "height": H,
                "file_size_mb": round(file_size / (1024 * 1024), 2),
                "has_audio": has_audio,
            }
        finally:
            if temp_out and os.path.isfile(temp_out):
                try:
                    os.remove(temp_out)
                except OSError:
                    pass
            if temp_wav and os.path.isfile(temp_wav):
                try:
                    os.remove(temp_wav)
                except OSError:
                    pass

