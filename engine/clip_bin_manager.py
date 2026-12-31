"""Engine for MiniMax H3 Clip Bin - Media Pool and Visual Asset Management.

Provides:
- Self-contained clip asset packaging (Latent, First/Tail keyframes, Preview composite, Metadata).
- Project indexing with per-project thread locks and atomic JSON writes.
- Rich search, filtering (star ratings, tags, timestamps), and lineage tracking.
- Zero-VAE-cost image frame loading and placeholder generation.
"""

import os
import json
import time
import glob
import logging
import shutil
import subprocess
import wave
import tempfile
import threading
import inspect
from functools import wraps
from dataclasses import dataclass, asdict, field
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

import torch
from .video_path_security import VIDEO_EXTENSIONS
from .continuation_state import PASS1_VIDEO_KEY, encode_state, decode_state
from .clip_bin_storage import get_bin_root

PASS2_LATENT_FILENAME = "pass2_latent.safetensors"
try:
    import numpy as np
except ImportError:
    np = None
from PIL import Image, ImageDraw, ImageFont


try:
    from safetensors.torch import load_file as st_load, save_file as st_save
except ImportError:
    st_load = None
    st_save = None

logger = logging.getLogger("minimax_clip_bin")


_project_locks = {}
_project_locks_guard = threading.Lock()


def project_locked(fn):
    """Serialize each project's read-modify-write operations within ComfyUI."""
    signature = inspect.signature(fn)

    @wraps(fn)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        key = os.path.normcase(os.path.realpath(get_project_dir(bound.arguments["project_name"])))
        with _project_locks_guard:
            lock = _project_locks.setdefault(key, threading.RLock())
        with lock:
            return fn(*args, **kwargs)
    return wrapped


def atomic_write_json(path, data):
    """Publish a complete JSON file; preserve the old file on failure."""
    fd, tmp = tempfile.mkstemp(prefix=".json_", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def get_clip_dir(project_name: str, clip_id: str, ensure: bool = True) -> str:
    """Only direct, non-linked asset directories are accepted."""
    if not isinstance(clip_id, str) or not clip_id or clip_id in (".", ".."):
        raise ValueError("Invalid clip_id")
    if any(not (c.isalnum() or c in "_-") for c in clip_id):
        raise ValueError("clip_id must be a directory identifier, not a path")
    project = os.path.realpath(get_project_dir(project_name, ensure=ensure))
    path = os.path.join(project, clip_id)
    if os.path.normcase(os.path.realpath(path)) != os.path.normcase(path):
        raise ValueError("Linked clip directories are not supported")
    return path


@dataclass
class ClipMeta:
    clip_id: str
    project_name: str = "Default_Project"
    shot_tag: str = "Shot 1"
    prompt: str = ""
    created_at: str = ""
    rating: int = 3
    frames: int = 124
    latent_frames: Optional[int] = None
    duration_seconds: float = 5.16
    resolution: List[int] = field(default_factory=lambda: [1280, 720])
    fps: float = 24.0
    video_shape: List[int] = field(default_factory=lambda: [1, 16, 32, 88, 160])
    audio_shape: Optional[List[int]] = None
    parent_clip_id: Optional[str] = None
    link_type: str = "continue"
    parent_end_steps: Optional[int] = None
    parent_end_frames: Optional[int] = None
    associated_video_path: Optional[str] = None
    has_video: bool = False
    video_file: Optional[str] = None
    notes: Optional[str] = None
    minimax_video_start_step: int = 0
    minimax_audio_start_tick: int = 0
    minimax_global_origin_frame: int = 0
    minimax_global_audio_start_tick: Optional[int] = None
    minimax_prefix_frames: Optional[int] = None
    minimax_import_tail_frames: Optional[int] = None
    minimax_prefix_audio_ticks: Optional[int] = None
    bridge_original_clip_id: Optional[str] = None
    mask_original_clip_id: Optional[str] = None
    bridge_rejoin_clip_id: Optional[str] = None
    bridge_rejoin_overlap_frames: Optional[int] = None
    minimax_identity_refs_json: str = "[]"
    minimax_sink_anchors_json: str = "[]"
    minimax_tail_overshoot_json: Optional[str] = None
    import_info: Optional[Dict[str, Any]] = None
    has_pass2: bool = False
    pass1_resolution: Optional[List[int]] = None
    pass2_resolution: Optional[List[int]] = None
    pass1_video_file: Optional[str] = None
    two_pass_mode: Optional[str] = None


_LAST_H3_VIDEO_VAE: Any = None
_LAST_H3_AUDIO_VAE: Any = None


def register_last_h3_vaes(video_vae: Any, audio_vae: Any = None) -> None:
    """Cache the most recently used H3 Video/Audio VAEs for on-demand Pass-1 previews."""
    global _LAST_H3_VIDEO_VAE, _LAST_H3_AUDIO_VAE
    if video_vae is not None:
        _LAST_H3_VIDEO_VAE = video_vae
    if audio_vae is not None:
        _LAST_H3_AUDIO_VAE = audio_vae


def get_last_h3_vaes() -> Tuple[Any, Any]:
    return _LAST_H3_VIDEO_VAE, _LAST_H3_AUDIO_VAE


def _latent_pixel_resolution_from_shape(shape: Any) -> Optional[List[int]]:
    if not shape or len(shape) != 5:
        return None
    try:
        ch, h, w = int(shape[1]), int(shape[3]), int(shape[4])
    except (TypeError, ValueError):
        return None
    if h <= 0 or w <= 0:
        return None
    scale = 16 if ch == 24 else 8
    return [w * scale, h * scale]


def _latent_pixel_resolution(tensor: torch.Tensor) -> List[int]:
    if not torch.is_tensor(tensor) or tensor.ndim != 5:
        return [0, 0]
    res = _latent_pixel_resolution_from_shape(tuple(tensor.shape))
    return res if res is not None else [0, 0]


def _peek_video_shape_from_file(path: str) -> Optional[List[int]]:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as fh:
            hdr_len_bytes = fh.read(8)
            if len(hdr_len_bytes) == 8:
                hdr_len = int.from_bytes(hdr_len_bytes, "little", signed=False)
                if 2 <= hdr_len <= 16 * 1024 * 1024:
                    hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
                    vid_info = hdr.get("video") if isinstance(hdr, dict) else None
                    shape = vid_info.get("shape") if isinstance(vid_info, dict) else None
                    if isinstance(shape, list) and len(shape) == 5:
                        return [int(x) for x in shape]
    except Exception:
        pass
    try:
        if st_load is not None:
            tensors = st_load(path, device="cpu")
        else:
            tensors = torch.load(path, map_location="cpu")
        vid = tensors.get("video") if isinstance(tensors, dict) else None
        if torch.is_tensor(vid) and vid.ndim == 5:
            return [int(x) for x in vid.shape]
    except Exception:
        pass
    return None


def _load_latent_file(path: str) -> Dict[str, Any]:
    if st_load is not None:
        return st_load(path, device="cpu")
    try:
        return torch.load(path, map_location="cpu")
    except RuntimeError as exc:
        if "safetensors is not installed" in str(exc):
            with open(path, "rb") as f:
                return torch.load(f, map_location="cpu")
        raise


def _save_latent_file(tensors: Dict[str, Any], path: str, metadata: Optional[Dict[str, str]] = None) -> None:
    tmp_path = path + ".tmp"
    try:
        if st_save is not None:
            st_save(tensors, tmp_path, metadata=metadata or {})
        else:
            torch.save(tensors, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _sync_pass2_meta_fields(clip_dir: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    p1_shape = _peek_video_shape_from_file(os.path.join(clip_dir, "latent.safetensors"))
    p2_path = os.path.join(clip_dir, PASS2_LATENT_FILENAME)
    p2_shape = _peek_video_shape_from_file(p2_path) if os.path.isfile(p2_path) else None
    if p1_shape is not None:
        meta["pass1_resolution"] = _latent_pixel_resolution_from_shape(p1_shape)
    elif meta.get("pass1_resolution") is None and meta.get("resolution"):
        meta["pass1_resolution"] = list(meta["resolution"])
    if p2_shape is not None:
        meta["has_pass2"] = True
        meta["pass2_resolution"] = _latent_pixel_resolution_from_shape(p2_shape)
        if not meta.get("two_pass_mode"):
            meta["two_pass_mode"] = "full_refine"
    else:
        meta["has_pass2"] = False
        meta["pass2_resolution"] = None
        if meta.get("two_pass_mode") != "split_warmup":
            meta["two_pass_mode"] = None
    return meta


def get_base_bin_dir() -> str:
    """Returns the storage directory for all MiniMax Clip Bins.

    Defaults to ``<ComfyUI output>/minimax_h3_bins``; override it by editing
    ``clip_bin_config.json`` in this custom node (or via MINIMAX_CLIP_BIN_DIR).
    """
    return get_bin_root(ensure=True)


def get_project_dir(project_name: str, ensure: bool = True) -> str:
    """Returns the path for a given project bin, creating it unless disabled."""
    safe_name = "".join(c for c in (project_name or "Default_Project") if c.isalnum() or c in ("_", "-", " ")).strip()
    if not safe_name:
        safe_name = "Default_Project"
    base = os.path.realpath(get_base_bin_dir())
    p_dir = os.path.join(base, safe_name)
    if os.path.normcase(os.path.realpath(p_dir)) != os.path.normcase(p_dir):
        raise ValueError("Linked project directories are not supported")
    if ensure:
        os.makedirs(p_dir, exist_ok=True)
    return p_dir


def list_projects() -> List[str]:
    """Lists all available project bin names."""
    try:
        base_dir = get_base_bin_dir()
        if not os.path.exists(base_dir):
            return ["Default_Project"]
        projects = []
        for item in sorted(os.listdir(base_dir)):
            item_path = os.path.join(base_dir, item)
            if os.path.isdir(item_path) and not item.startswith("."):
                projects.append(item)
    except OSError:
        return ["Default_Project"]
    if not projects:
        return ["Default_Project"]
    return projects


def _get_index_path(project_name: str) -> str:
    return os.path.join(get_project_dir(project_name), ".bin_index.json")


@project_locked
def load_project_index(project_name: str) -> Dict[str, Any]:
    """Loads the project index, auto-rebuilding if missing or corrupted."""
    idx_path = _get_index_path(project_name)
    if os.path.isfile(idx_path):
        try:
            with open(idx_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and "clips" in data:
                    return data
        except Exception as e:
            logger.warning("[Clip Bin] Corrupted index for '%s', rebuilding: %s", project_name, e)

    # Rebuild from clip directories
    return rebuild_project_index(project_name)


@project_locked
def save_project_index(project_name: str, index_data: Dict[str, Any]) -> None:
    """Saves project index atomically to prevent corruption."""
    idx_path = _get_index_path(project_name)
    atomic_write_json(idx_path, index_data)


@project_locked
def rebuild_project_index(project_name: str) -> Dict[str, Any]:
    """Scans all subdirectories in a project directory and builds an updated index."""
    p_dir = get_project_dir(project_name)
    clips = []
    if os.path.exists(p_dir):
        for entry in os.listdir(p_dir):
            entry_path = os.path.join(p_dir, entry)
            if os.path.isdir(entry_path):
                try:
                    entry_path = get_clip_dir(project_name, entry)
                except ValueError:
                    continue
                meta_path = os.path.join(entry_path, "meta.json")
                if os.path.isfile(meta_path):
                    try:
                        with open(meta_path, "r", encoding="utf-8") as f:
                            meta = json.load(f)
                        # Reject non-video extensions (e.g. video.png)
                        curr_v = str(meta.get("video_file", "")).lower()
                        if curr_v.endswith(NON_VIDEO_EXTENSIONS) or not curr_v.endswith(VIDEO_EXTENSIONS):
                            meta["has_video"] = False
                            meta["video_file"] = None

                        # Clean up bogus video.png if present
                        bogus_png = os.path.join(entry_path, "video.png")
                        if os.path.isfile(bogus_png):
                            try:
                                os.remove(bogus_png)
                            except Exception:
                                pass

                        # Check for existing video file
                        if not meta.get("has_video"):
                            for vid_candidate in ["video.mp4", "video.webm"]:
                                if os.path.isfile(os.path.join(entry_path, vid_candidate)):
                                    meta["has_video"] = True
                                    meta["video_file"] = vid_candidate
                                    break
                            if not meta.get("has_video"):
                                for f_name in os.listdir(entry_path):
                                    low_fn = f_name.lower()
                                    if low_fn.startswith("video_pass1."):
                                        continue
                                    if low_fn.endswith(VIDEO_EXTENSIONS):
                                        meta["has_video"] = True
                                        meta["video_file"] = f_name
                                        break

                        p1_vfile = str(meta.get("pass1_video_file") or "").strip()
                        if not p1_vfile or not os.path.isfile(os.path.join(entry_path, p1_vfile)):
                            p1_vfile = ""
                            for ext in VIDEO_EXTENSIONS:
                                cand = f"video_pass1{ext}"
                                if os.path.isfile(os.path.join(entry_path, cand)):
                                    p1_vfile = cand
                                    break
                        meta["pass1_video_file"] = p1_vfile or None

                        # Auto-heal: if no video in clip dir, try to restore from associated_video_path
                        if not meta.get("has_video") and meta.get("associated_video_path"):
                            src_v = resolve_source_video_path(meta.get("associated_video_path"))
                            if src_v and os.path.isfile(src_v):
                                ext = os.path.splitext(src_v)[1].lower()
                                if ext in VIDEO_EXTENSIONS:
                                    dest_v = os.path.join(entry_path, f"video{ext}")
                                    try:
                                        shutil.copy2(src_v, dest_v)
                                        meta["has_video"] = True
                                        meta["video_file"] = f"video{ext}"
                                        meta["associated_video_path"] = os.path.basename(src_v)
                                        with open(meta_path, "w", encoding="utf-8") as mf:
                                            json.dump(meta, mf, indent=2, ensure_ascii=False)
                                    except Exception:
                                        pass

                        _sync_pass2_meta_fields(entry_path, meta)
                        meta["clip_id"] = entry
                        clips.append(meta)
                    except Exception:
                        pass
    # Sort descending by creation date and unique clip_id
    clips.sort(key=lambda c: (c.get("created_at", ""), c.get("clip_id", "")), reverse=True)
    index_data = {

        "project_name": project_name,
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_clips": len(clips),
        "clips": clips
    }
    save_project_index(project_name, index_data)
    return index_data


def tensor_to_pil(tensor_img: torch.Tensor) -> Image.Image:
    """Converts a [H, W, C] or [1, H, W, C] float32 tensor (0.0~1.0) to PIL Image."""
    if tensor_img.ndim == 4:
        tensor_img = tensor_img[0]
    if tensor_img.ndim == 3 and tensor_img.shape[0] in (1, 3, 4) and tensor_img.shape[2] not in (1, 3, 4):
        tensor_img = tensor_img.permute(1, 2, 0)
    H, W = tensor_img.shape[0], tensor_img.shape[1]
    byte_tensor = tensor_img.detach().clamp(0, 1).mul(255).to(torch.uint8).contiguous().cpu()
    if np is not None:
        try:
            return Image.fromarray(byte_tensor.numpy())
        except Exception:
            pass
    raw_bytes = bytes(byte_tensor.untyped_storage())
    channels = byte_tensor.shape[-1] if byte_tensor.ndim == 3 else 1
    mode = "RGBA" if channels == 4 else ("L" if channels == 1 else "RGB")
    return Image.frombytes(mode, (W, H), raw_bytes)


def pil_to_tensor(pil_img: Image.Image) -> torch.Tensor:
    """Converts a PIL Image to [1, H, W, 3] float32 torch.Tensor in range 0.0~1.0."""
    rgb = pil_img.convert("RGB")
    raw_bytes = bytearray(rgb.tobytes())
    tensor = torch.frombuffer(raw_bytes, dtype=torch.uint8).clone().view(rgb.height, rgb.width, 3).to(torch.float32) / 255.0
    return tensor.unsqueeze(0)



def create_placeholder_card(title: str, subtitle: str, width: int = 640, height: int = 360) -> Image.Image:
    """Generates a clean visual card placeholder if no raw decoded images are provided."""
    img = Image.new("RGB", (width, height), color=(26, 28, 35))
    draw = ImageDraw.Draw(img)
    # Border
    draw.rectangle([4, 4, width - 5, height - 5], outline=(55, 65, 81), width=2)
    # Text
    draw.text((30, 40), "MiniMax H3 Clip Bin", fill=(147, 197, 253))
    draw.text((30, 80), title, fill=(243, 244, 246))
    draw.text((30, 130), subtitle, fill=(156, 163, 175))
    draw.text((30, height - 50), "Safe Native DiT Prefix State Preserved", fill=(75, 85, 99))
    return img


def create_side_by_side_preview(first_img: Image.Image, tail_img: Image.Image) -> Image.Image:
    """Combines first and tail keyframes into a stylish side-by-side composite preview."""
    target_h = 360
    # Resize keeping aspect ratio
    w1 = int(first_img.width * (target_h / first_img.height))
    w2 = int(tail_img.width * (target_h / tail_img.height))
    im1 = first_img.resize((w1, target_h), Image.Resampling.BILINEAR)
    im2 = tail_img.resize((w2, target_h), Image.Resampling.BILINEAR)

    composite = Image.new("RGB", (w1 + w2 + 8, target_h + 36), color=(20, 22, 28))
    composite.paste(im1, (0, 0))
    composite.paste(im2, (w1 + 8, 0))

    draw = ImageDraw.Draw(composite)
    # Separator line
    draw.line([(w1 + 4, 0), (w1 + 4, target_h)], fill=(40, 45, 55), width=2)
    # Bottom labels
    draw.text((12, target_h + 8), "Start / Anchor Frame", fill=(147, 197, 253))
    draw.text((w1 + 16, target_h + 8), "Next Handover Tail Frame", fill=(167, 243, 208))
    return composite


NON_VIDEO_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".json", ".txt", ".safetensors")


def resolve_source_video_path(val: Any) -> Optional[str]:
    """Resolves an existing video file path from VHS format, direct path, or ComfyUI output directory."""
    if val is None:
        return None

    output_dir = "output"
    temp_dir = "temp"
    try:
        import folder_paths
        if hasattr(folder_paths, "get_output_directory"):
            output_dir = folder_paths.get_output_directory()
        if hasattr(folder_paths, "get_temp_directory"):
            temp_dir = folder_paths.get_temp_directory()
    except Exception:
        pass

    raw_candidates = []

    def _collect(v: Any, prefix: str = ""):
        if v is None:
            return
        if isinstance(v, (list, tuple)):
            # Check for VHS pair: [subfolder, [files...]]
            if len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], (list, tuple)):
                sub = v[0].strip()
                for item in v[1]:
                    _collect(item, prefix=sub)
            else:
                for item in v:
                    _collect(item, prefix=prefix)
        else:
            s = str(v).strip().strip('"').strip("'")
            if s and s.lower() not in ("true", "false", "none"):
                if prefix:
                    raw_candidates.append(os.path.join(prefix, s))
                raw_candidates.append(s)

    _collect(val)

    # Separate candidates: prioritized video files vs derived candidates from image stems
    video_candidates = []
    derived_candidates = []

    for c in raw_candidates:
        c_lower = c.lower()
        if c_lower.endswith(VIDEO_EXTENSIONS):
            video_candidates.append(c)
        elif c_lower.endswith(NON_VIDEO_EXTENSIONS):
            # VHS sometimes outputs companion image first: e.g. h3_00024.png -> search h3_00024.mp4 / h3_00024-audio.mp4
            stem, _ = os.path.splitext(c)
            for ext in ["-audio.mp4", ".mp4", "-audio.webm", ".webm", "-audio.mov", ".mov"]:
                derived_candidates.append(stem + ext)
        else:
            for ext in ["-audio.mp4", ".mp4", "-audio.webm", ".webm"]:
                derived_candidates.append(c + ext)

    # VHS returns the silent intermediate before the muxed audio video.
    video_candidates.sort(key=lambda c: not os.path.splitext(c)[0].lower().endswith("-audio"))
    search_list = video_candidates + derived_candidates

    for c in search_list:
        # 1. Direct path
        if os.path.isfile(c) and c.lower().endswith(VIDEO_EXTENSIONS):
            return os.path.abspath(c)
        # 2. Under ComfyUI output directory
        p = os.path.join(output_dir, c)
        if os.path.isfile(p) and p.lower().endswith(VIDEO_EXTENSIONS):
            return os.path.abspath(p)
        # 3. Under ComfyUI temp directory
        p = os.path.join(temp_dir, c)
        if os.path.isfile(p) and p.lower().endswith(VIDEO_EXTENSIONS):
            return os.path.abspath(p)
        # 4. Under common dirs
        for base in ["output", "temp", "."]:
            p = os.path.join(base, c)
            if os.path.isfile(p) and p.lower().endswith(VIDEO_EXTENSIONS):
                return os.path.abspath(p)

    return None


def encode_images_to_mp4(
    images: torch.Tensor,
    output_mp4_path: str,
    fps: float = 24.0,
    audio_dict: Optional[Dict[str, Any]] = None,
) -> bool:
    """Encodes a [N, H, W, 3] float32 image batch into MP4 with optional audio using ffmpeg."""
    if images is None or not isinstance(images, torch.Tensor) or images.ndim != 4 or len(images) == 0:
        return False

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        from .timeline_session_manager import get_ffmpeg_path
        ffmpeg_bin = get_ffmpeg_path()
    if not ffmpeg_bin:
        logger.warning("[Clip Bin] ffmpeg executable not found in PATH; skipping video encoding.")
        return False

    N, H, W = images.shape[0], images.shape[1], images.shape[2]
    # ffmpeg requires even dimensions for H.264
    if W % 2 != 0 or H % 2 != 0:
        W = W - (W % 2)
        H = H - (H % 2)
        images = images[:, :H, :W, :]

    if images.shape[-1] not in (3, 4) or W < 2 or H < 2 or fps <= 0:
        raise ValueError("Video encoding requires RGB/RGBA frames, dimensions >= 2, and positive fps")

    temp_wav_path = None
    cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
    ]

    if audio_dict is not None and isinstance(audio_dict, dict) and "waveform" in audio_dict:
        try:
            wf = audio_dict["waveform"]
            sr = int(audio_dict.get("sample_rate", 32000))
            if isinstance(wf, torch.Tensor) and wf.ndim >= 2:
                if wf.ndim == 3:
                    wf = wf[0]
                channels = wf.shape[0]
                wf_pcm = wf.clamp(-1.0, 1.0).mul(32767.0).round().clamp(-32768, 32767).to(torch.int16).t().contiguous().cpu()
                try:
                    audio_bytes = wf_pcm.numpy().tobytes()
                except Exception:
                    audio_bytes = bytes(wf_pcm.untyped_storage())

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_f:
                    temp_wav_path = tmp_f.name
                with wave.open(temp_wav_path, "wb") as wav_file:
                    wav_file.setnchannels(channels)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(sr)
                    wav_file.writeframes(audio_bytes)

                audio_codec = ["-c:a", "pcm_s16le"] if output_mp4_path.endswith(".mkv") else ["-c:a", "aac", "-b:a", "192k"]
                cmd.extend(["-i", temp_wav_path, *audio_codec, "-shortest"])
        except Exception as e:
            logger.warning("[Clip Bin] Audio preparation failed for video encoding: %s", e)
            if temp_wav_path and os.path.exists(temp_wav_path):
                try:
                    os.remove(temp_wav_path)
                except Exception:
                    pass
            temp_wav_path = None

    cmd.extend([
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
    ])
    if not output_mp4_path.endswith(".mkv"):
        cmd.extend(["-movflags", "+faststart"])
    cmd.append(output_mp4_path)

    try:
        # Bound conversion memory to eight frames; stderr goes to disk to avoid pipe deadlock.
        with tempfile.TemporaryFile() as errors:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            try:
                for start in range(0, N, 8):
                    chunk = images[start:start + 8, ..., :3].detach().clamp(0, 1).mul(255)
                    chunk = chunk.to(device="cpu", dtype=torch.uint8).contiguous()
                    proc.stdin.write(memoryview(chunk.numpy()).cast("B"))
                proc.stdin.close()
                proc.wait(timeout=120)
            except BaseException:
                try:
                    proc.stdin.close()
                finally:
                    proc.kill()
                    proc.wait()
                raise
            if proc.returncode:
                errors.seek(0, os.SEEK_END)
                errors.seek(max(0, errors.tell() - 4096))
                logger.warning("[Clip Bin] ffmpeg: %s", errors.read().decode("utf-8", errors="replace"))
        success = proc.returncode == 0 and os.path.isfile(output_mp4_path) and os.path.getsize(output_mp4_path) > 0
        if success:
            logger.info("[Clip Bin] Successfully encoded video asset to '%s' (%s frames, %.2fs)",
                        output_mp4_path, N, N / float(fps))
        else:
            logger.warning("[Clip Bin] ffmpeg video encoding returned code %s", proc.returncode)
        return success
    except Exception as e:
        logger.warning("[Clip Bin] Exception during ffmpeg encoding: %s", e)
        return False
    finally:
        if temp_wav_path and os.path.exists(temp_wav_path):
            try:
                os.remove(temp_wav_path)
            except Exception:
                pass


@project_locked
def save_clip_asset(
    video_tensor: torch.Tensor,
    audio_tensor: Optional[torch.Tensor],
    images: Optional[torch.Tensor],
    project_name: str = "Default_Project",
    shot_tag: str = "Shot 1",
    prompt: str = "",
    rating: int = 3,
    parent_clip_id: Optional[str] = None,
    associated_video_path: Optional[str] = None,
    raw_video_source: Any = None,
    audio_dict: Optional[Dict[str, Any]] = None,
    save_video: bool = True,
    fps: float = 24.0,
    continuation_state: Optional[Dict[str, Any]] = None,
    parent_end_steps: Optional[int] = None,
    parent_end_frames: Optional[int] = None,
    link_type: str = "continue",
    bridge_links: Optional[Dict[str, Any]] = None,
    import_info: Optional[Dict[str, Any]] = None,
    mask_original_clip_id: Optional[str] = None,
    pass2_video_tensor: Optional[torch.Tensor] = None,
    two_pass_mode: Optional[str] = None,
) -> Tuple[ClipMeta, str, Image.Image]:
    """Packages and persists a complete MiniMax Clip Bin asset.
    
    Returns:
        (ClipMeta, clip_dir_path, preview_pil_image)
    """
    if bridge_links:
        original_id = bridge_links.get("original_clip_id")
        rejoin_id = bridge_links["rejoin_clip_id"]
        by_id = {c["clip_id"]: c for c in load_project_index(project_name).get("clips", [])}
        if mask_original_clip_id:
            original, rejoin = by_id.get(original_id), by_id.get(rejoin_id)
            if (original_id != mask_original_clip_id or not original or not rejoin
                    or (original.get("parent_clip_id") or "") != (parent_clip_id or "")
                    or not mask_can_rejoin(by_id, original_id, rejoin_id)
                    or int(rejoin.get("parent_end_steps") or original["video_shape"][2]) != video_tensor.shape[2]):
                raise ValueError("Masked rejoin route changed during sampling.")
        elif original_id:
            original, rejoin = by_id.get(original_id, {}), by_id.get(rejoin_id, {})
            if (parent_clip_id not in by_id or original.get("parent_clip_id") != parent_clip_id
                    or rejoin.get("parent_clip_id") != original_id
                    or original.get("link_type") == "scene_cut" or rejoin.get("link_type") == "scene_cut"):
                raise ValueError("Two-sided regeneration route changed during sampling.")
        else:
            if (parent_clip_id and parent_clip_id not in by_id) or rejoin_id not in by_id:
                raise ValueError("Tail-context continuation route changed during sampling.")

    now_dt = datetime.now()
    timestamp_str = now_dt.strftime("%Y%m%d_%H%M%S_%f")
    time_display = now_dt.strftime("%Y-%m-%d %H:%M:%S")

    # Clean shot_tag for directory slug
    tag_slug = "".join(c for c in shot_tag if c.isalnum() or c in ("_", "-")).strip() or "Shot"
    clip_id = f"clip_{timestamp_str}_{tag_slug}"

    project_dir = get_project_dir(project_name)
    clip_dir = get_clip_dir(project_name, clip_id)
    os.makedirs(clip_dir, exist_ok=True)

    # 1. Save unified AV Latent
    latent_file = os.path.join(clip_dir, "latent.safetensors")
    video_cpu = video_tensor.detach().cpu().contiguous()
    audio_cpu = audio_tensor.detach().cpu().contiguous() if audio_tensor is not None else None

    # Frame count calculation: prefer actual delivered image frames (post-crop),
    # while preserving full latent_frames for lineage/stitching diagnostics.
    # Ignore 1-frame thumbnail tensors when the latent spans multiple frames.
    from .h3_grid import latent_steps_to_pixel_frames
    latent_frame_count = latent_steps_to_pixel_frames(video_cpu.shape[2])
    import_tail = (continuation_state or {}).get("minimax_import_tail_frames")
    if import_tail is not None:
        prefix = int(continuation_state.get("minimax_prefix_frames") or 0)
        frame_count = latent_frame_count - prefix - int(import_tail)
        if min(prefix, import_tail) < 0 or frame_count <= 0:
            raise ValueError("Invalid import window")
        if not import_info and images is not None and len(images) not in (1, frame_count):
            raise ValueError("连续镜头请使用 Context AV VAE Decode 输出正文画面后再保存。")
    elif import_info:
        # Streaming imports only retain the two poster frames in memory.
        frame_count = latent_frame_count
    elif (
        images is not None
        and isinstance(images, torch.Tensor)
        and images.ndim == 4
        and (len(images) > 1 or (len(images) == 1 and latent_frame_count <= 1))
    ):
        frame_count = int(images.shape[0])
    elif mask_original_clip_id:
        frame_count = latent_frame_count - int((continuation_state or {}).get("minimax_prefix_frames") or 0)
    elif bridge_links:
        frame_count = latent_frame_count - bridge_links["prefix_frames"]
    else:
        frame_count = latent_frame_count
    duration = round(frame_count / float(fps), 2)

    raw_p1 = (continuation_state or {}).get(PASS1_VIDEO_KEY)
    has_explicit_pass2 = (
        torch.is_tensor(pass2_video_tensor)
        and pass2_video_tensor.ndim == 5
        and int(pass2_video_tensor.shape[2]) == int(video_cpu.shape[2])
    )
    has_distinct_pass1 = (
        not has_explicit_pass2
        and torch.is_tensor(raw_p1)
        and raw_p1.ndim == 5
        and int(raw_p1.shape[2]) == int(video_cpu.shape[2])
        and (
            tuple(raw_p1.shape[3:]) != tuple(video_cpu.shape[3:])
            or not torch.equal(raw_p1.detach().cpu(), video_cpu)
        )
    )
    if has_explicit_pass2:
        primary_video_cpu = video_cpu
        pass2_video_cpu = pass2_video_tensor.detach().cpu().contiguous()
        has_pass2 = True
    elif has_distinct_pass1:
        primary_video_cpu = raw_p1.detach().cpu().contiguous()
        pass2_video_cpu = video_cpu
        has_pass2 = True
    else:
        primary_video_cpu = video_cpu
        pass2_video_cpu = None
        has_pass2 = False
    delivered_video_cpu = pass2_video_cpu if has_pass2 else primary_video_cpu

    tensors = {"video": primary_video_cpu}
    if audio_cpu is not None:
        tensors["audio"] = audio_cpu
    state_to_encode = continuation_state or {}
    if not import_info:
        try:
            try:
                from ..pipeline.tail_overshoot_filter import attach_latest_tail_overshoot_if_matching
            except (ImportError, ValueError):
                from pipeline.tail_overshoot_filter import attach_latest_tail_overshoot_if_matching
            state_to_encode = attach_latest_tail_overshoot_if_matching(state_to_encode, delivered_video_cpu)
        except Exception as exc:
            logger.debug("[TailOvershoot] save attachment skipped: %s", exc)
    state_tensors, state_metadata = encode_state(state_to_encode)
    tensors.update(state_tensors)

    raw_prefix = (continuation_state or {}).get("minimax_prefix_frames")
    prefix_frames_val = int(raw_prefix) if raw_prefix is not None else None
    raw_g_audio = (continuation_state or {}).get("minimax_global_audio_start_tick")
    if raw_g_audio is None:
        raw_g_audio = state_metadata.get("minimax_global_audio_start_tick")
    global_audio_start_val = int(raw_g_audio) if raw_g_audio is not None and str(raw_g_audio).strip() != "" else None
    raw_pref_audio = (continuation_state or {}).get("minimax_prefix_audio_ticks")
    if raw_pref_audio is None:
        raw_pref_audio = state_metadata.get("minimax_prefix_audio_ticks")
    prefix_audio_ticks_val = int(raw_pref_audio) if raw_pref_audio is not None and str(raw_pref_audio).strip() != "" else None

    p1_res = _latent_pixel_resolution(primary_video_cpu)
    p2_res = _latent_pixel_resolution(pass2_video_cpu) if has_pass2 else None
    norm_link_type = "scene_cut" if (parent_clip_id and str(link_type or "").strip() == "scene_cut") else "continue"
    meta_obj = ClipMeta(
        clip_id=clip_id,
        project_name=project_name,
        shot_tag=shot_tag,
        prompt=prompt,
        created_at=time_display,
        rating=max(1, min(5, int(rating))),
        frames=frame_count,
        latent_frames=latent_frame_count,
        duration_seconds=duration,
        resolution=([images.shape[2], images.shape[1]] if import_info else
                    _latent_pixel_resolution(delivered_video_cpu)),
        import_info=import_info,
        fps=fps,
        video_shape=list(delivered_video_cpu.shape),
        audio_shape=list(audio_cpu.shape) if audio_cpu is not None else None,
        parent_clip_id=parent_clip_id if parent_clip_id else None,
        link_type=norm_link_type,
        parent_end_steps=int(parent_end_steps) if (norm_link_type != "scene_cut" and parent_clip_id and parent_end_steps and int(parent_end_steps) > 0) else None,
        parent_end_frames=int(parent_end_frames) if (norm_link_type != "scene_cut" and parent_clip_id and parent_end_frames and int(parent_end_frames) > 0) else None,
        associated_video_path=associated_video_path,
        minimax_video_start_step=int(state_metadata["minimax_video_start_step"]),
        minimax_audio_start_tick=int(state_metadata["minimax_audio_start_tick"]),
        minimax_global_origin_frame=int(state_metadata.get("minimax_global_origin_frame", 0)),
        minimax_global_audio_start_tick=global_audio_start_val,
        minimax_prefix_frames=prefix_frames_val,
        minimax_import_tail_frames=import_tail,
        minimax_prefix_audio_ticks=prefix_audio_ticks_val,
        bridge_original_clip_id=bridge_links["original_clip_id"] if bridge_links else None,
        mask_original_clip_id=mask_original_clip_id,
        bridge_rejoin_clip_id=bridge_links["rejoin_clip_id"] if bridge_links else None,
        bridge_rejoin_overlap_frames=bridge_links["bridge_rejoin_overlap_frames"] if bridge_links else None,
        minimax_identity_refs_json=state_metadata["minimax_identity_refs_json"],
        minimax_sink_anchors_json=state_metadata.get("minimax_sink_anchors_json", "[]"),
        minimax_tail_overshoot_json=state_metadata.get("minimax_tail_overshoot_json"),
        has_pass2=has_pass2,
        pass1_resolution=p1_res,
        pass2_resolution=p2_res,
        two_pass_mode=two_pass_mode if two_pass_mode in ("full_refine", "truncated_x0", "split_warmup") else ("full_refine" if has_pass2 else None),
    )

    _save_latent_file(
        tensors,
        latent_file,
        metadata={
            "clip_id": clip_id,
            "project_name": project_name,
            "shot_tag": shot_tag,
            "frame_count": str(frame_count),
            "latent_frame_count": str(latent_frame_count),
            "created_at": time_display,
            **state_metadata,
        },
    )

    if has_pass2:
        pass2_file = os.path.join(clip_dir, PASS2_LATENT_FILENAME)
        _save_latent_file(
            {"video": pass2_video_cpu},
            pass2_file,
            metadata={
                "clip_id": clip_id,
                "project_name": project_name,
                "shot_tag": shot_tag,
                "created_at": time_display,
            },
        )

    # 2. Extract and save First Frame & Tail Frame
    first_path = os.path.join(clip_dir, "first_frame.png")
    tail_path = os.path.join(clip_dir, "tail_frame.png")
    preview_path = os.path.join(clip_dir, "preview.png")

    if images is not None and isinstance(images, torch.Tensor) and images.ndim == 4 and len(images) > 0:
        first_pil = tensor_to_pil(images[0])
        tail_pil = tensor_to_pil(images[-1])
        first_pil.save(first_path, "PNG")
        tail_pil.save(tail_path, "PNG")
        preview_pil = create_side_by_side_preview(first_pil, tail_pil)
        preview_pil.save(preview_path, "PNG")
    else:
        first_pil = create_placeholder_card(f"Start Frame: {shot_tag}", f"{frame_count} frames | {duration}s")
        tail_pil = create_placeholder_card(f"Tail Frame: {shot_tag}", f"Ready for Next Clip Handover")
        first_pil.save(first_path, "PNG")
        tail_pil.save(tail_path, "PNG")
        preview_pil = create_side_by_side_preview(first_pil, tail_pil)
        preview_pil.save(preview_path, "PNG")

    # 3. Video Asset Archiving
    video_saved = False
    saved_video_filename = None

    if save_video:
        # Check source video provided (e.g. from VHS_VideoCombine or path)
        video_src_input = raw_video_source if raw_video_source is not None and str(raw_video_source).strip() else associated_video_path
        src_video = resolve_source_video_path(video_src_input)
        if src_video and os.path.isfile(src_video):
            ext = os.path.splitext(src_video)[1].lower()
            if ext in VIDEO_EXTENSIONS:
                dest_video = os.path.join(clip_dir, f"video{ext}")
                try:
                    shutil.copy2(src_video, dest_video)
                    video_saved = True
                    saved_video_filename = f"video{ext}"
                    meta_obj.associated_video_path = os.path.basename(src_video)
                    logger.info("[Clip Bin] Archived source video from '%s' into '%s'", src_video, dest_video)
                except Exception as e:
                    logger.warning("[Clip Bin] Failed to copy source video from '%s': %s", src_video, e)

        # If no source video, but images provided, auto-encode with ffmpeg
        if import_info and not video_saved:
            raise RuntimeError("Failed to archive imported video")
        if not video_saved and images is not None:
            dest_video = os.path.join(clip_dir, "video.mp4")
            if encode_images_to_mp4(images, dest_video, fps=fps, audio_dict=audio_dict):
                video_saved = True
                saved_video_filename = "video.mp4"

        # Remove any lingering invalid video.png from clip_dir if present
        bogus_png = os.path.join(clip_dir, "video.png")
        if os.path.isfile(bogus_png):
            try:
                os.remove(bogus_png)
            except Exception:
                pass

    meta_obj.has_video = video_saved
    meta_obj.video_file = saved_video_filename

    # 4. Save meta.json
    meta_json_path = os.path.join(clip_dir, "meta.json")
    atomic_write_json(meta_json_path, asdict(meta_obj))

    # 4. Update project index
    idx = load_project_index(project_name)
    existing_clips = [c for c in idx.get("clips", []) if c.get("clip_id") != clip_id]
    existing_clips.insert(0, asdict(meta_obj))
    idx["clips"] = existing_clips
    idx["total_clips"] = len(existing_clips)
    idx["last_updated"] = time_display
    save_project_index(project_name, idx)

    logger.info("[Clip Bin] Successfully stored asset '%s' in project '%s' (⭐%s, %s frames)",
                clip_id, project_name, meta_obj.rating, frame_count)
    return meta_obj, clip_dir, preview_pil


@project_locked
def load_clip_pass_pair(
    project_name: str, clip_id: str
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Loads Pass-1 video, optional Pass-2 video, audio, thumbnails, and metadata from disk."""
    get_project_dir(project_name)
    clip_dir = get_clip_dir(project_name, clip_id)
    if not os.path.isdir(clip_dir):
        raise FileNotFoundError(f"[Clip Bin] Asset directory not found: '{clip_dir}'")

    latent_file = os.path.join(clip_dir, "latent.safetensors")
    if not os.path.isfile(latent_file):
        raise FileNotFoundError(f"[Clip Bin] Latent file not found: '{latent_file}'")

    tensors = _load_latent_file(latent_file)
    if "video" not in tensors:
        raise ValueError(f"[Clip Bin] '{latent_file}' does not contain 'video' tensor.")

    p1_video = tensors["video"]
    audio = tensors.get("audio", None)
    p2_video: Optional[torch.Tensor] = None

    pass2_file = os.path.join(clip_dir, PASS2_LATENT_FILENAME)
    if os.path.isfile(pass2_file):
        p2_tensors = _load_latent_file(pass2_file)
        p2_vid = p2_tensors.get("video") if isinstance(p2_tensors, dict) else None
        if torch.is_tensor(p2_vid) and p2_vid.ndim == 5:
            p2_video = p2_vid

    first_path = os.path.join(clip_dir, "first_frame.png")
    tail_path = os.path.join(clip_dir, "tail_frame.png")
    tail_pil = Image.open(tail_path) if os.path.isfile(tail_path) else create_placeholder_card("Tail Frame", clip_id)
    tail_tensor = pil_to_tensor(tail_pil)
    first_pil = Image.open(first_path) if os.path.isfile(first_path) else create_placeholder_card("First Frame", clip_id)
    first_tensor = pil_to_tensor(first_pil)

    meta_json_path = os.path.join(clip_dir, "meta.json")
    meta_dict: Dict[str, Any] = {}
    if os.path.isfile(meta_json_path):
        try:
            with open(meta_json_path, "r", encoding="utf-8") as f:
                meta_dict = json.load(f)
        except Exception:
            pass

    meta_dict.update(decode_state(tensors, meta_dict))
    has_p2 = p2_video is not None
    meta_dict["has_pass2"] = has_p2
    meta_dict["pass1_resolution"] = _latent_pixel_resolution(p1_video)
    meta_dict["pass2_resolution"] = _latent_pixel_resolution(p2_video) if has_p2 else None
    if has_p2:
        meta_dict[PASS1_VIDEO_KEY] = p1_video
    return p1_video, p2_video, audio, tail_tensor, first_tensor, meta_dict


@project_locked
def load_clip_asset(
    project_name: str, clip_id: str, prefer_pass2: bool = True
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Loads a clip asset completely from disk.

    When ``prefer_pass2`` is True (default), returns Pass-2 High-Res video if present
    while keeping Pass-1 exposed in ``meta_dict[PASS1_VIDEO_KEY]``.
    """
    p1_video, p2_video, audio, tail_tensor, first_tensor, meta_dict = load_clip_pass_pair(project_name, clip_id)
    video = p2_video if (prefer_pass2 and p2_video is not None) else p1_video
    return video, audio, tail_tensor, first_tensor, meta_dict


@project_locked
def save_pass2_for_existing_clip(
    project_name: str,
    clip_id: str,
    video_tensor: torch.Tensor,
    audio_tensor: Optional[torch.Tensor] = None,
    images: Optional[torch.Tensor] = None,
    associated_video_path: Optional[str] = None,
    raw_video_source: Any = None,
    audio_dict: Optional[Dict[str, Any]] = None,
    save_video: bool = True,
    fps: float = 24.0,
    prompt: Optional[str] = None,
    two_pass_mode: Optional[str] = None,
) -> Tuple[Dict[str, Any], str, Image.Image]:
    """Upgrades an existing clip in place by writing pass2_latent.safetensors without altering Pass 1 or lineage."""
    if not torch.is_tensor(video_tensor) or video_tensor.ndim != 5:
        raise ValueError("save_pass2_for_existing_clip requires a 5D video tensor.")
    clip_dir = get_clip_dir(project_name, clip_id, ensure=False)
    if not os.path.isdir(clip_dir):
        raise FileNotFoundError(f"[Clip Bin] Asset directory not found: '{clip_dir}'")
    latent_file = os.path.join(clip_dir, "latent.safetensors")
    if not os.path.isfile(latent_file):
        raise FileNotFoundError(f"[Clip Bin] Pass-1 latent not found: '{latent_file}'")

    p1_shape = _peek_video_shape_from_file(latent_file)
    p2_cpu = video_tensor.detach().cpu().contiguous()
    if p1_shape is not None and int(p1_shape[2]) != int(p2_cpu.shape[2]):
        raise ValueError(
            f"Pass-2 temporal length mismatch for '{clip_id}': pass1 T={p1_shape[2]}, pass2 T={p2_cpu.shape[2]}"
        )

    meta_json_path = os.path.join(clip_dir, "meta.json")
    meta_dict: Dict[str, Any] = {}
    if os.path.isfile(meta_json_path):
        with open(meta_json_path, "r", encoding="utf-8") as f:
            meta_dict = json.load(f)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pass2_file = os.path.join(clip_dir, PASS2_LATENT_FILENAME)
    _save_latent_file(
        {"video": p2_cpu},
        pass2_file,
        metadata={
            "clip_id": clip_id,
            "project_name": project_name,
            "shot_tag": str(meta_dict.get("shot_tag") or ""),
            "created_at": now_str,
        },
    )

    first_path = os.path.join(clip_dir, "first_frame.png")
    tail_path = os.path.join(clip_dir, "tail_frame.png")
    preview_path = os.path.join(clip_dir, "preview.png")
    if not meta_dict.get("has_pass2"):
        existing_v = str(meta_dict.get("video_file") or "").strip()
        if not existing_v or not os.path.isfile(os.path.join(clip_dir, existing_v)):
            for cand in ("video.mp4", "video.webm", "video.mov", "video.mkv"):
                if os.path.isfile(os.path.join(clip_dir, cand)):
                    existing_v = cand
                    break
        if existing_v and os.path.isfile(os.path.join(clip_dir, existing_v)):
            ext = os.path.splitext(existing_v)[1].lower()
            p1_vname = f"video_pass1{ext}"
            p1_vpath = os.path.join(clip_dir, p1_vname)
            if not os.path.isfile(p1_vpath):
                try:
                    shutil.copy2(os.path.join(clip_dir, existing_v), p1_vpath)
                except Exception as exc:
                    logger.warning("[Clip Bin] Failed to back up Pass-1 video for '%s': %s", clip_id, exc)
            if os.path.isfile(p1_vpath):
                meta_dict["pass1_video_file"] = p1_vname
        if meta_dict.get("has_video"):
            for src_n, dst_n in (("first_frame.png", "pass1_first_frame.png"), ("tail_frame.png", "pass1_tail_frame.png")):
                src_p = os.path.join(clip_dir, src_n)
                dst_p = os.path.join(clip_dir, dst_n)
                if os.path.isfile(src_p) and not os.path.isfile(dst_p):
                    try:
                        shutil.copy2(src_p, dst_p)
                    except Exception:
                        pass
    if images is not None and isinstance(images, torch.Tensor) and images.ndim == 4 and len(images) > 0:
        first_pil = tensor_to_pil(images[0])
        tail_pil = tensor_to_pil(images[-1])
        first_pil.save(first_path, "PNG")
        tail_pil.save(tail_path, "PNG")
        preview_pil = create_side_by_side_preview(first_pil, tail_pil)
        preview_pil.save(preview_path, "PNG")
    elif os.path.isfile(preview_path):
        preview_pil = Image.open(preview_path).convert("RGB")
    else:
        preview_pil = create_placeholder_card(str(meta_dict.get("shot_tag") or clip_id), "Pass 2 HD")

    if save_video:
        video_saved = False
        saved_video_filename = meta_dict.get("video_file")
        video_src_input = raw_video_source if raw_video_source is not None and str(raw_video_source).strip() else associated_video_path
        src_video = resolve_source_video_path(video_src_input)
        if src_video and os.path.isfile(src_video):
            ext = os.path.splitext(src_video)[1].lower()
            if ext in VIDEO_EXTENSIONS:
                dest_video = os.path.join(clip_dir, f"video{ext}")
                try:
                    shutil.copy2(src_video, dest_video)
                    video_saved = True
                    saved_video_filename = f"video{ext}"
                    meta_dict["associated_video_path"] = os.path.basename(src_video)
                except Exception as e:
                    logger.warning("[Clip Bin] Failed to copy Pass-2 source video from '%s': %s", src_video, e)
        if not video_saved and images is not None and isinstance(images, torch.Tensor) and images.ndim == 4 and len(images) > 0:
            dest_video = os.path.join(clip_dir, "video.mp4")
            if encode_images_to_mp4(images, dest_video, fps=float(meta_dict.get("fps") or fps), audio_dict=audio_dict):
                video_saved = True
                saved_video_filename = "video.mp4"
        if video_saved:
            meta_dict["has_video"] = True
            meta_dict["video_file"] = saved_video_filename

    p1_res = _latent_pixel_resolution_from_shape(p1_shape) if p1_shape is not None else meta_dict.get("pass1_resolution") or meta_dict.get("resolution")
    p2_res = _latent_pixel_resolution(p2_cpu)
    meta_dict["has_pass2"] = True
    meta_dict["pass1_resolution"] = p1_res
    meta_dict["pass2_resolution"] = p2_res
    meta_dict["two_pass_mode"] = (
        two_pass_mode
        if two_pass_mode in ("full_refine", "truncated_x0", "split_warmup")
        else (meta_dict.get("two_pass_mode") or "full_refine")
    )
    meta_dict["video_shape"] = list(p2_cpu.shape)
    if not meta_dict.get("import_info"):
        meta_dict["resolution"] = p2_res
    if prompt is not None and str(prompt).strip() and not str(meta_dict.get("prompt") or "").strip():
        meta_dict["prompt"] = str(prompt)
    atomic_write_json(meta_json_path, meta_dict)

    idx = load_project_index(project_name)
    updated_clips = []
    found = False
    for c in idx.get("clips", []):
        if c.get("clip_id") == clip_id:
            updated_clips.append(dict(meta_dict))
            found = True
        else:
            updated_clips.append(c)
    if not found:
        updated_clips.insert(0, dict(meta_dict))
    idx["clips"] = updated_clips
    idx["total_clips"] = len(updated_clips)
    idx["last_updated"] = now_str
    save_project_index(project_name, idx)

    logger.info("[Clip Bin] Upgraded '%s' in '%s' with pass2_latent.safetensors (%s -> %s)", clip_id, project_name, p1_res, p2_res)
    return meta_dict, clip_dir, preview_pil


@project_locked
def delete_pass2_for_clip(project_name: str, clip_id: str) -> Dict[str, Any]:
    """Removes pass2_latent.safetensors for a clip and cleanly reverts its metadata back to Pass 1."""
    clip_dir = get_clip_dir(project_name, clip_id, ensure=False)
    if not os.path.isdir(clip_dir):
        raise FileNotFoundError(f"[Clip Bin] Asset directory not found: '{clip_dir}'")
    latent_file = os.path.join(clip_dir, "latent.safetensors")
    if not os.path.isfile(latent_file):
        raise FileNotFoundError(f"[Clip Bin] Pass-1 latent not found: '{latent_file}'")

    pass2_file = os.path.join(clip_dir, PASS2_LATENT_FILENAME)
    if os.path.isfile(pass2_file):
        os.remove(pass2_file)

    meta_json_path = os.path.join(clip_dir, "meta.json")
    meta_dict: Dict[str, Any] = {}
    if os.path.isfile(meta_json_path):
        with open(meta_json_path, "r", encoding="utf-8") as f:
            meta_dict = json.load(f)

    p1_shape = _peek_video_shape_from_file(latent_file)
    p1_res = _latent_pixel_resolution_from_shape(p1_shape) if p1_shape is not None else meta_dict.get("pass1_resolution") or meta_dict.get("resolution")
    p1_vname = str(meta_dict.get("pass1_video_file") or "").strip()
    if not p1_vname or not os.path.isfile(os.path.join(clip_dir, p1_vname)):
        p1_vname = ""
        for ext in VIDEO_EXTENSIONS:
            cand = f"video_pass1{ext}"
            if os.path.isfile(os.path.join(clip_dir, cand)):
                p1_vname = cand
                break
    if p1_vname and os.path.isfile(os.path.join(clip_dir, p1_vname)):
        ext = os.path.splitext(p1_vname)[1].lower()
        restored_vname = f"video{ext}"
        try:
            shutil.copy2(os.path.join(clip_dir, p1_vname), os.path.join(clip_dir, restored_vname))
            meta_dict["video_file"] = restored_vname
            meta_dict["has_video"] = True
        except Exception as exc:
            logger.warning("[Clip Bin] Failed to restore Pass-1 video for '%s': %s", clip_id, exc)
    p1_first = os.path.join(clip_dir, "pass1_first_frame.png")
    p1_tail = os.path.join(clip_dir, "pass1_tail_frame.png")
    if os.path.isfile(p1_first):
        try:
            shutil.copy2(p1_first, os.path.join(clip_dir, "first_frame.png"))
        except Exception:
            pass
    if os.path.isfile(p1_tail):
        try:
            shutil.copy2(p1_tail, os.path.join(clip_dir, "tail_frame.png"))
        except Exception:
            pass
    if os.path.isfile(p1_first) and os.path.isfile(p1_tail):
        try:
            with Image.open(p1_first) as fi, Image.open(p1_tail) as ti:
                create_side_by_side_preview(fi.convert("RGB"), ti.convert("RGB")).save(
                    os.path.join(clip_dir, "preview.png"), "PNG"
                )
        except Exception:
            pass
    meta_dict["has_pass2"] = False
    meta_dict["pass2_resolution"] = None
    meta_dict["pass1_resolution"] = p1_res
    meta_dict["two_pass_mode"] = None
    if p1_shape is not None:
        meta_dict["video_shape"] = list(p1_shape)
    if not meta_dict.get("import_info") and p1_res is not None:
        meta_dict["resolution"] = list(p1_res)
    atomic_write_json(meta_json_path, meta_dict)

    idx = load_project_index(project_name)
    idx["clips"] = [dict(meta_dict) if c.get("clip_id") == clip_id else c for c in idx.get("clips", [])]
    idx["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    save_project_index(project_name, idx)

    logger.info("[Clip Bin] Removed pass2_latent.safetensors for '%s' in '%s'; reverted to Pass 1 (%s)", clip_id, project_name, p1_res)
    return meta_dict


def _mux_audio_into_mp4(video_mp4_path: str, audio_source_path: str) -> bool:
    """Best-effort copy audio track from Pass-2 video into a silent Pass-1 preview MP4."""
    if not video_mp4_path or not audio_source_path or not os.path.isfile(audio_source_path):
        return False
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        from .timeline_session_manager import get_ffmpeg_path
        ffmpeg_bin = get_ffmpeg_path()
    if not ffmpeg_bin:
        return False
    tmp_path = video_mp4_path + ".mux.tmp.mp4"
    cmd = [
        ffmpeg_bin, "-y",
        "-i", video_mp4_path,
        "-i", audio_source_path,
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-c:v", "copy",
        "-c:a", "copy",
        "-shortest",
        "-movflags", "+faststart",
        tmp_path,
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        if res.returncode == 0 and os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 0:
            os.replace(tmp_path, video_mp4_path)
            return True
    except Exception as exc:
        logger.debug("[Clip Bin] Audio mux skipped for Pass-1 preview: %s", exc)
    if os.path.exists(tmp_path):
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    return False


def _free_comfy_vram(unload_models: bool = False) -> None:
    """Release cached ComfyUI models and CUDA allocator blocks (safe on CPU-only/tests)."""
    import gc
    gc.collect()
    try:
        import comfy.model_management as _mm
        if unload_models and hasattr(_mm, "unload_all_models"):
            _mm.unload_all_models()
        if hasattr(_mm, "soft_empty_cache"):
            _mm.soft_empty_cache()
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _is_oom_error(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", ())
    if oom_cls and isinstance(exc, oom_cls):
        return True
    return "out of memory" in str(exc).lower()


class _TiledVAEProxy:
    """Adapter forwarding .decode() to .decode_tiled() while preserving attribute lookup."""

    def __init__(self, vae: Any, tile_x: int = 512, tile_y: int = 512, overlap: int = 64):
        self._vae = vae
        self._tile_x = tile_x
        self._tile_y = tile_y
        self._overlap = overlap

    def __getattr__(self, name: str) -> Any:
        return getattr(self._vae, name)

    def decode(self, samples: Any) -> Any:
        try:
            return self._vae.decode_tiled(
                samples,
                tile_x=self._tile_x,
                tile_y=self._tile_y,
                overlap=self._overlap,
            )
        except TypeError:
            return self._vae.decode_tiled(samples)


def _decode_pass1_images_oom_safe(
    decode_fn: Any,
    video_vae: Any,
    curr_p1_lat: Dict[str, Any],
    audio_vae: Any,
    prev_p1_lat: Optional[Dict[str, Any]],
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any]]:
    """Decode Pass-1 preview strictly under inference_mode with progressive OOM fallbacks."""
    with torch.inference_mode():
        try:
            return decode_fn(
                video_vae=video_vae,
                curr_latent=curr_p1_lat,
                audio_vae=audio_vae,
                prev_latent=prev_p1_lat,
            )
        except Exception as exc:
            if not _is_oom_error(exc):
                raise
            logger.warning("[Clip Bin] Pass-1 preview decode OOM; clearing VRAM and retrying without prev_latent.")
            _free_comfy_vram(unload_models=True)
            if prev_p1_lat is not None:
                try:
                    return decode_fn(
                        video_vae=video_vae,
                        curr_latent=curr_p1_lat,
                        audio_vae=audio_vae,
                        prev_latent=None,
                    )
                except Exception as exc2:
                    if not _is_oom_error(exc2):
                        raise
                    logger.warning("[Clip Bin] Pass-1 preview retry still OOM; falling back to decode_tiled.")
                    _free_comfy_vram(unload_models=True)
            if hasattr(video_vae, "decode_tiled"):
                tiled_proxy = _TiledVAEProxy(video_vae, tile_x=512, tile_y=512, overlap=64)
                return decode_fn(
                    video_vae=tiled_proxy,
                    curr_latent=curr_p1_lat,
                    audio_vae=audio_vae,
                    prev_latent=None,
                )
            raise


@project_locked
def render_pass1_preview_for_clip(
    project_name: str,
    clip_id: str,
    video_vae: Any = None,
    audio_vae: Any = None,
    vae_name: str = "",
) -> Dict[str, Any]:
    """Decode archived Pass-1 latent.safetensors on demand into video_pass1.mp4 and thumbnails."""
    clip_dir = get_clip_dir(project_name, clip_id, ensure=False)
    if not os.path.isdir(clip_dir):
        raise FileNotFoundError(f"[Clip Bin] Asset directory not found: '{clip_dir}'")
    meta_json_path = os.path.join(clip_dir, "meta.json")
    meta_dict: Dict[str, Any] = {}
    if os.path.isfile(meta_json_path):
        with open(meta_json_path, "r", encoding="utf-8") as f:
            meta_dict = json.load(f)

    existing_p1 = str(meta_dict.get("pass1_video_file") or "").strip()
    if not existing_p1 or not os.path.isfile(os.path.join(clip_dir, existing_p1)):
        existing_p1 = ""
        for ext in VIDEO_EXTENSIONS:
            cand = f"video_pass1{ext}"
            if os.path.isfile(os.path.join(clip_dir, cand)):
                existing_p1 = cand
                break
    if existing_p1 and os.path.isfile(os.path.join(clip_dir, existing_p1)):
        if meta_dict.get("pass1_video_file") != existing_p1:
            meta_dict["pass1_video_file"] = existing_p1
            atomic_write_json(meta_json_path, meta_dict)
            idx = load_project_index(project_name)
            idx["clips"] = [dict(meta_dict) if c.get("clip_id") == clip_id else c for c in idx.get("clips", [])]
            idx["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            save_project_index(project_name, idx)
        return meta_dict

    p1_video, _, audio, _, _, loaded_meta = load_clip_pass_pair(project_name, clip_id)
    # Keep meta_dict strictly JSON-serializable; loaded_meta contains decoded Tensor state.
    if not meta_dict:
        meta_dict = {
            k: v for k, v in loaded_meta.items()
            if k != PASS1_VIDEO_KEY and isinstance(v, (str, int, float, bool, type(None)))
        }

    src_vfile = str(meta_dict.get("video_file") or "").strip()
    src_vpath = os.path.join(clip_dir, src_vfile) if src_vfile else ""
    has_mux_source = bool(src_vpath and os.path.isfile(src_vpath))

    real_comfy_call = video_vae is None
    loaded_temp_vae = False
    v_vae = video_vae
    a_vae = audio_vae
    if v_vae is None:
        _free_comfy_vram(unload_models=True)
        cached_v, cached_a = get_last_h3_vaes()
        v_vae = cached_v
        if a_vae is None and not has_mux_source:
            a_vae = cached_a
    if has_mux_source:
        # Reuse audio track from existing Pass-2 video via ffmpeg copy to avoid loading Audio VAE.
        a_vae = None
    if v_vae is None and vae_name:
        import folder_paths as _fp
        import comfy.sd as _comfy_sd
        import comfy.utils as _comfy_utils
        vae_path = _fp.get_full_path("vae", str(vae_name).strip())
        if vae_path and os.path.isfile(vae_path):
            sd = _comfy_utils.load_torch_file(vae_path)
            v_vae = _comfy_sd.VAE(sd=sd)
            loaded_temp_vae = True
            register_last_h3_vaes(v_vae, a_vae)
    if v_vae is None:
        raise RuntimeError(
            "未检测到已加载的 H3 视频 VAE，请先运行一次生成/解码，或在工作流中保留指向 H3 Video VAE 的 VAELoader。"
        )

    try:
        from ..pipeline.latent_stitcher import decode_single_clip_with_context
        from ..pipeline.continuation_orchestrator import pack_av_latent
    except ImportError:
        from pipeline.latent_stitcher import decode_single_clip_with_context
        from pipeline.continuation_orchestrator import pack_av_latent
    from .continuation_state import decode_state

    curr_p1_lat = pack_av_latent(p1_video, audio)
    state_dict = decode_state(loaded_meta, meta_dict)
    state_dict.pop(PASS1_VIDEO_KEY, None)
    curr_p1_lat.update(state_dict)

    prev_p1_lat = None
    parent_id = str(meta_dict.get("parent_clip_id") or "").strip()
    link_type = str(meta_dict.get("link_type") or "continue").strip()
    if parent_id and link_type != "scene_cut":
        try:
            pv, _, pa, _, _, _ = load_clip_pass_pair(project_name, parent_id)
            prev_p1_lat = pack_av_latent(pv, pa)
        except Exception as exc:
            logger.debug("[Clip Bin] Could not load parent Pass-1 '%s' for preview decode: %s", parent_id, exc)

    images = None
    audio_out = None
    try:
        images, audio_out, _ = _decode_pass1_images_oom_safe(
            decode_single_clip_with_context,
            v_vae,
            curr_p1_lat,
            a_vae,
            prev_p1_lat,
        )
        if images is None or not isinstance(images, torch.Tensor) or images.ndim != 4 or len(images) == 0:
            raise RuntimeError("Pass-1 preview decode returned empty image frames.")

        tensor_to_pil(images[0]).save(os.path.join(clip_dir, "pass1_first_frame.png"), "PNG")
        tensor_to_pil(images[-1]).save(os.path.join(clip_dir, "pass1_tail_frame.png"), "PNG")
        dest_mp4 = os.path.join(clip_dir, "video_pass1.mp4")
        fps = float(meta_dict.get("fps") or 24.0)
        if not encode_images_to_mp4(images, dest_mp4, fps=fps, audio_dict=audio_out):
            raise RuntimeError("Failed to encode video_pass1.mp4 (check ffmpeg availability).")
        if audio_out is None and has_mux_source:
            _mux_audio_into_mp4(dest_mp4, src_vpath)
    finally:
        del images, audio_out
        if real_comfy_call:
            _free_comfy_vram(unload_models=loaded_temp_vae)

    meta_dict["pass1_video_file"] = "video_pass1.mp4"
    meta_dict["pass1_resolution"] = _latent_pixel_resolution(p1_video)
    atomic_write_json(meta_json_path, meta_dict)

    idx = load_project_index(project_name)
    idx["clips"] = [dict(meta_dict) if c.get("clip_id") == clip_id else c for c in idx.get("clips", [])]
    idx["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    save_project_index(project_name, idx)

    logger.info("[Clip Bin] Rendered on-demand Pass-1 preview video_pass1.mp4 for '%s' in '%s'", clip_id, project_name)
    return meta_dict


def format_clip_label(meta: Dict[str, Any]) -> str:
    """Creates a rich, user-friendly label for ComfyUI combo dropdowns."""
    stars = "⭐" * meta.get("rating", 3)
    created = meta.get("created_at", "")[:16]  # "YYYY-MM-DD HH:MM"
    shot = meta.get("shot_tag", "Shot")
    frames = meta.get("frames", 124)
    duration = meta.get("duration_seconds", 5.2)
    clip_id = meta.get("clip_id", "")
    return f"[{stars}] {created} | {shot} ({frames}f, {duration}s) #{clip_id}"


def get_clips_for_selection(project_name: str, min_rating: int = 1) -> List[Tuple[str, str]]:
    """Returns a list of (display_label, clip_id) tuples matching criteria."""
    idx = load_project_index(project_name)
    clips = idx.get("clips", [])
    results = []
    for c in clips:
        if c.get("rating", 3) >= min_rating:
            results.append((format_clip_label(c), c.get("clip_id", "")))
    return results


@project_locked
def delete_clip_asset(project_name: str, clip_id: str) -> bool:
    """Safely deletes an indexed clip asset directory, never arbitrary folders."""
    p_name = (project_name or "Default_Project").strip()
    c_id = (clip_id or "").strip()
    if not c_id:
        return False

    project_dir = get_project_dir(p_name)
    clip_dir = get_clip_dir(p_name, c_id)
    idx = load_project_index(p_name)
    indexed = {c.get("clip_id") for c in idx.get("clips", []) if isinstance(c, dict)}
    deleted = False

    if os.path.isdir(clip_dir):
        meta_path = os.path.join(clip_dir, "meta.json")
        # Deleting recursively is only allowed for a genuine, indexed clip.
        # This blocks turning the delete API into a directory-removal primitive
        # if a library root is ever pointed at unrelated folders.
        if c_id not in indexed or not os.path.isfile(meta_path):
            logger.warning("[Clip Bin] Refusing to delete unindexed directory '%s'", clip_dir)
            return False
        try:
            shutil.rmtree(clip_dir)
            deleted = True
            logger.info("[Clip Bin] Deleted clip asset directory '%s'", clip_dir)
        except Exception as e:
            logger.error("[Clip Bin] Failed to delete clip directory '%s': %s", clip_dir, e)
            return False

    # Update index
    existing = idx.get("clips", [])
    new_clips = [c for c in existing if c.get("clip_id") != c_id]
    if len(new_clips) != len(existing) or deleted:
        idx["clips"] = new_clips
        idx["total_clips"] = len(new_clips)
        idx["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        save_project_index(p_name, idx)
        return True

    return False


def clip_canvas_size(clip):
    """Older H3 archives recorded half-size resolution. The latent geometry is authoritative."""
    shape = clip.get("video_shape")
    size = clip.get("resolution")
    if isinstance(shape, (tuple, list)) and len(shape) == 5 and shape[1] == 24:
        if all(type(n) is int and n > 0 for n in shape[3:]):
            return shape[4] * 16, shape[3] * 16
    if isinstance(size, (tuple, list)) and len(size) == 2 and all(type(n) is int and n > 0 for n in size):
        return tuple(size)
    return None


def can_edit_clip_order(clip: Dict[str, Any]) -> bool:
    if not clip.get("parent_clip_id") or clip.get("link_type") == "scene_cut":
        return True
    try:
        prefix_frames = float(clip.get("minimax_prefix_frames") or 0)
    except (ValueError, TypeError):
        return True
    return not prefix_frames > 0


def reparent_clip_asset(
    project_name: str,
    clip_id: str,
    new_parent_clip_id: Optional[str],
    link_type: str = "scene_cut",
) -> bool:
    """Safely attach or detach a clip as a scene-cut follower of another clip without cycles."""
    return update_clip_order(project_name, clip_id, new_parent_clip_id, link_type) is not None


@project_locked
def update_clip_order(
    project_name: str,
    clip_id: str,
    new_parent_clip_id: Optional[str],
    link_type: str = "scene_cut",
    *,
    reset: bool = False,
) -> Optional[Dict[str, Any]]:
    """Update storyboard order or restore the link and cut point saved before editing."""
    p_name = (project_name or "Default_Project").strip()
    c_id = (clip_id or "").strip()
    if not c_id:
        raise ValueError("Missing clip_id")

    clip_dir = get_clip_dir(p_name, c_id)
    idx = load_project_index(p_name)
    clips = idx.get("clips", [])
    by_id = {c.get("clip_id"): c for c in clips if c.get("clip_id")}
    target_entry = by_id.get(c_id)
    if target_entry is None:
        return None

    current = {
        "parent_clip_id": target_entry.get("parent_clip_id") or None,
        "link_type": target_entry.get("link_type") or "continue",
        "parent_end_steps": target_entry.get("parent_end_steps"),
        "parent_end_frames": target_entry.get("parent_end_frames"),
    }
    saved_order = target_entry.get("original_order")
    original = {key: saved_order[key] for key in current} if saved_order is not None else None
    order_editable = can_edit_clip_order(target_entry)
    if reset:
        if original is None:
            return {**current, "original_order": None, "order_editable": order_editable}
        desired = original
    else:
        new_parent = (new_parent_clip_id or "").strip() or None
        norm_link = "scene_cut" if new_parent and str(link_type or "").strip() == "scene_cut" else "continue"
        desired = {**current, "parent_clip_id": new_parent, "link_type": norm_link}
        if norm_link == "scene_cut" or new_parent is None:
            desired.update(parent_end_steps=None, parent_end_frames=None)
        if desired != current and not order_editable:
            raise ValueError("This continuation uses its original preceding clip as generation context")

    new_p = desired["parent_clip_id"]
    if new_p == c_id:
        raise ValueError("A clip cannot follow itself")
    if new_p is not None:
        if new_p not in by_id:
            raise ValueError(f"Target parent clip '{new_p}' does not exist in project '{p_name}'")
        if not reset and desired != current and desired["link_type"] == "scene_cut":
            before, after = clip_canvas_size(by_id[new_p]), clip_canvas_size(target_entry)
            if not before or not after:
                raise ValueError("Cannot verify clip resolution")
            if before != after:
                raise ValueError(f"Resolution mismatch: {before[0]}x{before[1]} vs {after[0]}x{after[1]}")
        # Guard against cycles
        cur = new_p
        seen = set()
        while cur and cur not in seen and cur in by_id:
            if cur == c_id:
                raise ValueError("Reparenting would create a lineage cycle")
            seen.add(cur)
            cur = by_id[cur].get("parent_clip_id")

    if desired == current and not reset:
        return {**current, "original_order": original, "order_editable": order_editable}

    baseline = original if original is not None else current
    updated = {**desired, "original_order": None if desired == baseline else baseline}
    target_entry.update(updated)

    meta_path = os.path.join(clip_dir, "meta.json")
    old_meta = None
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            old_meta = json.load(f)
        atomic_write_json(meta_path, {**old_meta, **updated})

    idx["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        save_project_index(p_name, idx)
    except OSError:
        if old_meta is not None:
            atomic_write_json(meta_path, old_meta)
        raise
    return {**updated, "order_editable": can_edit_clip_order(target_entry)}


def mask_can_rejoin(by_id, source_id, rejoin_id):
    """Accept a direct successor or one already locked through every intervening edit."""
    rejoin = by_id.get(rejoin_id)
    if not rejoin or rejoin.get("link_type") == "scene_cut":
        return False
    seen = {rejoin_id}
    while source_id in by_id and source_id not in seen:
        if rejoin.get("parent_clip_id") == source_id:
            return True
        seen.add(source_id)
        take = by_id[source_id]
        original_id = take.get("mask_original_clip_id")
        original = by_id.get(original_id)
        if (not original or take.get("bridge_original_clip_id") != original_id
                or take.get("bridge_rejoin_clip_id") != rejoin_id
                or take.get("bridge_rejoin_overlap_frames") is None
                or (take.get("parent_clip_id") or "") != (original.get("parent_clip_id") or "")):
            return False
        source_id = original_id
    return False


def is_ancestor_clip(by_id, source_id, target_id, *, same_scene=False):
    """Follow the actual parent chain, optionally stopping at the first scene cut."""
    seen = set()
    while source_id in by_id and source_id not in seen:
        if source_id == target_id:
            return True
        seen.add(source_id)
        clip = by_id[source_id]
        if same_scene and clip.get("link_type") == "scene_cut":
            break
        source_id = clip.get("parent_clip_id")
    return False


def get_merge_parents(by_id: Dict[str, Any]) -> Dict[str, List[str]]:
    """Derive merge edges from sampled takes whose generation route is still valid."""
    parents: Dict[str, List[str]] = {}
    for candidate_id, candidate in by_id.items():
        rejoin_id = candidate.get("bridge_rejoin_clip_id")
        if not rejoin_id or candidate.get("bridge_rejoin_overlap_frames") is None:
            continue
        original_id = candidate.get("bridge_original_clip_id")
        if original_id:
            rejoin, original = by_id.get(rejoin_id, {}), by_id.get(original_id, {})
            fork_id = original.get("parent_clip_id")
            if candidate.get("mask_original_clip_id") == original_id:
                if mask_can_rejoin(by_id, candidate_id, rejoin_id):
                    parents.setdefault(rejoin_id, []).append(candidate_id)
                continue
            if (candidate_id not in (original_id, rejoin_id)
                    and fork_id in by_id and candidate.get("parent_clip_id") == fork_id
                    and rejoin.get("parent_clip_id") == original_id
                    and all(c.get("link_type") != "scene_cut" for c in (rejoin, original, candidate))):
                parents.setdefault(rejoin_id, []).append(candidate_id)
        else:
            if rejoin_id in by_id and candidate_id != rejoin_id:
                # Avoid lineage export cycles when a clip loops back to its own ancestor.
                if not is_ancestor_clip(by_id, candidate_id, rejoin_id):
                    parents.setdefault(rejoin_id, []).append(candidate_id)
    return parents
