"""Shared filesystem boundary for HTTP-accessible timeline videos."""

import json
import os

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".flv", ".wmv", ".m4v", ".gif")


def _is_library_clip_video(target: str) -> bool:
    """True only for a real clip video inside the configured library root.

    External library roots are not blanket-allowed: the file must sit at
    ``<root>/<project>/<clip>/<video>``, the clip folder must contain a valid
    ``meta.json``, and the filename must be one this plugin stores
    (``video.<ext>`` or the video file recorded in the clip metadata).
    """
    try:
        try:
            from .clip_bin_storage import get_bin_root
        except ImportError:
            from clip_bin_storage import get_bin_root
        root = os.path.realpath(get_bin_root(ensure=False))
    except (ImportError, OSError, ValueError):
        return False
    root_n = os.path.normcase(root)
    target_n = os.path.normcase(target)
    try:
        if os.path.commonpath([root_n, target_n]) != root_n:
            return False
    except ValueError:
        return False
    rel = os.path.relpath(target_n, root_n)
    parts = rel.split(os.sep)
    if len(parts) != 3:
        return False
    _project_name, clip_id, filename = parts
    if not _project_name or _project_name in (".", ".."):
        return False
    if not clip_id or clip_id in (".", ".."):
        return False
    if any(not (c.isalnum() or c in "_-") for c in clip_id):
        return False
    clip_dir = os.path.join(root, _project_name, clip_id)
    if os.path.normcase(os.path.realpath(clip_dir)) != os.path.normcase(clip_dir):
        return False
    meta_path = os.path.join(clip_dir, "meta.json")
    if not os.path.isfile(meta_path):
        return False
    allowed = {"video" + ext for ext in VIDEO_EXTENSIONS}

    # Legacy clips may auto-detect a custom video filename in the project
    # index without rewriting meta.json, so honour both sources.
    indexed_video_file = None
    index_path = os.path.join(root, _project_name, ".bin_index.json")
    try:
        with open(index_path, "r", encoding="utf-8") as stream:
            index = json.load(stream)
        if isinstance(index, dict):
            for entry in index.get("clips", []):
                if isinstance(entry, dict) and entry.get("clip_id") == clip_id:
                    indexed_video_file = entry.get("video_file")
                    break
    except (OSError, ValueError):
        pass

    try:
        with open(meta_path, "r", encoding="utf-8") as stream:
            meta = json.load(stream)
    except (OSError, ValueError):
        return False
    if not isinstance(meta, dict):
        return False

    for video_file in (indexed_video_file, meta.get("video_file")):
        if isinstance(video_file, str):
            candidate = video_file.strip()
            if candidate and os.path.basename(candidate) == candidate and candidate.lower().endswith(VIDEO_EXTENSIONS):
                allowed.add(candidate)
    return os.path.normcase(filename) in {os.path.normcase(name) for name in allowed}


def validate_video_path(file_path: str) -> str:
    """Return a canonical allowed video path, or raise ValueError.

    Allowed roots: ComfyUI input, ComfyUI output, and real clip videos under the
    configured external library directory.  Fail closed when ComfyUI's
    configured directories are unavailable.
    """
    import folder_paths

    if not file_path or not isinstance(file_path, str) or "\x00" in file_path:
        raise ValueError("Invalid video path")
    target = os.path.realpath(file_path)
    normalized = os.path.normcase(target)
    if not normalized.lower().endswith(VIDEO_EXTENSIONS):
        raise ValueError("Unsupported video extension")
    allowed_directories = [folder_paths.get_input_directory(), folder_paths.get_output_directory()]
    for directory in allowed_directories:
        root = os.path.normcase(os.path.realpath(directory))
        try:
            if os.path.commonpath([root, normalized]) == root:
                return target
        except ValueError:
            # Different Windows drives or UNC shares cannot contain each other.
            continue
    if _is_library_clip_video(target):
        return target
    raise ValueError("Video path is outside allowed directories")
