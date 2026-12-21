"""HTTP API endpoints for MiniMax H3 Clip Bin web frontend integration."""

import os
import json
import logging
import asyncio
from .video_path_security import validate_video_path
from .clip_frames import route_storyboard_prompt
from urllib.parse import urlencode
from typing import Dict, Any, List, Optional

logger = logging.getLogger("minimax_clip_bin_api")

try:
    import folder_paths
except ImportError:
    folder_paths = None

from .clip_bin_manager import (
    get_project_dir,
    get_clip_dir,
    project_locked,
    atomic_write_json,
    list_projects,
    load_project_index,
    save_project_index,
    rebuild_project_index,
    delete_clip_asset,
    can_edit_clip_order,
    reparent_clip_asset,
    update_clip_order,
    get_merge_parents,
    VIDEO_EXTENSIONS,
    resolve_source_video_path,
)
from .timeline_session_manager import (
    get_or_create_timeline_session,
    resolve_video_path,
    probe_video_info,
    export_master_to_video_file,
)

_CLIP_ASSET_EXTENSIONS = tuple(VIDEO_EXTENSIONS) + (".png", ".jpg", ".jpeg", ".webp", ".gif")
_CLIP_IMAGE_ASSETS = ("preview.png", "first_frame.png", "tail_frame.png")


def _safe_asset_basename(name: Any) -> bool:
    if not isinstance(name, str) or not name or name in (".", ".."):
        return False
    return os.path.basename(name) == name and "/" not in name and "\\" not in name


def _clip_asset_names(clip_entry: Dict[str, Any]) -> List[str]:
    """Files this plugin itself stores for a clip (never arbitrary media)."""
    names = list(_CLIP_IMAGE_ASSETS)
    names.extend("video" + ext for ext in VIDEO_EXTENSIONS)
    video_file = clip_entry.get("video_file") if isinstance(clip_entry, dict) else None
    if isinstance(video_file, str):
        candidate = video_file.strip()
        if _safe_asset_basename(candidate) and candidate.lower().endswith(VIDEO_EXTENSIONS):
            names.append(candidate)
    return names


def _find_clip_entry_for_asset(project_name: str, clip_id: str) -> Optional[Dict[str, Any]]:
    """Read-only lookup of an indexed clip entry; never creates directories.

    An existing project index is authoritative, so folders that are not clips
    cannot be served.  For index-less legacy clip folders a valid meta.json is
    required as proof that the folder is a clip.
    """
    p_name = (project_name or "Default_Project").strip()
    try:
        project_dir = get_project_dir(p_name, ensure=False)
    except (ValueError, OSError):
        return None
    index_path = os.path.join(project_dir, ".bin_index.json")
    try:
        with open(index_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        data = None
    except Exception:
        return None
    if isinstance(data, dict) and isinstance(data.get("clips"), list):
        for entry in data["clips"]:
            if isinstance(entry, dict) and entry.get("clip_id") == clip_id:
                return entry
        return None
    try:
        clip_dir = get_clip_dir(p_name, clip_id, ensure=False)
    except ValueError:
        return None
    meta_path = os.path.join(clip_dir, "meta.json")
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except Exception:
        return None
    if isinstance(meta, dict) and meta.get("clip_id") in (None, "", clip_id):
        return meta
    return None


def _clip_asset_url(project_name: str, clip_id: str, filename: str) -> str:
    """Same-origin URL for a clip asset under the active library root.

    This works whether the library lives inside ComfyUI's output directory or
    on an entirely different drive, where /view would not be able to serve it.
    """
    return "/minimax/clip_bin/asset?" + urlencode({
        "project": project_name,
        "clip": clip_id,
        "file": filename,
    })


@project_locked
def _get_single_project_clips_locked(project_name: str) -> Dict[str, Any]:
    """Retrieves full clip metadata and asset URLs for one project under its lock."""
    p_name = (project_name or "Default_Project").strip()
    idx = load_project_index(p_name)
    clips = idx.get("clips", [])

    base_dir = folder_paths.get_output_directory() if folder_paths is not None else "output"
    project_dir = get_project_dir(p_name)

    merge_parents = get_merge_parents({c["clip_id"]: c for c in clips if c.get("clip_id")})
    enriched_clips = []
    for c in clips:
        clip_id = c.get("clip_id", "")
        try:
            clip_dir = get_clip_dir(p_name, clip_id)
        except ValueError:
            continue

        # Relative subfolder (only meaningful when the clip lives under the
        # ComfyUI output directory; asset URLs below do not depend on it).
        try:
            subfolder = os.path.relpath(clip_dir, base_dir)
            if subfolder == "." or subfolder.startswith("..") or os.path.isabs(subfolder):
                subfolder = ""
        except Exception:
            subfolder = ""

        # Check existing preview files
        tail_path = os.path.join(clip_dir, "tail_frame.png")
        first_path = os.path.join(clip_dir, "first_frame.png")
        preview_path = os.path.join(clip_dir, "preview.png")

        preview_file = "preview.png" if os.path.isfile(preview_path) else (
            "tail_frame.png" if os.path.isfile(tail_path) else (
                "first_frame.png" if os.path.isfile(first_path) else ""
            )
        )

        # Check existing video file (must have valid video extension)
        video_file = c.get("video_file", "")
        if video_file and (os.path.basename(video_file) != video_file or "/" in video_file or "\\" in video_file):
            video_file = ""
        if not video_file or not any(video_file.lower().endswith(e) for e in VIDEO_EXTENSIONS) or not os.path.isfile(os.path.join(clip_dir, video_file)):
            video_file = ""
            for v_cand in ["video.mp4", "video.webm"]:
                if os.path.isfile(os.path.join(clip_dir, v_cand)):
                    video_file = v_cand
                    break
            if not video_file and os.path.isdir(clip_dir):
                for fn in os.listdir(clip_dir):
                    if any(fn.lower().endswith(e) for e in VIDEO_EXTENSIONS):
                        video_file = fn
                        break

            # Auto-repair from associated_video_path if found in output
            if not video_file and c.get("associated_video_path"):
                src_v = resolve_source_video_path(c.get("associated_video_path"))
                if src_v and os.path.isfile(src_v):
                    ext = os.path.splitext(src_v)[1].lower()
                    if ext in VIDEO_EXTENSIONS:
                        dest_v = os.path.join(clip_dir, f"video{ext}")
                        try:
                            import shutil
                            shutil.copy2(src_v, dest_v)
                            video_file = f"video{ext}"
                            # Also delete bogus video.png if present
                            bogus = os.path.join(clip_dir, "video.png")
                            if os.path.isfile(bogus):
                                os.remove(bogus)
                        except Exception:
                            pass

        has_video = bool(video_file and os.path.isfile(os.path.join(clip_dir, video_file)))
        video_url = _clip_asset_url(p_name, clip_id, video_file) if has_video else ""

        enriched = dict(c)
        enriched["order_editable"] = can_edit_clip_order(c)
        enriched["merge_parent_clip_ids"] = merge_parents.get(clip_id, [])
        enriched["thumbnail_file"] = preview_file
        enriched["subfolder"] = subfolder
        enriched["thumbnail_url"] = _clip_asset_url(p_name, clip_id, preview_file) if preview_file else ""
        enriched["tail_frame_url"] = _clip_asset_url(p_name, clip_id, "tail_frame.png") if os.path.isfile(tail_path) else ""
        enriched["first_frame_url"] = _clip_asset_url(p_name, clip_id, "first_frame.png") if os.path.isfile(first_path) else ""
        enriched["has_video"] = has_video
        enriched["video_file"] = video_file if has_video else ""
        enriched["video_url"] = video_url
        enriched_clips.append(enriched)

    return {
        "project_name": p_name,
        "total_clips": len(enriched_clips),
        "clips": enriched_clips,
    }


def get_project_clips_api(project_name: str) -> Dict[str, Any]:
    """Retrieves full clip metadata and project summaries without nesting per-project locks."""
    result = _get_single_project_clips_locked(project_name)
    p_name = result["project_name"]
    enriched_clips = result["clips"]

    available = list_projects()
    project_summaries = []
    for proj in available:
        try:
            p_clips = enriched_clips if proj == p_name else load_project_index(proj).get("clips", [])
            project_summaries.append({"name": proj, "count": len(p_clips)})
        except Exception:
            project_summaries.append({"name": proj, "count": 0})

    result["available_projects"] = available
    result["project_summaries"] = project_summaries
    return result


@project_locked
def update_clip_rating_api(project_name: str, clip_id: str, new_rating: int) -> bool:
    """Updates the rating of a specific clip across both index and meta.json."""
    p_name = (project_name or "Default_Project").strip()
    clip_dir = get_clip_dir(p_name, clip_id)
    rating = max(1, min(5, int(new_rating)))
    idx = load_project_index(p_name)
    updated = False

    for c in idx.get("clips", []):
        if c.get("clip_id") == clip_id:
            c["rating"] = rating
            updated = True
            break

    if updated:
        # Also update clip's own meta.json
        clip_meta_path = os.path.join(clip_dir, "meta.json")
        if os.path.isfile(clip_meta_path):
            try:
                with open(clip_meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                meta["rating"] = rating
                atomic_write_json(clip_meta_path, meta)
            except Exception as e:
                raise RuntimeError("Failed to update clip rating metadata") from e
        save_project_index(p_name, idx)

    return updated


@project_locked
def rename_clip_api(project_name: str, clip_id: str, display_name: str) -> Optional[str]:
    """Save a display name while preserving the clip's identity and original shot tag."""
    if not isinstance(display_name, str):
        raise ValueError("display_name must be a string")
    name = display_name.strip()
    if len(name) > 120 or any(char in name for char in "\r\n\0"):
        raise ValueError("Clip names must be a single line of at most 120 characters")

    p_name = (project_name or "Default_Project").strip()
    clip_dir = get_clip_dir(p_name, clip_id)
    idx = load_project_index(p_name)
    entry = next((c for c in idx.get("clips", []) if c.get("clip_id") == clip_id), None)
    if entry is None:
        return None

    meta_path = os.path.join(clip_dir, "meta.json")
    old_meta = None
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            old_meta = json.load(f)
        atomic_write_json(meta_path, {**old_meta, "display_name": name})

    entry["display_name"] = name
    try:
        save_project_index(p_name, idx)
    except OSError:
        if old_meta is not None:
            atomic_write_json(meta_path, old_meta)
        raise
    return name



def delete_clip_api(project_name: str, clip_id: str) -> bool:
    """Deletes a clip asset from both disk and project index."""
    return delete_clip_asset(project_name, clip_id)


def reparent_clip_api(
    project_name: str,
    clip_id: str,
    parent_clip_id: str = "",
    link_type: str = "scene_cut",
) -> bool:
    """Attaches or detaches a standalone/scene-cut clip in storyboard order."""
    return reparent_clip_asset(
        project_name=project_name,
        clip_id=clip_id,
        new_parent_clip_id=parent_clip_id or None,
        link_type=link_type,
    )


def rescan_project_api(project_name: str) -> Dict[str, Any]:
    """Forces rebuild of project index from filesystem and returns updated clip data."""
    p_name = (project_name or "Default_Project").strip()
    rebuild_project_index(p_name)
    return get_project_clips_api(p_name)

def register_clip_bin_routes() -> None:
    """Registers API routes into ComfyUI's PromptServer if running inside ComfyUI."""
    try:
        import server
        from aiohttp import web
    except ImportError:
        logger.debug("[Clip Bin API] ComfyUI server or aiohttp not available. Skipping route registration.")
        return

    prompt_server = getattr(server.PromptServer, "instance", None)
    if prompt_server is None or not hasattr(prompt_server, "routes"):
        logger.debug("[Clip Bin API] PromptServer routes not found.")
        return

    routes = prompt_server.routes
    if hasattr(prompt_server, "add_on_prompt_handler"):
        prompt_server.add_on_prompt_handler(route_storyboard_prompt)

    @routes.get("/minimax/clip_bin/list")
    async def handle_list_clips(request):
        project = request.rel_url.query.get("project", "Default_Project")
        data = await asyncio.to_thread(get_project_clips_api, project)
        return web.json_response(data)

    @routes.get("/minimax/clip_bin/asset")
    async def handle_clip_asset(request):
        """Serve a preview frame or clip video from the active library root.

        Unlike ComfyUI's /view endpoint this works for library roots outside
        the output directory.  Only direct image/video files inside a clip
        directory (no traversal, no links escaping it) are served.
        """
        project = request.rel_url.query.get("project", "Default_Project")
        clip_id = request.rel_url.query.get("clip", "")
        filename = request.rel_url.query.get("file", "")
        if not clip_id or not filename:
            return web.Response(status=400, text="Missing project, clip or file")
        if (
            filename in (".", "..")
            or os.path.basename(filename) != filename
            or "/" in filename
            or "\\" in filename
        ):
            return web.Response(status=400, text="Invalid file name")
        if not filename.lower().endswith(_CLIP_ASSET_EXTENSIONS):
            return web.Response(status=403, text="Unsupported asset type")
        try:
            clip_entry = await asyncio.to_thread(_find_clip_entry_for_asset, project, clip_id)
        except (ValueError, OSError):
            clip_entry = None
        if clip_entry is None:
            return web.Response(status=404, text="Clip not found")
        allowed_names = {os.path.normcase(name) for name in _clip_asset_names(clip_entry)}
        if os.path.normcase(filename) not in allowed_names:
            return web.Response(status=403, text="Unsupported asset type")
        try:
            clip_dir = await asyncio.to_thread(get_clip_dir, project, clip_id, False)
            clip_root = os.path.normcase(os.path.realpath(clip_dir))
            file_path = os.path.realpath(os.path.join(clip_dir, filename))
            if os.path.commonpath([clip_root, os.path.normcase(file_path)]) != clip_root:
                return web.Response(status=403, text="Access forbidden")
        except (ValueError, OSError):
            return web.Response(status=403, text="Access forbidden")
        if not os.path.isfile(file_path):
            return web.Response(status=404, text="Asset not found")
        return web.FileResponse(file_path)

    @routes.post("/minimax/clip_bin/rate")
    async def handle_rate_clip(request):
        try:
            body = await request.json()
            project = body.get("project", "Default_Project")
            clip_id = body.get("clip_id")
            rating = body.get("rating", 3)
            if not clip_id:
                return web.json_response({"success": False, "error": "Missing clip_id"}, status=400)
            success = await asyncio.to_thread(update_clip_rating_api, project, clip_id, rating)
            return web.json_response({"success": success})
        except (ValueError, TypeError) as e:
            return web.json_response({"success": False, "error": str(e)}, status=400)
        except Exception as e:
            logger.exception("[Clip Bin API] Request failed")
            return web.json_response({"success": False, "error": "Storage operation failed; see server log"}, status=500)

    @routes.post("/minimax/clip_bin/rename")
    async def handle_rename_clip(request):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            project = body.get("project", "Default_Project")
            name = await asyncio.to_thread(rename_clip_api, project, body.get("clip_id"), body.get("display_name"))
            if name is None:
                return web.json_response({"success": False, "error": "Clip not found"}, status=404)
            return web.json_response({"success": True, "display_name": name})
        except (ValueError, TypeError) as e:
            return web.json_response({"success": False, "error": str(e)}, status=400)
        except Exception:
            logger.exception("[Clip Bin API] Request failed")
            return web.json_response({"success": False, "error": "Storage operation failed; see server log"}, status=500)

    @routes.post("/minimax/clip_bin/delete")
    async def handle_delete_clip(request):
        try:
            body = await request.json()
            project = body.get("project", "Default_Project")
            clip_id = body.get("clip_id")
            if not clip_id:
                return web.json_response({"success": False, "error": "Missing clip_id"}, status=400)
            success = await asyncio.to_thread(delete_clip_api, project, clip_id)
            return web.json_response({"success": success})
        except (ValueError, TypeError) as e:
            return web.json_response({"success": False, "error": str(e)}, status=400)
        except Exception as e:
            logger.exception("[Clip Bin API] Request failed")
            return web.json_response({"success": False, "error": "Storage operation failed; see server log"}, status=500)

    @routes.post("/minimax/clip_bin/reparent")
    @routes.post("/minimax/clip_bin/reparent/reset")
    async def handle_reparent_clip(request):
        try:
            body = await request.json()
            project = body.get("project", "Default_Project")
            clip_id = body.get("clip_id")
            parent_clip_id = body.get("parent_clip_id", "") or ""
            link_type = body.get("link_type", "scene_cut")
            if not clip_id:
                return web.json_response({"success": False, "error": "Missing clip_id"}, status=400)
            reset = request.path.endswith("/reparent/reset")
            order = await asyncio.to_thread(update_clip_order, project, clip_id, parent_clip_id, link_type, reset=reset)
            return web.json_response({"success": order is not None, "order": order})
        except (ValueError, TypeError) as e:
            return web.json_response({"success": False, "error": str(e)}, status=400)
        except Exception as e:
            logger.exception("[Clip Bin API] Request failed")
            return web.json_response({"success": False, "error": "Storage operation failed; see server log"}, status=500)

    @routes.post("/minimax/clip_bin/rescan")
    async def handle_rescan_project(request):
        try:
            body = await request.json()
            project = body.get("project", "Default_Project")
            data = await asyncio.to_thread(rescan_project_api, project)
            return web.json_response({"success": True, "data": data})
        except (ValueError, TypeError) as e:
            return web.json_response({"success": False, "error": str(e)}, status=400)
        except Exception as e:
            logger.exception("[Clip Bin API] Request failed")
            return web.json_response({"success": False, "error": "Storage operation failed; see server log"}, status=500)

    @routes.get("/minimax/timeline/state")
    async def handle_get_timeline_state(request):
        project = request.rel_url.query.get("project", "Video_Edit_Project")
        session = await asyncio.to_thread(get_or_create_timeline_session, project)
        return web.json_response({
            "success": True,
            "project_name": session.project_name,
            "meta": session.meta,
        })

    @routes.post("/minimax/timeline/reset_chunk")
    async def handle_reset_timeline_chunk(request):
        try:
            body = await request.json()
            project = body.get("project", "Video_Edit_Project")
            chunk_index = int(body.get("chunk_index", 0))
            session = await asyncio.to_thread(get_or_create_timeline_session, project)
            success = await asyncio.to_thread(session.reset_chunk, chunk_index)
            return web.json_response({"success": success, "meta": session.meta})
        except Exception as e:
            return web.json_response({"success": False, "error": str(e)}, status=400)

    @routes.post("/minimax/timeline/reset_project")
    async def handle_reset_timeline_project(request):
        try:
            body = await request.json()
            project = body.get("project", "Video_Edit_Project")
            session = await asyncio.to_thread(get_or_create_timeline_session, project)
            await asyncio.to_thread(session.reset_project)
            return web.json_response({"success": True, "meta": session.meta})
        except Exception as e:
            return web.json_response({"success": False, "error": str(e)}, status=400)

    @routes.post("/minimax/timeline/export_video")
    async def handle_export_timeline_video(request):
        try:
            body = await request.json()
            project = body.get("project", "Video_Edit_Project")
            crf = int(body.get("crf", 18))
            preset = body.get("preset", "fast")
            res = await asyncio.to_thread(export_master_to_video_file, project_name=project, crf=crf, preset=preset)
            return web.json_response(res)
        except Exception as e:
            return web.json_response({"success": False, "error": str(e)}, status=400)

    @routes.get("/minimax/timeline/probe_video")
    async def handle_probe_video(request):
        video_name = request.rel_url.query.get("video", "").strip()
        project = request.rel_url.query.get("project", "Video_Edit_Project").strip()
        force_fps = float(request.rel_url.query.get("force_fps", 24.0))
        chunk_len = int(request.rel_url.query.get("chunk_length", 124))
        target_w = int(request.rel_url.query.get("target_width", 0))
        target_h = int(request.rel_url.query.get("target_height", 0))

        resolved_path = await asyncio.to_thread(resolve_video_path, video_name)
        if not resolved_path or not os.path.isfile(resolved_path):
            return web.json_response({"success": False, "error": f"Video not found: {video_name}"}, status=404)

        session = await asyncio.to_thread(get_or_create_timeline_session, project)
        await asyncio.to_thread(
            session.initialize_from_video_file,
            resolved_path,
            force_fps,
            chunk_len,
            target_w,
            target_h,
        )

        from urllib.parse import quote
        video_url = f"/minimax/timeline/video_stream?file={quote(resolved_path)}"

        return web.json_response({
            "success": True,
            "video_path": resolved_path,
            "video_url": video_url,
            "meta": session.meta,
        })

    @routes.get("/minimax/timeline/video_stream")
    async def handle_video_stream(request):
        file_path = request.rel_url.query.get("file", "").strip()
        if not file_path:
            return web.Response(status=404, text="Video file not found")
        try:
            file_path = validate_video_path(file_path)
        except (ValueError, OSError, ImportError, AttributeError):
            return web.Response(status=403, text="Access forbidden")
        if not os.path.isfile(file_path):
            return web.Response(status=404, text="Video file not found")
        return web.FileResponse(file_path)

    logger.info("[Clip Bin & Timeline API] Successfully registered routes with PromptServer.")
