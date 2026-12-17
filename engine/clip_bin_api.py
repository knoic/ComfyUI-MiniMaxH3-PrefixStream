"""HTTP API endpoints for MiniMax H3 Clip Bin web frontend integration."""

import os
import json
import logging
import asyncio
from .video_path_security import validate_video_path
from urllib.parse import urlencode
from typing import Dict, Any, List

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
    reparent_clip_asset,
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

@project_locked
def _get_single_project_clips_locked(project_name: str) -> Dict[str, Any]:
    """Retrieves full clip metadata and relative thumbnail paths for one project under its lock."""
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

        # Determine relative subfolder for ComfyUI /view API
        try:
            subfolder = os.path.relpath(clip_dir, base_dir)
        except Exception:
            subfolder = os.path.join("minimax_h3_bins", p_name, clip_id)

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
        video_url = "/view?" + urlencode({"filename": video_file, "subfolder": subfolder, "type": "output"}) if has_video else ""

        enriched = dict(c)
        enriched["merge_parent_clip_ids"] = merge_parents.get(clip_id, [])
        enriched["thumbnail_file"] = preview_file
        enriched["subfolder"] = subfolder
        enriched["thumbnail_url"] = "/view?" + urlencode({"filename": preview_file, "subfolder": subfolder, "type": "output"}) if preview_file else ""
        enriched["tail_frame_url"] = "/view?" + urlencode({"filename": "tail_frame.png", "subfolder": subfolder, "type": "output"}) if os.path.isfile(tail_path) else ""
        enriched["first_frame_url"] = "/view?" + urlencode({"filename": "first_frame.png", "subfolder": subfolder, "type": "output"}) if os.path.isfile(first_path) else ""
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

    @routes.get("/minimax/clip_bin/list")
    async def handle_list_clips(request):
        project = request.rel_url.query.get("project", "Default_Project")
        data = await asyncio.to_thread(get_project_clips_api, project)
        return web.json_response(data)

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
    async def handle_reparent_clip(request):
        try:
            body = await request.json()
            project = body.get("project", "Default_Project")
            clip_id = body.get("clip_id")
            parent_clip_id = body.get("parent_clip_id", "") or ""
            link_type = body.get("link_type", "scene_cut")
            if not clip_id:
                return web.json_response({"success": False, "error": "Missing clip_id"}, status=400)
            success = await asyncio.to_thread(reparent_clip_api, project, clip_id, parent_clip_id, link_type)
            return web.json_response({"success": success})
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
