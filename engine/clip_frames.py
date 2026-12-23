"""On-demand visible frames for the storyboard's IMAGE output."""

import logging
from collections import defaultdict
from pathlib import Path

import torch

from .video_path_security import VIDEO_EXTENSIONS

logger = logging.getLogger("minimax_prefix_stream")
FRAME_SLOT = 7
MASK_MODE = "Mask Edit (遮罩重绘)"
TREE_PICKER = "MiniMaxClipBinTreePicker"
APPLIER = "MiniMaxPrefixCacheApplier"


def _link(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and isinstance(value[0], str) and type(value[1]) is int)


def _walk(start, edges, stop=()):
    visited = set()
    pending = list(start)
    while pending:
        key = pending.pop()
        if key not in visited and key not in stop:
            visited.add(key)
            pending.extend(edges.get(key, ()))
    return visited


def _preview_only(node):
    """Conservative fallback for side sinks without an explicit execution target."""
    name = node.get("class_type", "").lower()
    if any(word in name for word in ("save", "export", "write", "record")):
        return False
    return name.endswith("preview") or name in ("previewimage", "previewmask", "previewanimation")


def route_storyboard_prompt(request):
    """Detach inactive masks in the queued API prompt, never the saved canvas.

    Dropping the mask link alone still schedules editors and tracking previews
    that are output nodes. Remove only the private mask branch, retaining inputs
    required by the rest of the workflow and explicit partial execution targets.
    """
    graph = request.get("prompt")
    if not isinstance(graph, dict):
        return request
    trees = {key: node["inputs"] for key, node in graph.items()
             if isinstance(node, dict) and node.get("class_type") == TREE_PICKER
             and isinstance(node.get("inputs"), dict)}
    if not trees:
        return request
    targets = request.get("partial_execution_targets")
    if targets is not None:
        targets = [str(key) for key in targets]
        request = dict(request, partial_execution_targets=targets)
    queued = dict(graph)
    detached = set()
    frame_sources = set()
    appliers = set()
    for key, node in graph.items():
        if not isinstance(node, dict) or node.get("class_type") != APPLIER:
            continue
        appliers.add(key)
        inputs = node.get("inputs", {})
        prev = inputs.get("context_latent")
        mask = inputs.get("mask")
        if not _link(prev) or prev[1] != 0 or prev[0] not in trees or not _link(mask):
            continue
        mode = trees[prev[0]].get("mode")
        # The standalone target-latent editing path has no storyboard switch.
        if not isinstance(mode, str) or not mode.startswith(("Auto", "Strict", "Force Initial")):
            continue
        target = inputs.get("target_latent")
        if _link(target) and graph.get(target[0], {}).get("class_type") != "MiniMaxH3ReferenceToVideo":
            continue
        queued[key] = dict(node, inputs={k: v for k, v in inputs.items() if k != "mask"})
        detached.add(tuple(mask))
        frame_sources.add(prev[0])

    if detached:
        upstream, downstream = defaultdict(set), defaultdict(set)
        frames = set()
        consumers = defaultdict(set)
        for key, node in queued.items():
            for link in node.get("inputs", {}).values():
                if not _link(link):
                    continue
                upstream[key].add(link[0])
                downstream[link[0]].add(key)
                if link[0] in frame_sources and link[1] == FRAME_SLOT:
                    frames.add(key)
                consumers[tuple(link)].add(key)

        # Include sibling previews fed by intermediate tracking data. Do not
        # fan out from a shared loader, conditioning, or another picker output.
        boundary = trees.keys() | appliers
        branch = _walk((key for key, slot in detached), upstream, stop=boundary)
        track = branch & _walk(frames, downstream, stop=appliers)
        # Walk only the sockets used along the route to the mask. A tracker
        # may also supply an independent IMAGE, AUDIO or other output.
        mask_ports = set(detached)
        for key in branch:
            for link in queued.get(key, {}).get("inputs", {}).values():
                if _link(link) and link[0] in track:
                    mask_ports.add(tuple(link))
        side_roots = {key for port in mask_ports for key in consumers[port] if key not in branch}
        side = _walk(side_roots, downstream, stop=boundary | branch)
        candidates = branch | side
        # A join with an independent branch (e.g. the main image pipeline)
        # still owns that branch's inputs. Explicit output requests win too.
        main = _walk(appliers, downstream)
        joins = set()
        for key in side:
            external = upstream[key] - candidates - frame_sources
            if not external:
                continue
            # Extra labels, palette and font inputs don't make a terminal
            # tracking preview a generation output. A sampler-fed preview does.
            if (not downstream[key] and _preview_only(queued[key])
                    and not external.intersection(main)):
                continue
            joins.add(key)
        # A side output is optional only when it is recognizably a preview.
        # Keep saves and unknown sinks even if fed from the same tracking port.
        independent = {key for key in side if not downstream[key] and not _preview_only(queued[key])}
        required = (queued.keys() - candidates) | _walk(joins, downstream)
        required.update(independent)
        required.update(targets or ())
        keep = _walk(required, upstream)
        queued = {key: node for key, node in queued.items() if key in keep}
        logger.info("[Storyboard] Skipped %d mask-only nodes for continuation.", len(graph) - len(queued))

    for key, inputs in trees.items():
        queued[key] = dict(graph[key], inputs=dict(inputs))
    return mark_frame_requests(dict(request, prompt=queued))


def mark_frame_requests(request):
    """Include output demand in Comfy's input cache key before queueing.

    A runtime PROMPT check alone would reuse a cached empty result when
    connecting SAM to a previously unused output.
    """
    graph = request.get("prompt", {})
    if not isinstance(graph, dict):
        return request
    pickers = {key: node["inputs"] for key, node in graph.items()
               if isinstance(node, dict) and node.get("class_type") == TREE_PICKER
               and isinstance(node.get("inputs"), dict)}
    if not pickers:
        return request
    for inputs in pickers.values():
        inputs.pop("frames_requested", None)
    targets = request.get("partial_execution_targets")
    pending = list(graph if targets is None else targets)
    seen = set()
    while pending:
        key = str(pending.pop())
        if key in seen:
            continue
        seen.add(key)
        node = graph.get(key)
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        for link in node["inputs"].values():
            if not _link(link):
                continue
            if link[0] in pickers and link[1] == FRAME_SLOT:
                pickers[link[0]]["frames_requested"] = True
            if targets is not None:
                pending.append(link[0])
    return request


def clip_video_path(directory, filename):
    """Accept only a regular local video belonging to this exact clip."""
    if (not isinstance(filename, str) or not filename or any(c in filename for c in "/\\:")
            or Path(filename).suffix.lower() not in VIDEO_EXTENSIONS):
        return None
    root = Path(directory).resolve()
    path = root / filename
    if path.is_file() and path.resolve() == path:
        return path
    return None


def _read_video(path, full, prefix, count, height, width):
    import av

    # Keep decoding frame-index based. Seeking by seconds or adding an fps
    # filter can duplicate a frame at the prefix boundary.
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        stream = container.streams.video[0]
        if (stream.height, stream.width) != (height, width):
            raise ValueError("video resolution differs from H3 canvas")
        if stream.average_rate and abs(float(stream.average_rate) - 24) > 0.05:
            raise ValueError("video frame rate differs from H3")
        if stream.frames not in (0, full, full - prefix):
            raise ValueError("video length does not match full or visible clip")
        # Containers without a frame count need up to 'prefix' extra frames
        # buffered until EOF tells us which of the two layouts was archived.
        start = prefix if stream.frames == full else 0
        size = count if stream.frames else count + prefix
        images = torch.empty((size, height, width, 3), dtype=torch.float32, device="cpu")
        seen = 0
        for frame in container.decode(stream):
            seen += 1
            if seen > full or getattr(frame, "rotation", 0) or (frame.height, frame.width) != (height, width):
                raise ValueError("unexpected video layout")
            index = seen - 1 - start
            if 0 <= index < size:
                images[index].copy_(torch.from_numpy(frame.to_ndarray(format="rgb24")))
            if stream.frames and seen == start + count and count < full - prefix:
                return images.div_(255)
        if seen not in (full, full - prefix) or (stream.frames and stream.frames != seen):
            raise ValueError("decoded video frame count mismatch")
        offset = prefix if not stream.frames and seen == full else 0
        return images[offset:offset+count].div_(255)


def visible_frames(path, video, full, prefix, end, vae, decode, tail=0):
    """Match the edited latent's snapped end and exclude its protected head."""
    h, w = video.shape[-2] * 16, video.shape[-1] * 16
    visible_end = min(end, full - tail)
    if not 0 <= prefix < visible_end <= end <= full:
        raise ValueError("镜头的前缀或裁剪范围无效，无法输出可见视频帧。")
    if path:
        try:
            return _read_video(path, full - tail, prefix, visible_end-prefix, h, w)
        except (ImportError, AttributeError, ValueError, OSError, IndexError, RuntimeError) as exc:
            logger.warning("[Tree Picker] Cannot align %s (%s). Falling back to H3 VAE.", path, exc)
    if vae is None:
        raise ValueError("没有匹配的归档视频，请给故事板树谱连接 H3 视频 VAE (video_vae)。")
    frames = decode(vae, video)
    if (not isinstance(frames, torch.Tensor) or frames.ndim != 4
            or tuple(frames.shape[:3]) != (end, h, w) or frames.shape[-1] < 3):
        raise ValueError(f"H3 video VAE must decode {end} frames at {w}×{h}.")
    return frames[prefix:visible_end, :, :, :3].to(device="cpu", dtype=torch.float32).contiguous()
