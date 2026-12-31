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
PICKERS = (TREE_PICKER, "MiniMaxClipBinPicker", "PrefixStreamClipBinPicker")
APPLIER = "MiniMaxPrefixCacheApplier"
SECOND_PASS = "MiniMaxSecondPassPrepare"
SAVERS = ("PrefixStreamClipBinSaver", "MiniMaxClipBinSaver")
STAGE_TWO_PASS = "two_pass"
STAGE_PASS1_ONLY = "pass1_only"
STAGE_PASS2_ONLY = "pass2_only"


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


def _is_pass2_boundary(node):
    ctype = str((node or {}).get("class_type") or "")
    if ctype in SAVERS or ctype in ("MiniMaxContextAVVAEDecode", "MiniMaxLoopTakeSelector"):
        return True
    low = ctype.lower()
    return (
        "vaedecode" in low
        or ctype.startswith("VHS_")
        or any(w in low for w in ("save", "export", "preview"))
    )


def _find_upstream_of_type(start_id, graph, class_types, stop=()):
    pending = [start_id]
    seen = set()
    while pending:
        nid = pending.pop()
        if nid in seen or nid in stop:
            continue
        seen.add(nid)
        node = graph.get(nid)
        if not isinstance(node, dict):
            continue
        if node.get("class_type") in class_types:
            return nid
        for val in (node.get("inputs") or {}).values():
            if _link(val):
                pending.append(val[0])
    return None


def _uses_continuous_split_noise(p2_id, graph, downstream):
    """Return True if a Pass-2 sampler downstream of p2_id is fed by DisableNoise / EmptyNoise."""
    seen = set()
    pending = [p2_id]
    while pending:
        cur = pending.pop()
        if cur in seen:
            continue
        node = graph.get(cur)
        if not isinstance(node, dict):
            continue
        if cur != p2_id and _is_pass2_boundary(node):
            continue
        seen.add(cur)
        noise_in = (node.get("inputs") or {}).get("noise")
        if _link(noise_in):
            if _find_upstream_of_type(noise_in[0], graph, ("DisableNoise", "EmptyNoise")):
                return True
        for nxt in downstream.get(cur, ()):
            if nxt not in seen:
                pending.append(nxt)
    return False


def _route_two_pass_stage(graph, targets):
    """Apply pass1_only / pass2_only prompt routing when MiniMaxSecondPassPrepare is present."""
    p2_ids = [
        k for k, n in graph.items()
        if isinstance(n, dict) and n.get("class_type") == SECOND_PASS
        and isinstance(n.get("inputs"), dict)
    ]
    if not p2_ids:
        return graph

    queued = {k: dict(v, inputs=dict(v.get("inputs") or {})) if isinstance(v, dict) else v for k, v in graph.items()}
    orig_upstream, orig_downstream = defaultdict(set), defaultdict(set)
    for key, node in queued.items():
        if not isinstance(node, dict):
            continue
        for val in node.get("inputs", {}).values():
            if _link(val):
                orig_upstream[key].add(val[0])
                orig_downstream[val[0]].add(key)
    orig_sinks = {k for k in queued if not orig_downstream[k]} | set(targets or ())
    removed_sinks = set()
    changed = False

    for p2_id in p2_ids:
        p2_node = queued.get(p2_id)
        if not isinstance(p2_node, dict):
            continue
        p2_inputs = p2_node["inputs"]
        s1_link = p2_inputs.get("first_pass_latent")
        p2_ctx_link = p2_inputs.get("clip_context")
        if not _link(s1_link):
            continue

        app_id = None
        for key in ("model", "conditioning", "first_pass_latent"):
            cand = p2_inputs.get(key)
            if _link(cand):
                app_id = _find_upstream_of_type(cand[0], queued, (APPLIER,), stop=set(PICKERS))
                if app_id:
                    break
        picker_id = None
        if _link(p2_ctx_link):
            picker_id = _find_upstream_of_type(p2_ctx_link[0], queued, PICKERS)
        if not picker_id and app_id:
            ctx_in = queued[app_id]["inputs"].get("context_latent")
            if _link(ctx_in):
                picker_id = _find_upstream_of_type(ctx_in[0], queued, PICKERS)
        if not picker_id:
            for k, n in queued.items():
                if isinstance(n, dict) and n.get("class_type") in SAVERS:
                    cctx = (n.get("inputs") or {}).get("clip_context")
                    if _link(cctx):
                        picker_id = _find_upstream_of_type(cctx[0], queued, PICKERS)
                        if picker_id:
                            break
        if not picker_id:
            continue

        picker_inputs = queued[picker_id].get("inputs") or {}
        mode = str(picker_inputs.get("mode") or "")
        if mode == MASK_MODE:
            continue
        stage = str(picker_inputs.get("sampling_stage") or STAGE_TWO_PASS).strip()
        if stage not in (STAGE_PASS1_ONLY, STAGE_PASS2_ONLY):
            continue
        if stage == STAGE_PASS2_ONLY and str(picker_inputs.get("bridge_selection") or "").strip():
            continue
        if _uses_continuous_split_noise(p2_id, queued, orig_downstream):
            logger.info("[Two-Pass Stage] Continuous SplitSigmas + DisableNoise detected on %s; keeping both passes intact.", p2_id)
            continue

        if stage == STAGE_PASS1_ONLY:
            # Walk downstream from p2_id through non-boundary Pass-2 sampling nodes only.
            pass2_sub = set()
            pending = [p2_id]
            while pending:
                cur = pending.pop()
                if cur in pass2_sub:
                    continue
                node = queued.get(cur)
                if not isinstance(node, dict):
                    continue
                if cur != p2_id and _is_pass2_boundary(node):
                    continue
                pass2_sub.add(cur)
                for nxt in orig_downstream.get(cur, ()):
                    if nxt not in pass2_sub:
                        pending.append(nxt)

            ctx_fallback = list(p2_ctx_link) if _link(p2_ctx_link) else [picker_id, 6]
            for key, node in queued.items():
                if key in pass2_sub or not isinstance(node, dict):
                    continue
                inputs = node["inputs"]
                for ikey, val in list(inputs.items()):
                    if _link(val) and val[0] in pass2_sub:
                        if val[0] == p2_id and val[1] == 3:
                            inputs[ikey] = list(ctx_fallback)
                        else:
                            inputs[ikey] = list(s1_link)
                        changed = True
            removed_sinks.update(pass2_sub)
            changed = True
            logger.info("[Two-Pass Stage] pass1_only: bypassed %d Pass-2 nodes for picker %s.",
                        len(pass2_sub), picker_id)

        elif stage == STAGE_PASS2_ONLY:
            if _link(p2_ctx_link):
                p2_inputs.pop("first_pass_latent", None)
                changed = True
                logger.info("[Two-Pass Stage] pass2_only: detached Pass-1 sampler input on %s (loads from clip_context).", p2_id)
            else:
                if not app_id:
                    continue
                applier_lat_link = [app_id, 3]
                old_s1_src = s1_link[0]
                p2_inputs["first_pass_latent"] = list(applier_lat_link)
                for key, node in queued.items():
                    if not isinstance(node, dict):
                        continue
                    if node.get("class_type") in SAVERS:
                        lat_in = node["inputs"].get("latent")
                        if _link(lat_in) and lat_in[0] == old_s1_src:
                            node["inputs"]["latent"] = list(applier_lat_link)
                changed = True
                logger.info("[Two-Pass Stage] pass2_only: rewired Pass-2 input to %s[3] for picker %s.", app_id, picker_id)

    if not changed:
        return graph

    new_upstream = defaultdict(set)
    for key, node in queued.items():
        if not isinstance(node, dict):
            continue
        for val in node.get("inputs", {}).values():
            if _link(val):
                new_upstream[key].add(val[0])
    keep = _walk(orig_sinks - removed_sinks, new_upstream)
    return {key: node for key, node in queued.items() if key in keep}


def route_storyboard_prompt(request):
    """Detach inactive masks and apply Pass-1/Pass-2 stage routing in the queued API prompt."""
    graph = request.get("prompt")
    if not isinstance(graph, dict):
        return request
    targets = request.get("partial_execution_targets")
    if targets is not None:
        targets = [str(key) for key in targets]
        request = dict(request, partial_execution_targets=targets)
    trees = {key: node["inputs"] for key, node in graph.items()
             if isinstance(node, dict) and node.get("class_type") == TREE_PICKER
             and isinstance(node.get("inputs"), dict)}
    if not trees:
        routed = _route_two_pass_stage(graph, targets)
        return dict(request, prompt=routed) if routed is not graph else request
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
        if key in queued:
            queued[key] = dict(graph[key], inputs=dict(inputs))
    queued = _route_two_pass_stage(queued, targets)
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
