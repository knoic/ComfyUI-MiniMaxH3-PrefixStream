"""Dynamic Rolling Scene Anchor selector for multi-scene One-Take continuations.

Walks the current Clip Bin branch from root to parent and promotes a new local
``scene_root`` only when ALL three guards hold:
1. Two consecutive clips have left the current root (``framing < leave_threshold``).
2. Those two clips share similar framing (``adj_framing >= settle_threshold``),
   confirming the camera has actually settled inside a new scene rather than sprinting.
3. The candidate clip's spatial MID+HF sharpness (ch 0..13) is healthy (>= ``min_sharp_ratio``
   of the old root) and strictly finite, preventing blurry/degraded anchor poisoning.

Returns ``(active_root_tensor, info_dict)`` without mutating Clip Bin state or disk files.
"""
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .one_take import history_scores
except (ImportError, ValueError):
    from pipeline.one_take import history_scores

log = logging.getLogger("minimax_prefix_stream")

DEFAULT_LEAVE_FRAMING = 0.65
DEFAULT_SETTLE_FRAMING = 0.85
DEFAULT_GLIDE_MIN_FRAMING = 0.35
DEFAULT_GLIDE_MAX_DRIFT = 0.60
DEFAULT_MIN_SHARP_RATIO = 0.70


def _spatial_sharpness(video_5d: torch.Tensor) -> float:
    if video_5d.ndim != 5 or int(video_5d.shape[1]) < 14 or int(video_5d.shape[2]) < 5:
        return 0.0
    t_end = max(5, int(video_5d.shape[2]) - 5)
    ch = video_5d[0, :14, :t_end].float().transpose(0, 1)  # [T, 14, H, W]
    if not bool(torch.isfinite(ch).all()):
        return 0.0
    s7 = F.avg_pool2d(F.pad(ch, (3, 3, 3, 3), mode="replicate"), 7, 1)
    return float((ch - s7).square().mean().sqrt().item())


def _align_root_length(video_5d: torch.Tensor, limit: Optional[int] = None) -> Optional[torch.Tensor]:
    if video_5d is None or video_5d.ndim != 5 or tuple(video_5d.shape[:2]) != (1, 24):
        return None
    length = min(int(limit), int(video_5d.shape[2])) if limit is not None else int(video_5d.shape[2])
    length -= (length - 2) % 5
    if length < 7:
        return None
    return video_5d[:, :, :length]


def _prefix_tail(video_5d: torch.Tensor, steps: int = 12) -> Optional[torch.Tensor]:
    if video_5d is None or video_5d.ndim != 5 or int(video_5d.shape[2]) < 7:
        return None
    t = min(int(steps), int(video_5d.shape[2]))
    t -= (t - 2) % 5
    if t < 7:
        return None
    return video_5d[:, :, -t:]


def select_rolling_scene_root(
    chain_clips: List[Dict[str, Any]],
    load_latent: Callable[[str], Optional[torch.Tensor]],
    leave_threshold: float = DEFAULT_LEAVE_FRAMING,
    settle_threshold: float = DEFAULT_SETTLE_FRAMING,
    min_sharp_ratio: float = DEFAULT_MIN_SHARP_RATIO,
    tail_steps: int = 12,
) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
    """Select the active scene root along ``chain_clips`` (ordered root -> parent).

    Each item in ``chain_clips`` must carry ``"clip_id"`` and optional ``"parent_end_steps"``.
    """
    if not chain_clips:
        return None, {"promoted": False, "reason": "empty_chain", "promotions": 0}

    first_id = chain_clips[0]["clip_id"]
    first_raw = load_latent(first_id)
    active_root = _align_root_length(first_raw)
    if active_root is None:
        return None, {"promoted": False, "reason": "invalid_root", "promotions": 0}

    active_id = first_id
    active_sharp = _spatial_sharpness(active_root)
    promotions = 0
    history_events: List[Dict[str, Any]] = []
    leave_streak: List[Tuple[str, torch.Tensor, torch.Tensor]] = []
    gliding_root: Optional[torch.Tensor] = None
    gliding_id: Optional[str] = None

    for entry in chain_clips[1:]:
        cid = entry["clip_id"]
        v_raw = load_latent(cid)
        v_aligned = _align_root_length(v_raw)
        v_tail = _prefix_tail(v_aligned, steps=tail_steps) if v_aligned is not None else None
        if v_aligned is None or v_tail is None or not bool(torch.isfinite(v_aligned).all()):
            leave_streak.clear()
            continue

        sc_old = history_scores(active_root, v_tail)
        if sc_old is None:
            leave_streak.clear()
            continue
        framing_old = float(sc_old[2])

        if framing_old < float(leave_threshold):
            leave_streak.append((cid, v_aligned, v_tail))
            if len(leave_streak) >= 2:
                prev_id, prev_v, _ = leave_streak[-2]
                cur_id, cur_v, cur_tail = leave_streak[-1]
                sc_adj = history_scores(prev_v, cur_tail)
                adj_drift = float(sc_adj[0]) if sc_adj is not None else 9.9
                adj_framing = float(sc_adj[2]) if sc_adj is not None else -1.0
                cand_sharp = _spatial_sharpness(prev_v)
                sharp_ok = active_sharp <= 1e-6 or cand_sharp >= float(min_sharp_ratio) * active_sharp
                if adj_framing >= float(settle_threshold) and sharp_ok:
                    history_events.append(
                        {
                            "from_root": active_id,
                            "to_root": cur_id,
                            "preceded_by": prev_id,
                            "tier": "locked",
                            "framing_old": round(framing_old, 3),
                            "adj_framing": round(adj_framing, 3),
                            "sharp_ratio": round(cand_sharp / max(active_sharp, 1e-6), 3),
                        }
                    )
                    log.info(
                        "[Rolling Anchor] Promoted %s -> %s (settled after %s, adj_framing=%.3f, sharp_ratio=%.3f)",
                        active_id,
                        cur_id,
                        prev_id,
                        adj_framing,
                        cand_sharp / max(active_sharp, 1e-6),
                    )
                    active_root = cur_v
                    active_id = cur_id
                    active_sharp = cand_sharp
                    gliding_root = None
                    gliding_id = None
                    promotions += 1
                    leave_streak.clear()
                else:
                    # Tier-2 Gliding-Environment Anchor: track the freshest sharp clip inside a
                    # sustained moving scene (e.g. Steadicam gliding through street/alley/forest)
                    # without locking framing or pulling back camera motion.
                    if (
                        adj_framing >= float(DEFAULT_GLIDE_MIN_FRAMING)
                        and adj_drift <= float(DEFAULT_GLIDE_MAX_DRIFT)
                        and sharp_ok
                    ):
                        gliding_root = prev_v
                        gliding_id = prev_id
                    # Keep the latest clip as candidate in case the next shot settles with it.
                    leave_streak = [(cur_id, cur_v, cur_tail)]
        else:
            leave_streak.clear()
            gliding_root = None
            gliding_id = None

    return active_root, {
        "promoted": promotions > 0,
        "promotions": promotions,
        "initial_root_id": first_id,
        "active_root_id": active_id,
        "gliding_root": gliding_root,
        "gliding_root_id": gliding_id,
        "events": history_events,
    }


def resolve_branch_chain(project: str, clip_id: str, load_project_index: Callable[[str], Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Walk parent links from ``clip_id`` back to scene root, stopping at ``scene_cut``."""
    clips = {item["clip_id"]: item for item in load_project_index(project)["clips"]}
    rev: List[Dict[str, Any]] = []
    seen = set()
    key = clip_id
    while key in clips and key not in seen:
        seen.add(key)
        item = clips[key]
        rev.append(item)
        if not item.get("parent_clip_id") or item.get("link_type") == "scene_cut":
            if item.get("minimax_video_start_step") or item.get("minimax_prefix_frames"):
                return []
            rev.reverse()
            return rev
        if item.get("link_type") not in (None, "", "continue"):
            return []
        key = item["parent_clip_id"]
    return []
