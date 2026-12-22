"""Scene-root Ref2V-Latent helper (tail append into minimax_refs).

Appends a short phase-0 aligned scene-root video latent block to the tail of
``conditioning[*][1]["minimax_refs"]`` after text encoding so DiT can read
non-timeline appearance context without prompt edits or VAE round-trips.
Skipped automatically when the user supplies an external ref_video or uses Off.
"""
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

log = logging.getLogger("minimax_prefix_stream")

ROOT_REF2V_TAG = "_minimax_root_ref2v"


def is_root_ref2v_enabled(anchor_sink_mode: Any) -> bool:
    """Return True for all active anti-degradation modes, False for Off/disabled."""
    text = str(anchor_sink_mode or "").strip().lower()
    if not text or text.startswith("off") or text in ("none", "0", "disabled"):
        return False
    return True


def has_external_video_reference(conditioning: Any) -> bool:
    """Return True iff conditioning carries a user-supplied video reference."""
    for item in conditioning or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], dict):
            continue
        for ref in item[1].get("minimax_refs") or []:
            if (
                isinstance(ref, dict)
                and not ref.get(ROOT_REF2V_TAG)
                and ref.get("kind") in ("video", "video_audio")
            ):
                return True
    return False


def _extract_video_tensor(obj: Any) -> Optional[torch.Tensor]:
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, dict) and "samples" in obj:
        samples = obj["samples"]
        if isinstance(samples, torch.Tensor) and not getattr(samples, "is_nested", False):
            return samples
        if hasattr(samples, "unbind"):
            return samples.unbind()[0]
    return None


def select_root_ref_window(root_t: int, target_t: int) -> Optional[Tuple[int, int]]:
    """Select a phase-0 aligned (start_step, ref_steps) window inside the VRAM-safe budget.

    Targets <= 42 latent steps (124f / 141f) receive 12 clean root steps (total <= 54);
    longer windows (> 42 steps, e.g. 158f / 175f) receive 7 clean root steps so total
    sequence length stays within the verified 54-step single-GPU budget.
    """
    rt = int(root_t)
    tt = int(target_t)
    if rt < 7:
        return None
    ref_steps = 12 if (tt <= 42 and rt >= 12) else 7
    start_step = max(0, ((rt - ref_steps - 5) // 5) * 5)
    if start_step + ref_steps > rt:
        start_step = max(0, ((rt - ref_steps) // 5) * 5)
    if start_step + ref_steps > rt:
        return None
    return start_step, ref_steps


def append_root_video_ref(
    conditioning: List[Any],
    root_video: Any,
    target_video: Optional[torch.Tensor] = None,
    start_step: Optional[int] = None,
    ref_steps: Optional[int] = None,
) -> Tuple[List[Any], Optional[Dict[str, int]]]:
    """Append a tagged clean root video latent block to the tail of minimax_refs.

    Returns ``(conditioning_out, info_dict)``; on skip/incompatibility returns
    ``(conditioning, None)`` without mutating the caller's list or dicts.
    """
    if not conditioning or has_external_video_reference(conditioning):
        return conditioning, None

    r = _extract_video_tensor(root_video)
    if r is None or r.ndim != 5 or tuple(r.shape[:2]) != (1, 24) or int(r.shape[2]) < 7:
        return conditioning, None

    if target_video is not None:
        tv = _extract_video_tensor(target_video)
        if tv is None or tv.ndim != 5 or tuple(r.shape[3:]) != tuple(tv.shape[3:]):
            return conditioning, None
        target_t = int(tv.shape[2])
    else:
        target_t = 47

    if start_step is None or ref_steps is None:
        window = select_root_ref_window(int(r.shape[2]), target_t)
        if window is None:
            return conditioning, None
        s0, count = window
    else:
        s0, count = int(start_step), int(ref_steps)
        if s0 < 0 or s0 % 5 != 0 or count < 5 or s0 + count > int(r.shape[2]):
            return conditioning, None

    z = r[:, :, s0 : s0 + count].detach().float().cpu().contiguous().clone()
    if not bool(torch.isfinite(z).all()):
        return conditioning, None

    ref_block = {
        "kind": "video",
        "latent_t": int(z.shape[2]),
        "latent_h": int(z.shape[3]),
        "latent_w": int(z.shape[4]),
        "ref_audio_t": 0,
        "latent": z,
        "audio_latent": None,
        ROOT_REF2V_TAG: True,
    }

    out: List[Any] = []
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], dict):
            out.append(item)
            continue
        embedding, extra = item
        updated = dict(extra)
        prior_refs = [
            dict(rb)
            for rb in (updated.get("minimax_refs") or ())
            if not (isinstance(rb, dict) and rb.get(ROOT_REF2V_TAG))
        ]
        prior_refs.append(dict(ref_block))
        updated["minimax_refs"] = prior_refs
        out.append([embedding, updated])

    info = {"start_step": s0, "end_step": s0 + count, "ref_steps": count}
    return out, info


class MiniMaxRef2VLatentInject:
    """Standalone helper node wrapping append_root_video_ref for manual debugging."""

    CATEGORY = "MiniMaxH3/Experimental"
    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "inject"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "scene_root": ("LATENT",),
                "start_step": ("INT", {"default": 30, "min": 0, "max": 10000, "step": 5}),
                "ref_steps": ("INT", {"default": 12, "min": 5, "max": 100}),
            }
        }

    def inject(self, conditioning, scene_root, start_step=30, ref_steps=12):
        out_cond, info = append_root_video_ref(
            conditioning,
            scene_root,
            start_step=start_step,
            ref_steps=ref_steps,
        )
        if info is None:
            raise ValueError(
                f"Incompatible scene_root or external video reference for [{start_step}:{start_step + ref_steps}]"
            )
        log.info(
            "[Ref2V-Latent] Appended tail video ref [%d:%d] (%d steps)",
            info["start_step"],
            info["end_step"],
            info["ref_steps"],
        )
        return (out_cond,)
