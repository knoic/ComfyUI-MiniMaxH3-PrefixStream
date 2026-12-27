"""Native H3 scene-root audio reference helper (on-manifold Ref2A in minimax_refs).

Appends a short active-speech audio latent slice from the clean Shot-1 scene root
into ``conditioning[*][1]["minimax_refs"]`` as a native ``kind="audio"`` block
(strictly without a ``"latent"`` key, matching ComfyUI's ``MiniMaxH3ReferenceToVideo``
schema). This keeps 32D BigVGAN latents 100% on-manifold while giving H3's DiT
clean Root voice timbre and studio noise-floor KV tokens across 1-3+ minute chains.

Automatically skipped when the user already supplied an external audio reference.
"""
from typing import Any, Dict, List, Optional, Tuple

import torch

ROOT_REF2A_TAG = "_minimax_root_ref2a"
DEFAULT_REF2A_TICKS = 80  # 2.0s at 40 Hz -> 160 DiT audio tokens (~0.6% seq len)
MIN_REF2A_TICKS = 20      # 0.5s minimum


def has_external_audio_reference(conditioning: Any) -> bool:
    """Return True iff conditioning already carries a user-supplied audio reference."""
    for item in conditioning or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], dict):
            continue
        for ref in item[1].get("minimax_refs") or []:
            if not isinstance(ref, dict) or ref.get(ROOT_REF2A_TAG):
                continue
            if ref.get("kind") in ("audio", "video_audio") or ref.get("audio_latent") is not None:
                return True
    return False


def _extract_audio_tensor(obj: Any) -> Optional[torch.Tensor]:
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, dict) and "samples" in obj:
        samples = obj["samples"]
        if hasattr(samples, "is_nested") and getattr(samples, "is_nested", False) and hasattr(samples, "unbind"):
            parts = samples.unbind()
            if len(parts) >= 2:
                return parts[1]
        elif torch.is_tensor(samples) and samples.ndim == 4:
            return samples
    return None


def select_root_audio_window(
    root_audio: Any,
    target_ticks: int = DEFAULT_REF2A_TICKS,
) -> Optional[Tuple[int, int]]:
    """Select an interior active-speech (start_tick, ref_ticks) window from root audio.

    Scores candidate windows by temporal modulation energy (speech dynamics rather than
    static hum or silence pauses) while avoiding clip-edge boundary transients.
    """
    a = _extract_audio_tensor(root_audio)
    if a is None or a.ndim != 4 or int(a.shape[0]) != 1 or int(a.shape[1]) != 32:
        return None
    t_total = int(a.shape[-1])
    if t_total < MIN_REF2A_TICKS:
        return None
    if not bool(torch.isfinite(a).all()):
        return None

    win = min(max(MIN_REF2A_TICKS, int(target_ticks)), t_total)
    margin = 4 if t_total >= win + 8 else 0
    lo = margin
    hi = t_total - margin - win
    if hi <= lo:
        return lo, win

    af = a[0].detach().float().cpu()  # [32, S, T]
    # Per-tick temporal modulation energy peaks on articulate speech, stays low on silence/hum.
    td = (af[..., 1:] - af[..., :-1]).pow(2).mean(dim=(0, 1)).sqrt()  # [T-1]
    amp = af.pow(2).mean(dim=(0, 1)).sqrt()  # [T]

    best_s0 = lo
    best_score = -1.0
    stride = 4 if (hi - lo) >= 16 else 1
    for s0 in range(lo, hi + 1, stride):
        e = s0 + win
        mod_med = float(td[s0 : e - 1].median().item())
        amp_med = float(amp[s0:e].median().item())
        # Reject extreme spikes while rewarding sustained articulate speech modulation.
        amp_p95 = float(torch.quantile(amp[s0:e], 0.95).item())
        spike_pen = 1.0 / (1.0 + max(0.0, amp_p95 / max(amp_med, 1e-4) - 1.6))
        score = mod_med * amp_med * spike_pen
        if score > best_score:
            best_score = score
            best_s0 = s0
    return int(best_s0), int(win)


def has_active_speech(
    root_audio: Any,
    min_mod_rms: float = 0.25,
    min_peak_ratio: float = 1.20,
) -> bool:
    """Return True if ``root_audio`` contains sustained vocal modulation (speech vs flat ambience)."""
    a = _extract_audio_tensor(root_audio)
    if a is None or a.ndim != 4 or int(a.shape[0]) != 1 or int(a.shape[1]) != 32 or int(a.shape[-1]) < MIN_REF2A_TICKS:
        return False
    if not bool(torch.isfinite(a).all()):
        return False
    af = a[0].detach().float().cpu()
    td = (af[..., 1:] - af[..., :-1]).pow(2).mean(dim=(0, 1)).sqrt()
    amp = af.pow(2).mean(dim=(0, 1)).sqrt()
    mod_p75 = float(torch.quantile(td, 0.75).item())
    amp_p80 = float(torch.quantile(amp, 0.80).item())
    amp_p20 = float(torch.quantile(amp, 0.20).item())
    return mod_p75 >= float(min_mod_rms) and (amp_p80 / max(amp_p20, 1e-4)) >= float(min_peak_ratio)


def append_root_audio_ref(
    conditioning: List[Any],
    root_audio: Any,
    ref_ticks: int = DEFAULT_REF2A_TICKS,
    start_tick: Optional[int] = None,
) -> Tuple[List[Any], Optional[Dict[str, int]]]:
    """Append a tagged native ``kind='audio'`` scene-root reference block to minimax_refs.

    Returns ``(conditioning_out, info_dict)``; on skip/incompatibility returns
    ``(conditioning, None)`` without mutating the caller's list or dicts.
    """
    if not conditioning or has_external_audio_reference(conditioning):
        return conditioning, None

    a = _extract_audio_tensor(root_audio)
    if a is None or a.ndim != 4 or int(a.shape[0]) != 1 or int(a.shape[1]) != 32:
        return conditioning, None
    if not bool(torch.isfinite(a).all()):
        return conditioning, None

    if start_tick is None:
        win_info = select_root_audio_window(a, target_ticks=int(ref_ticks))
        if win_info is None:
            return conditioning, None
        s0, count = win_info
    else:
        s0 = int(start_tick)
        count = int(ref_ticks)
        if s0 < 0 or count < MIN_REF2A_TICKS or s0 + count > int(a.shape[-1]):
            return conditioning, None

    za = a[..., s0 : s0 + count].detach().float().cpu().contiguous().clone()
    if not bool(torch.isfinite(za).all()):
        return conditioning, None

    # Strictly omit "latent" key so MiniMaxH3._cond_latents never appends None to cond_video_latents.
    ref_block = {
        "kind": "audio",
        "ref_audio_t": int(za.shape[-1]),
        "audio_latent": za,
        ROOT_REF2A_TAG: True,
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
            if not (isinstance(rb, dict) and rb.get(ROOT_REF2A_TAG))
        ]
        prior_refs.append(dict(ref_block))
        updated["minimax_refs"] = prior_refs
        out.append([embedding, updated])

    info = {"start_tick": s0, "end_tick": s0 + count, "ref_ticks": count}
    return out, info
