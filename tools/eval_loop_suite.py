"""Empirical benchmark & objective scorecard harness for MiniMax H3 seamless loops.

Evaluates closed-loop decoded video/audio on:
  - med_step: median interior frame-to-frame L1 RGB diff (excluding seam +/- 12f)
  - wrap_diff / wrap_ratio: mean(|F[0] - F[-1]|) and ratio to med_step (target <= 1.15)
  - wrap_accel: trajectory kink |(F[0]-F[-1]) - 0.5*((F[-1]-F[-2])+(F[1]-F[0]))| / med_step (target <= 0.35)
  - hold_ratio / is_hold: flags frozen/duplicate frame stutter (wrap_ratio < 0.60)
  - tail_snap_ratio: max(diff[T-14:T-1]) / med_step (detects last-second morph/snap)
  - entry_ratio / entry_accel: same metrics at the left join frame (if provided)
  - luma_jump / chroma_jump: global luma & max-channel mean RGB step across wrap (target < 0.006)
  - audio_click / audio_rms_jump_db / audio_mid_dip_db: waveform discontinuity & crossfade dip
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = PLUGIN_ROOT.parents[1]
BINS_DIR = COMFY_ROOT / "output" / "minimax_h3_bins"
COMFY_OUTPUT = COMFY_ROOT / "output"
DEFAULT_PORT = 8188

if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))


def _api(path: str, data: Optional[Dict[str, Any]] = None, port: int = DEFAULT_PORT, timeout: int = 120) -> Any:
    url = f"http://127.0.0.1:{port}/{path.lstrip('/')}"
    body = None if data is None else json.dumps(data).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, body, headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:4000]
        raise RuntimeError(f"ComfyUI HTTP {exc.code} on {path}: {err_body}") from exc


def server_has_input(node_name: str, input_name: str, port: int = DEFAULT_PORT) -> bool:
    info = _api(f"object_info/{node_name}", port=port, timeout=10)
    node_info = info.get(node_name, {}).get("input", {})
    return input_name in (node_info.get("required") or {}) or input_name in (node_info.get("optional") or {})


def wait_prompt(prompt_id: str, port: int = DEFAULT_PORT, poll_s: float = 2.0, timeout_s: float = 900.0) -> Dict[str, Any]:
    t0 = time.time()
    while True:
        hist = _api(f"history/{prompt_id}", port=port, timeout=30)
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") != "success":
                msgs = []
                for kind, msg in status.get("messages", []):
                    if kind == "execution_error":
                        msgs.append(f"node={msg.get('node_id')} {msg.get('exception_message')}\n{str(msg.get('traceback', ''))[-1200:]}")
                raise RuntimeError(f"Prompt {prompt_id} failed:\n" + "\n".join(msgs))
            entry["_elapsed_s"] = round(time.time() - t0, 2)
            return entry
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"Prompt {prompt_id} timed out after {timeout_s}s")
        time.sleep(poll_s)


def load_video_rgb_float(mp4_path: Path, max_dim: int = 0) -> torch.Tensor:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Failed to open video: {mp4_path}")
    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_dim > 0 and max(frame.shape[0], frame.shape[1]) > max_dim:
            sc = max_dim / float(max(frame.shape[0], frame.shape[1]))
            frame = cv2.resize(
                frame,
                (max(16, int(round(frame.shape[1] * sc))), max(16, int(round(frame.shape[0] * sc)))),
                interpolation=cv2.INTER_AREA,
            )
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {mp4_path}")
    arr = np.stack(frames, axis=0)
    return torch.from_numpy(arr).to(torch.float32).div_(255.0)


def measure_video_mp4_streaming(
    mp4_path: Path,
    audio: Optional[torch.Tensor] = None,
    sample_rate: int = 32000,
    entry_frame: Optional[int] = None,
    strip_out: Optional[Path] = None,
    strip_title: str = "",
    apply_repair_fn: Optional[Any] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], bool]:
    """Low-RAM streaming evaluator for long high-res videos (<200 MB RAM)."""
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Failed to open video: {mp4_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    keep_win = 16
    head_frames: List[np.ndarray] = []
    tail_buf: List[np.ndarray] = []
    entry_frames: Dict[int, np.ndarray] = {}
    diffs: List[float] = []
    prev_f: Optional[np.ndarray] = None
    idx = 0
    ef = int(entry_frame) if entry_frame is not None else -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if prev_f is not None:
            diffs.append(float(cv2.absdiff(rgb, prev_f).mean()) / 255.0)
        prev_f = rgb
        if idx < keep_win:
            head_frames.append(rgb)
        if ef >= 0 and ef - 8 <= idx <= ef + 8:
            entry_frames[idx] = rgb
        tail_buf.append(rgb)
        if len(tail_buf) > keep_win:
            tail_buf.pop(0)
        idx += 1
    cap.release()
    n = idx
    if n < 8:
        raise RuntimeError(f"Too few frames ({n}) in {mp4_path}")

    def _to_f(u8: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(u8).to(torch.float32).div_(255.0)

    def _score_from_ends(
        head_u8: List[np.ndarray],
        tail_u8: List[np.ndarray],
        d_list: List[float],
        e_map: Dict[int, np.ndarray],
    ) -> Dict[str, Any]:
        dt = torch.tensor(d_list, dtype=torch.float32)
        interior = dt[12:-12] if n > 30 else (dt[4:-4] if n > 16 else dt)
        med_step = float(interior.median().item())
        denom = max(med_step, 1e-6)
        f0, f1 = _to_f(head_u8[0]), _to_f(head_u8[1])
        fm1, fm2 = _to_f(tail_u8[-1]), _to_f(tail_u8[-2])
        wrap_delta = f0 - fm1
        wrap_diff = float(wrap_delta.abs().mean().item())
        wrap_ratio = wrap_diff / denom
        pred_delta = 0.5 * ((fm1 - fm2) + (f1 - f0))
        wrap_accel = float((wrap_delta - pred_delta).abs().mean().item()) / denom
        tail_win = dt[max(0, len(dt) - 13):]
        tail_snap_ratio = float(tail_win.max().item()) / denom if tail_win.numel() > 0 else 0.0
        head_win = dt[:min(12, len(dt))]
        head_snap_ratio = float(head_win.max().item()) / denom if head_win.numel() > 0 else 0.0
        m0, m1 = f0.mean(dim=(0, 1)), fm1.mean(dim=(0, 1))
        luma_jump = float(abs(m0.mean().item() - m1.mean().item()))
        chroma_jump = float((m0 - m1).abs().max().item())
        out: Dict[str, Any] = {
            "frames": n,
            "resolution": [w, h],
            "med_step": round(med_step, 5),
            "wrap_diff": round(wrap_diff, 5),
            "wrap_ratio": round(wrap_ratio, 3),
            "wrap_accel": round(wrap_accel, 3),
            "is_hold": bool(wrap_ratio < 0.60),
            "tail_snap_ratio": round(tail_snap_ratio, 3),
            "head_snap_ratio": round(head_snap_ratio, 3),
            "luma_jump": round(luma_jump, 5),
            "chroma_jump": round(chroma_jump, 5),
            "tail6_ratios": [round(float(x.item()) / denom, 2) for x in dt[max(0, len(dt) - 6):]],
            "head6_ratios": [round(float(x.item()) / denom, 2) for x in dt[:min(6, len(dt))]],
        }
        if ef >= 2 and all(k in e_map for k in (ef - 2, ef - 1, ef, ef + 1)):
            em2, em1, e0, e1 = _to_f(e_map[ef - 2]), _to_f(e_map[ef - 1]), _to_f(e_map[ef]), _to_f(e_map[ef + 1])
            ed = e0 - em1
            ediff = float(ed.abs().mean().item())
            epred = 0.5 * ((em1 - em2) + (e1 - e0))
            out["entry_frame"] = ef
            out["entry_diff"] = round(ediff, 5)
            out["entry_ratio"] = round(ediff / denom, 3)
            out["entry_accel"] = round(float((ed - epred).abs().mean().item()) / denom, 3)
            out["entry_luma_jump"] = round(float(abs(e0.mean().item() - em1.mean().item())), 5)
        if audio is not None and audio.numel() > 0:
            wf = audio.detach().float().cpu()
            if wf.ndim == 2:
                wf = wf.unsqueeze(0)
            s_len = int(wf.shape[-1])
            win = max(16, int(round(0.020 * sample_rate)))
            if s_len >= win * 6:
                click = float((wf[..., 0] - wf[..., -1]).abs().mean().item())
                rms_h = float(wf[..., :win].pow(2).mean().sqrt().item())
                rms_t = float(wf[..., -win:].pow(2).mean().sqrt().item())
                rms_jmp = 20.0 * math.log10(max(rms_h, 1e-6) / max(rms_t, 1e-6))
                half_dip = max(8, int(round(0.010 * sample_rate)))
                ring = max(half_dip * 2, int(round(0.100 * sample_rate)))
                rms_s = float(torch.cat([wf[..., -half_dip:], wf[..., :half_dip]], dim=-1).pow(2).mean().sqrt().item())
                rms_r = float(torch.cat([wf[..., -ring:-half_dip], wf[..., half_dip:ring]], dim=-1).pow(2).mean().sqrt().item())
                out["audio_samples"] = s_len
                out["audio_click"] = round(click, 5)
                out["audio_rms_jump_db"] = round(abs(rms_jmp), 2)
                out["audio_mid_dip_db"] = round(20.0 * math.log10(max(rms_s, 1e-6) / max(rms_r, 1e-6)), 2)
        return out

    def _save_ends_strip(head_u8: List[np.ndarray], tail_u8: List[np.ndarray], e_map: Dict[int, np.ndarray], path: Path, title_s: str) -> None:
        if ef >= 6 and all(k in e_map for k in range(ef - 6, ef + 6)):
            mini_list = [_to_f(x) for x in head_u8[:6]] + [_to_f(e_map[k]) for k in range(ef - 6, ef + 6)] + [_to_f(x) for x in tail_u8[-6:]]
            mini = torch.stack(mini_list, dim=0)
            save_seam_strip(mini, path, title_s, entry_frame=12)
        else:
            mini = torch.stack([_to_f(x) for x in head_u8[:6]] + [_to_f(x) for x in tail_u8[-6:]], dim=0)
            save_seam_strip(mini, path, title_s)

    m_raw = _score_from_ends(head_frames, tail_buf, diffs, entry_frames)
    if strip_out is not None:
        _save_ends_strip(
            head_frames,
            tail_buf,
            entry_frames,
            strip_out,
            f"{strip_title} | wrap={m_raw['wrap_ratio']}x accel={m_raw['wrap_accel']} snap={m_raw['tail_snap_ratio']}x luma={m_raw['luma_jump']} entry={m_raw.get('entry_ratio')}x",
        )

    m_rep = None
    rep_ok = False
    if apply_repair_fn is not None:
        proxy = torch.stack([_to_f(x) for x in head_frames] + [_to_f(x) for x in tail_buf], dim=0)
        rep_ok = bool(apply_repair_fn(proxy))
        new_head = [(proxy[i].clamp(0, 1).numpy() * 255.0).round().astype(np.uint8) for i in range(len(head_frames))]
        new_tail = [(proxy[len(head_frames) + i].clamp(0, 1).numpy() * 255.0).round().astype(np.uint8) for i in range(len(tail_buf))]
        new_diffs = list(diffs)
        for i in range(len(new_head) - 1):
            new_diffs[i] = float(cv2.absdiff(new_head[i + 1], new_head[i]).mean()) / 255.0
        for i in range(len(new_tail) - 1):
            new_diffs[len(new_diffs) - (len(new_tail) - 1) + i] = float(cv2.absdiff(new_tail[i + 1], new_tail[i]).mean()) / 255.0
        m_rep = _score_from_ends(new_head, new_tail, new_diffs, entry_frames)
    return m_raw, m_rep, rep_ok


def load_audio_ffmpeg(media_path: Path, sample_rate: int = 32000) -> Optional[Tuple[torch.Tensor, int]]:
    import subprocess
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg = "ffmpeg"
    cmd = [
        ffmpeg, "-v", "error", "-i", str(media_path),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sample_rate), "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return None
    arr = np.frombuffer(res.stdout, dtype=np.float32).copy()
    if arr.size < 4:
        return None
    arr = arr.reshape(-1, 2).T[None]  # [1, 2, S]
    return torch.from_numpy(arr), sample_rate


def measure_loop_metrics(
    images: torch.Tensor,
    audio: Optional[torch.Tensor] = None,
    sample_rate: int = 32000,
    entry_frame: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute objective loop seam metrics on float [T, H, W, 3] video in [0, 1]."""
    imgs = images[..., :3].detach().float().cpu()
    n = int(imgs.shape[0])
    if n < 8:
        raise ValueError(f"Need at least 8 frames, got {n}")

    diffs = (imgs[1:] - imgs[:-1]).abs().mean(dim=(1, 2, 3))  # [T-1]
    if n > 30:
        interior = diffs[12:-12]
    elif n > 16:
        interior = diffs[4:-4]
    else:
        interior = diffs
    med_step = float(interior.median().item())
    denom = max(med_step, 1e-6)

    wrap_delta = imgs[0] - imgs[-1]
    wrap_diff = float(wrap_delta.abs().mean().item())
    wrap_ratio = wrap_diff / denom

    pred_delta = 0.5 * ((imgs[-1] - imgs[-2]) + (imgs[1] - imgs[0]))
    wrap_accel = float((wrap_delta - pred_delta).abs().mean().item()) / denom

    # Tail snap: peak frame-to-frame jump in final 14 frames before wrap (excluding F[-1]->F[0])
    t_lo = max(0, n - 14)
    tail_window = diffs[t_lo:n - 1]
    tail_snap_ratio = float(tail_window.max().item()) / denom if tail_window.numel() > 0 else 0.0
    tail_snap_frame = int(t_lo + int(tail_window.argmax().item())) if tail_window.numel() > 0 else -1

    # Head snap: peak jump in first 12 frames after wrap
    head_window = diffs[:min(12, n - 1)]
    head_snap_ratio = float(head_window.max().item()) / denom if head_window.numel() > 0 else 0.0

    # Global luma & max-channel color step
    m0 = imgs[0].mean(dim=(0, 1))
    m1 = imgs[-1].mean(dim=(0, 1))
    luma_jump = float(abs(m0.mean().item() - m1.mean().item()))
    chroma_jump = float((m0 - m1).abs().max().item())

    metrics: Dict[str, Any] = {
        "frames": n,
        "resolution": [int(imgs.shape[2]), int(imgs.shape[1])],
        "med_step": round(med_step, 5),
        "wrap_diff": round(wrap_diff, 5),
        "wrap_ratio": round(wrap_ratio, 3),
        "wrap_accel": round(wrap_accel, 3),
        "is_hold": bool(wrap_ratio < 0.60),
        "tail_snap_ratio": round(tail_snap_ratio, 3),
        "tail_snap_frame": tail_snap_frame,
        "head_snap_ratio": round(head_snap_ratio, 3),
        "luma_jump": round(luma_jump, 5),
        "chroma_jump": round(chroma_jump, 5),
        "tail6_ratios": [round(float(x.item()) / denom, 2) for x in diffs[max(0, n - 7):n - 1]],
        "head6_ratios": [round(float(x.item()) / denom, 2) for x in diffs[:min(6, n - 1)]],
    }

    if entry_frame is not None and 2 <= int(entry_frame) <= n - 3:
        ef = int(entry_frame)
        ed = imgs[ef] - imgs[ef - 1]
        ediff = float(ed.abs().mean().item())
        epred = 0.5 * ((imgs[ef - 1] - imgs[ef - 2]) + (imgs[ef + 1] - imgs[ef]))
        eaccel = float((ed - epred).abs().mean().item()) / denom
        eluma = float(abs(imgs[ef].mean().item() - imgs[ef - 1].mean().item()))
        metrics["entry_frame"] = ef
        metrics["entry_diff"] = round(ediff, 5)
        metrics["entry_ratio"] = round(ediff / denom, 3)
        metrics["entry_accel"] = round(eaccel, 3)
        metrics["entry_luma_jump"] = round(eluma, 5)

    if audio is not None and audio.numel() > 0:
        wf = audio.detach().float().cpu()
        if wf.ndim == 2:
            wf = wf.unsqueeze(0)
        s_len = int(wf.shape[-1])
        win = max(16, int(round(0.020 * sample_rate)))  # 20 ms
        if s_len >= win * 6:
            click = float((wf[..., 0] - wf[..., -1]).abs().mean().item())
            rms_head = float(wf[..., :win].pow(2).mean().sqrt().item())
            rms_tail = float(wf[..., -win:].pow(2).mean().sqrt().item())
            rms_jump_db = 20.0 * math.log10(max(rms_head, 1e-6) / max(rms_tail, 1e-6))
            # Compare boundary 10ms energy vs surrounding 100ms interior energy (detects -3 dB dip)
            half_dip = max(8, int(round(0.010 * sample_rate)))
            ring = max(half_dip * 2, int(round(0.100 * sample_rate)))
            seam_slice = torch.cat([wf[..., -half_dip:], wf[..., :half_dip]], dim=-1)
            ref_slice = torch.cat([wf[..., -ring:-half_dip], wf[..., half_dip:ring]], dim=-1)
            rms_seam = float(seam_slice.pow(2).mean().sqrt().item())
            rms_ref = float(ref_slice.pow(2).mean().sqrt().item())
            mid_dip_db = 20.0 * math.log10(max(rms_seam, 1e-6) / max(rms_ref, 1e-6))
            metrics["audio_samples"] = s_len
            metrics["audio_click"] = round(click, 5)
            metrics["audio_rms_jump_db"] = round(abs(rms_jump_db), 2)
            metrics["audio_mid_dip_db"] = round(mid_dip_db, 2)
    return metrics


def save_seam_strip(images: torch.Tensor, out_path: Path, title: str = "", entry_frame: Optional[int] = None) -> Path:
    """Save diagnostic strip PNG: F[-6]..F[-1] | F[0]..F[5] + 5x amplified |F[0]-F[-1]| heatmap."""
    imgs = images[..., :3].detach().float().clamp(0, 1).cpu().numpy()
    n, h, w, _ = imgs.shape
    scale = min(1.0, 260.0 / float(max(h, 1)))
    tw, th = max(64, int(round(w * scale))), max(64, int(round(h * scale)))

    def _tile(arr: np.ndarray, label: str, border_bgr=(70, 70, 70)) -> np.ndarray:
        bgr = cv2.cvtColor((arr * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        bgr = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(bgr, (0, 0), (tw - 1, th - 1), border_bgr, 2)
        cv2.putText(bgr, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(bgr, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        return bgr

    wrap_tiles = []
    for k in range(6, 0, -1):
        idx = (n - k) % n
        bcol = (0, 140, 255) if k == 1 else (70, 70, 70)
        wrap_tiles.append(_tile(imgs[idx], f"F-{k}", bcol))
    for k in range(6):
        idx = k % n
        bcol = (0, 255, 120) if k == 0 else (70, 70, 70)
        wrap_tiles.append(_tile(imgs[idx], f"F+{k}", bcol))
    diff_amp = np.clip(np.abs(imgs[0] - imgs[-1]).mean(axis=-1) * 5.0, 0.0, 1.0)
    heat = cv2.applyColorMap((diff_amp * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat = cv2.resize(heat, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.putText(heat, "5x|F0-F-1|", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    wrap_tiles.append(heat)
    row_wrap = np.concatenate(wrap_tiles, axis=1)

    rows = [row_wrap]
    if entry_frame is not None and 6 <= int(entry_frame) <= n - 6:
        ef = int(entry_frame)
        etiles = []
        for k in range(6, 0, -1):
            etiles.append(_tile(imgs[ef - k], f"E-{k}", (0, 140, 255) if k == 1 else (70, 70, 70)))
        for k in range(6):
            etiles.append(_tile(imgs[ef + k], f"E+{k}", (0, 255, 120) if k == 0 else (70, 70, 70)))
        ediff = np.clip(np.abs(imgs[ef] - imgs[ef - 1]).mean(axis=-1) * 5.0, 0.0, 1.0)
        eheat = cv2.applyColorMap((ediff * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
        eheat = cv2.resize(eheat, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(eheat, "5x|E0-E-1|", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        etiles.append(eheat)
        rows.append(np.concatenate(etiles, axis=1))

    canvas = np.concatenate(rows, axis=0)
    if title:
        bar = np.zeros((34, canvas.shape[1], 3), dtype=np.uint8)
        cv2.putText(bar, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 1, cv2.LINE_AA)
        canvas = np.concatenate([bar, canvas], axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def find_video_output(hist_entry: Dict[str, Any], node_id: str) -> Path:
    outs = hist_entry.get("outputs", {}).get(node_id, {})
    for key in ("gifs", "videos", "images"):
        for item in outs.get(key, []):
            fn = item.get("filename", "")
            if fn.endswith(".mp4"):
                sub = item.get("subfolder", "")
                p = COMFY_OUTPUT / sub / fn if sub else COMFY_OUTPUT / fn
                if p.exists():
                    return p
    raise RuntimeError(f"Could not find mp4 output from node {node_id}: {outs}")


def export_lineage_via_comfy(
    project: str,
    start_id: str,
    end_id: str,
    filename_prefix: str,
    use_context_halo: bool = True,
    repair_loop_seam: bool = False,
    port: int = DEFAULT_PORT,
) -> Tuple[Path, str]:
    lineage = json.dumps({"project": project, "start_clip_id": start_id, "end_clip_id": end_id}, ensure_ascii=False)
    dec_inputs: Dict[str, Any] = {
        "video_vae": ["7", 0],
        "audio_vae": ["8", 0],
        "lineage": lineage,
        "use_context_halo": bool(use_context_halo),
    }
    if server_has_input("MiniMaxClipBinLineageDecode", "repair_loop_seam", port=port):
        dec_inputs["repair_loop_seam"] = bool(repair_loop_seam)
    elif repair_loop_seam:
        raise RuntimeError("Live ComfyUI server does not have repair_loop_seam loaded yet.")
    graph = {
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "10": {"class_type": "MiniMaxClipBinLineageDecode", "inputs": dec_inputs},
        "11": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "frame_rate": 24.0,
                "loop_count": 0,
                "filename_prefix": filename_prefix,
                "format": "video/h264-mp4",
                "pix_fmt": "yuv420p",
                "crf": 12,
                "save_metadata": False,
                "trim_to_audio": False,
                "pingpong": False,
                "save_output": True,
                "images": ["10", 0],
                "audio": ["10", 1],
            },
        },
    }
    pid = _api("prompt", {"prompt": graph}, port=port)["prompt_id"]
    entry = wait_prompt(pid, port=port)
    mp4 = find_video_output(entry, "11")
    return mp4, f"{entry.get('_elapsed_s')}s"


def get_lineage_chain(project: str, start_id: str, end_id: str) -> List[Dict[str, Any]]:
    idx = json.loads((BINS_DIR / project / ".bin_index.json").read_text(encoding="utf-8"))
    by_id = {c["clip_id"]: c for c in idx["clips"]}
    chain: List[Dict[str, Any]] = []
    cur = end_id
    seen = set()
    while cur and cur in by_id and cur not in seen:
        seen.add(cur)
        c = by_id[cur]
        chain.append(c)
        if cur == start_id:
            break
        cur = c.get("parent_clip_id")
    chain.reverse()
    return chain


def clone_lineage_project(
    src_proj: str,
    dst_proj: str,
    start_id: str,
    end_id: str,
    overwrite: bool = False,
    half_res: bool = False,
) -> List[str]:
    dst_dir = BINS_DIR / dst_proj
    if dst_dir.exists():
        if overwrite:
            shutil.rmtree(dst_dir)
        else:
            idx = json.loads((dst_dir / ".bin_index.json").read_text(encoding="utf-8"))
            return [c["clip_id"] for c in idx.get("clips", [])]
    dst_dir.mkdir(parents=True, exist_ok=True)
    chain = get_lineage_chain(src_proj, start_id, end_id)
    if not chain or chain[0]["clip_id"] != start_id:
        raise RuntimeError(f"Lineage {start_id} -> {end_id} not found in {src_proj}")
    cloned_clips = []
    for i, c in enumerate(chain):
        cid = c["clip_id"]
        src_c = BINS_DIR / src_proj / cid
        dst_c = dst_dir / cid
        dst_c.mkdir(parents=True, exist_ok=True)
        for fn in ("latent.safetensors", "pass2_latent.safetensors", "first_frame.png", "tail_frame.png", "preview.png"):
            sp = src_c / fn
            if sp.exists():
                shutil.copyfile(sp, dst_c / fn)
        c_copy = dict(c, project_name=dst_proj)
        if half_res and (dst_c / "latent.safetensors").exists():
            from safetensors.torch import load_file, save_file
            from pipeline.two_pass import resize_video_latent
            st = load_file(str(dst_c / "latent.safetensors"))
            v = st["video"]
            nh = max(16, (int(v.shape[3]) // 2) // 2 * 2)
            nw = max(16, (int(v.shape[4]) // 2) // 2 * 2)
            st["video"] = resize_video_latent(v.float(), nh, nw).to(dtype=v.dtype).contiguous()
            save_file(st, str(dst_c / "latent.safetensors"))
            c_copy["video_shape"] = [int(x) for x in st["video"].shape]
            c_copy["resolution"] = [nw * 16, nh * 16]
        if i == 0:
            c_copy["parent_clip_id"] = None
            c_copy["link_type"] = "continue"
            c_copy["minimax_prefix_frames"] = 0
        (dst_c / "meta.json").write_text(json.dumps(c_copy, ensure_ascii=False, indent=2), encoding="utf-8")
        cloned_clips.append(c_copy)
    index_data = {
        "project_name": dst_proj,
        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_clips": len(cloned_clips),
        "clips": cloned_clips,
    }
    (dst_dir / ".bin_index.json").write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return [c["clip_id"] for c in cloned_clips]


def compute_entry_frame(project: str, start_id: str, end_id: str) -> int:
    chain = get_lineage_chain(project, start_id, end_id)
    if len(chain) < 2:
        return 0
    total = 0
    for c in chain[:-1]:
        total += int(c.get("frames") or 0)
    # Subtract the overlapping prefix of the last clip (since parent's tail == last's prefix)
    return max(0, total)


def build_loop_gen_graph(
    project: str,
    left_id: str,
    rejoin_id: str,
    prompt_text: str,
    width: int,
    height: int,
    length: int = 124,
    seed: int = 424242,
    continuation_frames: str = "22",
    unet_name: str = "minimax_h3_ref2va_int8_convrot.safetensors",
    lora_name: Optional[str] = "dmad_minimax_h3_4step_full_critic_comfyui.safetensors",
    lora_strength: float = 0.8,
    steps: int = 6,
    scheduler: str = "simple",
    ref_image: Optional[str] = None,
    cache_cfg_overrides: Optional[Dict[str, Any]] = None,
    filename_prefix: str = "loop_bench/gen",
    port: int = DEFAULT_PORT,
    use_fl2va: bool = False,
) -> Dict[str, Any]:
    bridge_sel = json.dumps({"mode": "tail_connect", "project": project, "left_clip_id": left_id, "rejoin_clip_id": rejoin_id}, ensure_ascii=False)
    cache_inputs: Dict[str, Any] = {
        "cache_mode": "Native Masked AV (Recommended)",
        "continuation_frames": str(continuation_frames),
        "audio_tail_carryover": "Match Video Handover",
        "audio_feather_ticks": 0,
        "video_context_denoise": 0.0,
        "audio_continuation_mode": "Auto (Recommended)",
        "anchor_sink_mode": "Off (Default)",
        "tail_noise_aug": 0.0,
        "spectral_clamp_strength": 0.0,
        "dit_feature_guard": 0.55,
        "ref_lighting_balance": 1.6,
        "mask_crop": "Auto",
        "mask_margin": 1.5,
        "mask_expand": 10,
        "mask_temporal_expand": 4,
        "mask_feather": 8,
        "mask_invert": False,
    }
    if cache_cfg_overrides:
        cache_inputs.update(cache_cfg_overrides)

    graph: Dict[str, Any] = {
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "9": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_bf16.safetensors", "type": "minimax", "device": "default"}},
        "64": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
    }
    model_ref = ["64", 0]
    if lora_name:
        graph["255"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": lora_name, "strength_model": float(lora_strength)},
        }
        model_ref = ["255", 0]
    graph["396"] = {
        "class_type": "MiniMaxH3SigmaShift",
        "inputs": {"model": model_ref, "shift_video": 12.0, "shift_audio": 3.0},
    }
    model_ref = ["396", 0]

    if use_fl2va:
        graph["99"] = {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["9", 0],
                "vae": ["7", 0],
                "prompt": prompt_text,
                "width": int(width),
                "height": int(height),
                "length": int(length),
            },
        }
    else:
        cond_inputs: Dict[str, Any] = {
            "clip": ["9", 0],
            "vae": ["7", 0],
            "audio_vae": ["8", 0],
            "prompt": prompt_text,
            "width": int(width),
            "height": int(height),
            "length": int(length),
            "ref_image_size": "match",
        }
        if ref_image:
            graph["397"] = {"class_type": "LoadImage", "inputs": {"image": ref_image}}
            cond_inputs["ref_images.ref_image_0"] = ["397", 0]
        graph["99"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": cond_inputs}

    # For fl2va we still need an AV latent with audio stream for tail_connect bridge
    if use_fl2va:
        graph["98"] = {
            "class_type": "EmptyMiniMaxH3LatentAV",
            "inputs": {"width": int(width), "height": int(height), "length": int(length)},
        }
        target_latent_ref = ["98", 0]
    else:
        target_latent_ref = ["99", 1]

    graph["366"] = {"class_type": "MiniMaxPrefixCacheConfig", "inputs": cache_inputs}
    graph["368"] = {
        "class_type": "MiniMaxClipBinTreePicker",
        "inputs": {
            "project_name": project,
            "mode": "Auto (首段全新 / 后续自动接力)",
            "filter_rating": "All (1-5 ⭐)",
            "clip_selection": left_id,
            "custom_clip_path": "",
            "export_start_clip_id": "",
            "branch_cut_frames": 0,
            "scene_cut_after_id": "",
            "view_mode": "Tree (关系树)",
            "export_replacement": "",
            "bridge_selection": bridge_sel,
            "mask_locks": "",
            "sampling_stage": "pass1_only",
            "video_vae": ["7", 0],
            "audio_vae": ["8", 0],
        },
    }
    graph["367"] = {
        "class_type": "MiniMaxPrefixCacheApplier",
        "inputs": {
            "model": model_ref,
            "conditioning": ["99", 0],
            "cache_config": ["366", 0],
            "context_latent": ["368", 0],
            "target_latent": target_latent_ref,
        },
    }
    graph["55"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    graph["75"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    graph["77"] = {"class_type": "BasicGuider", "inputs": {"model": ["367", 0], "conditioning": ["367", 1]}}
    graph["103"] = {"class_type": "BasicScheduler", "inputs": {"model": ["367", 0], "scheduler": scheduler, "steps": int(steps), "denoise": 1.0}}
    graph["79"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["55", 0],
            "guider": ["77", 0],
            "sampler": ["75", 0],
            "sigmas": ["103", 0],
            "latent_image": ["367", 3],
        },
    }
    graph["379"] = {
        "class_type": "MiniMaxContextAVVAEDecode",
        "inputs": {"video_vae": ["7", 0], "curr_latent": ["79", 0], "audio_vae": ["8", 0], "clip_context": ["368", 6]},
    }
    graph["105"] = {
        "class_type": "VHS_VideoCombine",
        "inputs": {
            "frame_rate": 24.0,
            "loop_count": 0,
            "filename_prefix": filename_prefix,
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 12,
            "save_metadata": False,
            "trim_to_audio": False,
            "pingpong": False,
            "save_output": True,
            "images": ["379", 0],
            "audio": ["379", 1],
        },
    }
    graph["376"] = {
        "class_type": "PrefixStreamClipBinSaver",
        "inputs": {
            "project_name": project,
            "latent": ["79", 0],
            "clip_context": ["368", 6],
            "images": ["379", 0],
            "video_file_name": ["105", 0],
            "prompt": prompt_text,
        },
    }
    return graph


def _repair_fn_current(imgs: torch.Tensor) -> bool:
    from pipeline.loop_seam import repair_loop_video
    return repair_loop_video(imgs)


def run_baseline_exports(out_dir: Path, port: int = DEFAULT_PORT) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        ("bz_v2_shot17_24", "壁纸_v2", "clip_20261221_225352_721372_Shot17", "clip_20261222_230026_320155_Shot24"),
        ("xx_shot82_83", "萧潇", "clip_20261227_181107_343839_Shot82", "clip_20261227_181824_031901_Shot83"),
    ]
    results: Dict[str, Any] = {}
    has_repair = server_has_input("MiniMaxClipBinLineageDecode", "repair_loop_seam", port=port)
    for tag, proj, sid, eid in cases:
        print(f"=== Exporting baseline {tag} ({proj}: {sid[-6:]} -> {eid[-6:]}) ===", flush=True)
        entry_f = compute_entry_frame(proj, sid, eid)

        # Reuse already-decoded nohalo mp4 if present, else export via ComfyUI
        cached_noh = COMFY_OUTPUT / "loop_bench" / f"{tag}_nohalo_00001-audio.mp4"
        if cached_noh.exists():
            mp4_noh, dt_noh = cached_noh, "cached"
        else:
            mp4_noh, dt_noh = export_lineage_via_comfy(proj, sid, eid, f"loop_bench/{tag}_nohalo", use_context_halo=False, port=port)
        aud_noh_t = load_audio_ffmpeg(mp4_noh)
        m_noh, _, _ = measure_video_mp4_streaming(mp4_noh, aud_noh_t[0] if aud_noh_t else None, entry_frame=entry_f)

        # 2. Closed-loop Halo export (repair=False)
        mp4_h, dt_h = export_lineage_via_comfy(proj, sid, eid, f"loop_bench/{tag}_halo", use_context_halo=True, port=port)
        aud_h_t = load_audio_ffmpeg(mp4_h)
        m_h, m_r_local, rep_local_ok = measure_video_mp4_streaming(
            mp4_h,
            aud_h_t[0] if aud_h_t else None,
            entry_frame=entry_f,
            strip_out=out_dir / f"{tag}_halo_raw.png",
            strip_title=f"{tag} halo raw",
            apply_repair_fn=None if has_repair else _repair_fn_current,
        )

        # 3. Repair comparison (via ComfyUI if loaded, else local Python on halo frames)
        if has_repair:
            mp4_r, _ = export_lineage_via_comfy(proj, sid, eid, f"loop_bench/{tag}_halo_rep", use_context_halo=True, repair_loop_seam=True, port=port)
            aud_r_t = load_audio_ffmpeg(mp4_r)
            m_r, _, _ = measure_video_mp4_streaming(
                mp4_r,
                aud_r_t[0] if aud_r_t else None,
                entry_frame=entry_f,
                strip_out=out_dir / f"{tag}_halo_rep.png",
                strip_title=f"{tag} halo rep",
            )
            rep_ok = True
        else:
            m_r = m_r_local or m_h
            rep_ok = rep_local_ok

        results[tag] = {
            "project": proj,
            "start_id": sid,
            "end_id": eid,
            "entry_frame": entry_f,
            "nohalo_mp4": str(mp4_noh),
            "halo_mp4": str(mp4_h),
            "nohalo": m_noh,
            "halo_raw": m_h,
            "halo_repaired_video": m_r,
            "repair_triggered": bool(rep_ok),
            "decode_times": {"nohalo": dt_noh, "halo": dt_h},
        }
        print(f"  nohalo: wrap={m_noh['wrap_ratio']}x accel={m_noh['wrap_accel']} snap={m_noh['tail_snap_ratio']}x luma={m_noh['luma_jump']} chroma={m_noh['chroma_jump']} ({dt_noh})", flush=True)
        print(f"  halo  : wrap={m_h['wrap_ratio']}x accel={m_h['wrap_accel']} snap={m_h['tail_snap_ratio']}x luma={m_h['luma_jump']} chroma={m_h['chroma_jump']} entry={m_h.get('entry_ratio')}x aud_dip={m_h.get('audio_mid_dip_db')}dB ({dt_h})", flush=True)
        print(f"  rep({rep_ok}): wrap={m_r['wrap_ratio']}x accel={m_r['wrap_accel']} snap={m_r['tail_snap_ratio']}x luma={m_r['luma_jump']} chroma={m_r['chroma_jump']}", flush=True)

    report_path = out_dir / "baseline_report.json"
    report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved baseline report -> {report_path}", flush=True)
    return results


def run_single_exp(
    tag: str,
    src_proj: str,
    start_id: str,
    left_id: str,
    prompt_source_id: str,
    out_dir: Path,
    *,
    seed: int = 424242,
    length: int = 124,
    continuation_frames: str = "22",
    unet_name: str = "minimax_h3_ref2va_int8_convrot.safetensors",
    lora_name: Optional[str] = "dmad_minimax_h3_4step_full_critic_comfyui.safetensors",
    lora_strength: float = 0.8,
    steps: int = 6,
    scheduler: str = "simple",
    use_fl2va: bool = False,
    cache_cfg_overrides: Optional[Dict[str, Any]] = None,
    port: int = DEFAULT_PORT,
    overwrite_clone: bool = True,
    ref_image: Optional[str] = None,
    half_res: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_proj = f"LoopBench_{tag}"
    clone_lineage_project(src_proj, exp_proj, start_id, left_id, overwrite=overwrite_clone, half_res=half_res)
    src_meta = json.loads((BINS_DIR / src_proj / prompt_source_id / "meta.json").read_text(encoding="utf-8"))
    left_meta = json.loads((BINS_DIR / exp_proj / left_id / "meta.json").read_text(encoding="utf-8"))
    prompt_text = src_meta.get("prompt") or ""
    v_shape = left_meta.get("video_shape")
    if isinstance(v_shape, list) and len(v_shape) == 5:
        w, h = int(v_shape[4]) * 16, int(v_shape[3]) * 16
    else:
        w, h = left_meta.get("resolution") or [528, 960]

    # Use cloned start clip's first_frame.png if ref_image not passed and not fl2va
    if ref_image is None and not use_fl2va:
        ff = BINS_DIR / src_proj / start_id / "first_frame.png"
        if ff.exists():
            dst_in = COMFY_ROOT / "input" / f"loopbench_{src_proj}_{start_id[-6:]}.png"
            if not dst_in.exists():
                shutil.copyfile(ff, dst_in)
            ref_image = dst_in.name

    graph = build_loop_gen_graph(
        project=exp_proj,
        left_id=left_id,
        rejoin_id=start_id,
        prompt_text=prompt_text,
        width=int(w),
        height=int(h),
        length=int(length),
        seed=seed,
        continuation_frames=continuation_frames,
        unet_name=unet_name,
        lora_name=lora_name,
        lora_strength=lora_strength,
        steps=steps,
        scheduler=scheduler,
        ref_image=ref_image,
        cache_cfg_overrides=cache_cfg_overrides,
        filename_prefix=f"loop_bench/{tag}_gen",
        port=port,
        use_fl2va=use_fl2va,
    )
    print(f"=== Running exp {tag} (proj={exp_proj}, {w}x{h}, len={length}, ov={continuation_frames}, steps={steps}, fl2va={use_fl2va}) ===", flush=True)
    pid = _api("prompt", {"prompt": graph}, port=port)["prompt_id"]
    entry = wait_prompt(pid, port=port, timeout_s=1200.0)
    gen_s = entry.get("_elapsed_s")

    # Find newly saved clip_id in exp_proj
    idx = json.loads((BINS_DIR / exp_proj / ".bin_index.json").read_text(encoding="utf-8"))
    new_clips = [c for c in idx["clips"] if c.get("bridge_rejoin_clip_id") == start_id]
    if not new_clips:
        raise RuntimeError(f"No loop clip saved in {exp_proj}")
    new_clip = sorted(new_clips, key=lambda c: c.get("created_at", ""))[-1]
    end_id = new_clip["clip_id"]
    entry_f = compute_entry_frame(exp_proj, start_id, end_id)

    has_repair = server_has_input("MiniMaxClipBinLineageDecode", "repair_loop_seam", port=port)
    mp4_h, dec_s = export_lineage_via_comfy(exp_proj, start_id, end_id, f"loop_bench/{tag}_halo", use_context_halo=True, port=port)
    aud_h_t = load_audio_ffmpeg(mp4_h)
    strip_raw = out_dir / f"{tag}_raw.png"
    m_h, m_r_local, rep_local_ok = measure_video_mp4_streaming(
        mp4_h,
        aud_h_t[0] if aud_h_t else None,
        entry_frame=entry_f,
        strip_out=strip_raw,
        strip_title=f"{tag} raw",
        apply_repair_fn=None if has_repair else _repair_fn_current,
    )

    strip_rep = out_dir / f"{tag}_rep.png"
    if has_repair:
        mp4_r, _ = export_lineage_via_comfy(exp_proj, start_id, end_id, f"loop_bench/{tag}_halo_rep", use_context_halo=True, repair_loop_seam=True, port=port)
        aud_r_t = load_audio_ffmpeg(mp4_r)
        m_r, _, _ = measure_video_mp4_streaming(
            mp4_r,
            aud_r_t[0] if aud_r_t else None,
            entry_frame=entry_f,
            strip_out=strip_rep,
            strip_title=f"{tag} rep",
        )
        rep_ok = True
    else:
        m_r = m_r_local or m_h
        rep_ok = rep_local_ok

    rec = {
        "tag": tag,
        "project": exp_proj,
        "clip_id": end_id,
        "gen_s": gen_s,
        "decode_s": dec_s,
        "entry_frame": entry_f,
        "halo_mp4": str(mp4_h),
        "strip_raw": str(strip_raw),
        "strip_rep": str(strip_rep),
        "raw": m_h,
        "repaired": m_r,
        "repair_triggered": bool(rep_ok),
        "cache_cfg_overrides": cache_cfg_overrides or {},
        "continuation_frames": continuation_frames,
        "unet_name": unet_name,
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  done gen={gen_s}s dec={dec_s} | RAW: wrap={m_h['wrap_ratio']}x accel={m_h['wrap_accel']} hold={m_h['is_hold']} snap={m_h['tail_snap_ratio']}x entry={m_h.get('entry_ratio')}x luma={m_h['luma_jump']} ch={m_h['chroma_jump']} aud_dip={m_h.get('audio_mid_dip_db')}dB", flush=True)
    print(f"  REP({rep_ok}): wrap={m_r['wrap_ratio']}x accel={m_r['wrap_accel']} snap={m_r['tail_snap_ratio']}x luma={m_r['luma_jump']} ch={m_r['chroma_jump']}", flush=True)
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_base = sub.add_parser("baseline")
    p_base.add_argument("--out-dir", type=Path, required=True)
    p_base.add_argument("--port", type=int, default=DEFAULT_PORT)

    p_exp = sub.add_parser("run-exp")
    p_exp.add_argument("--tag", required=True)
    p_exp.add_argument("--src-proj", default="壁纸_v2")
    p_exp.add_argument("--start-id", default="clip_20261221_225352_721372_Shot17")
    p_exp.add_argument("--left-id", default="clip_20261222_204757_427243_Shot23")
    p_exp.add_argument("--prompt-source-id", default="clip_20261222_230026_320155_Shot24")
    p_exp.add_argument("--out-dir", type=Path, required=True)
    p_exp.add_argument("--seed", type=int, default=424242)
    p_exp.add_argument("--length", type=int, default=124)
    p_exp.add_argument("--ov", default="22")
    p_exp.add_argument("--unet", default="minimax_h3_ref2va_int8_convrot.safetensors")
    p_exp.add_argument("--lora", default="dmad_minimax_h3_4step_full_critic_comfyui.safetensors")
    p_exp.add_argument("--lora-strength", type=float, default=0.8)
    p_exp.add_argument("--steps", type=int, default=6)
    p_exp.add_argument("--scheduler", default="simple")
    p_exp.add_argument("--fl2va", action="store_true")
    p_exp.add_argument("--cfg-json", default="{}")
    p_exp.add_argument("--half-res", action="store_true")
    p_exp.add_argument("--port", type=int, default=DEFAULT_PORT)

    args = parser.parse_args()
    if args.cmd == "baseline":
        run_baseline_exports(args.out_dir, port=args.port)
    elif args.cmd == "run-exp":
        run_single_exp(
            args.tag,
            args.src_proj,
            args.start_id,
            args.left_id,
            args.prompt_source_id,
            args.out_dir,
            seed=args.seed,
            length=args.length,
            continuation_frames=args.ov,
            unet_name=args.unet,
            lora_name=args.lora or None,
            lora_strength=args.lora_strength,
            steps=args.steps,
            scheduler=args.scheduler,
            use_fl2va=args.fl2va,
            cache_cfg_overrides=json.loads(args.cfg_json),
            port=args.port,
            half_res=args.half_res,
        )


if __name__ == "__main__":
    main()
