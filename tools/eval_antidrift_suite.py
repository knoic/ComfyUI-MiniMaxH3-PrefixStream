"""Unified 10-Dimension Anti-Degradation Evaluation Suite for PrefixStream.

Evaluates any Clip Bin project (and optional exported MP4) across:
  1. 21D Spectral Exceedance: full_exc, tail_exc (lower is better)
  2. Spatial HF Contrast Polarization: hfCV, p90/p10_lat (closer to root is better)
  3. Cross-Channel Manifold Drift: corrD, evMin, mean_L2, kurt_d (lower is better)
  4. Temporal & Phase Stability: p0/p4, tdiffR, seam_lat_tdiff (closer to 1.0)
  5. Spatial Exposure/Color Split: bg_Y_d, fc_Y_d, bg-fc split (closer to 0)
  6. Pixel Sharpness & Cleanliness (from MP4): lap_face, lap_bg, face/bg, p90/p10_px
  7. Seam Continuity (from MP4): seam_raw, seam_warp
  8. Identity/Color Histogram Similarity (from MP4): faceSim vs Shot 1
  9. Audio Anti-Runaway (from MP4 & audio latent): rms, peak, clip>0.99, nf10, aud_L2
 10. Prefix Bit-Exactness: max(prefix_max_err)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import imageio_ffmpeg
import numpy as np
from safetensors.numpy import load_file
from scipy.stats import kurtosis

PLUGIN = Path(__file__).resolve().parents[1]
if str(PLUGIN) not in sys.path:
    sys.path.insert(0, str(PLUGIN))
if str(PLUGIN / "tools") not in sys.path:
    sys.path.insert(0, str(PLUGIN / "tools"))

import hr_short as a
from pipeline.closed_loop_21d_anchor import _get_21d_operators


def _corr_mat(x: np.ndarray) -> np.ndarray:
    f = x.transpose(1, 2, 3, 0).reshape(-1, 24)
    f = f - f.mean(0, keepdims=True)
    c = (f.T @ f) / max(1, len(f) - 1)
    d = np.sqrt(np.diag(c) + 1e-12)
    return c / np.outer(d, d)


def _tile_hf(x: np.ndarray) -> tuple[float, float, float, float]:
    hp = x - (
        np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")[:, :, :-2, 1:-1]
        + np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")[:, :, 2:, 1:-1]
        + np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")[:, :, 1:-1, :-2]
        + np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")[:, :, 1:-1, 2:]
    ) / 4.0
    _, _, h, w = hp.shape
    vals = np.array(
        [np.sqrt((hp[:, :, i : i + 4, j : j + 4] ** 2).mean()) for i in range(0, h - 3, 4) for j in range(0, w - 3, 4)]
    )
    p10, p90 = float(np.percentile(vals, 10)), float(np.percentile(vals, 90))
    return float(vals.std() / max(vals.mean(), 1e-8)), p10, p90, p90 / max(p10, 1e-8)


def evaluate_chain(
    bin_dir: Path,
    prefix_steps: int = 12,
    max_shots: Optional[int] = None,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    clips = sorted(bin_dir.glob("*/meta.json"), key=lambda p: p.parent.name)
    if max_shots is not None:
        clips = clips[:max_shots]
    if not clips:
        raise ValueError(f"No clips in {bin_dir}")

    a.setup(clips[0].parent)
    d0 = load_file(str(clips[0].parent / "latent.safetensors"))
    v0 = d0["video"][0, :, : max(5, d0["video"].shape[2] - 5)].astype(np.float64)
    r_mean, r_std = v0.mean((1, 2, 3)), v0.std((1, 2, 3))
    r_corr = _corr_mat(v0)
    rf = v0.transpose(1, 2, 3, 0).reshape(-1, 24)
    rf = rf - rf.mean(0, keepdims=True)
    cov_r = (rf.T @ rf) / max(1, len(rf) - 1)
    ev_r, evec_r = np.linalg.eigh(cov_r)
    ord_r = np.argsort(ev_r)[::-1]
    ev_r, evec_r = ev_r[ord_r], evec_r[:, ord_r]

    _, _, f_mat = _get_21d_operators()
    F_np = f_mat.numpy()
    r_rgb = np.einsum("dthw,dc->cthw", v0, F_np)
    h_lat = v0.shape[2]
    w_lat = v0.shape[3]
    r_bg_y = float(r_rgb[:, :, : h_lat // 3, :].mean())
    r_fc_y = float(r_rgb[:, :, h_lat // 5 : 2 * h_lat // 3, w_lat // 4 : 3 * w_lat // 4].mean())

    r_td = float(np.sqrt(((v0[:, 1:] - v0[:, :-1]) ** 2).mean()))
    r_p0 = float(v0[:, 0::5].std())
    r_p4 = float(v0[:, 4::5].std())
    r_cv, r_p10, r_p90, r_pr = _tile_hf(v0)
    r_kurt = float(np.mean([kurtosis(v0[c].ravel()) for c in range(24)]))
    r_td_ph = [
        float(np.mean([np.sqrt(((v0[:, t + 1] - v0[:, t]) ** 2).mean()) for t in range(v0.shape[1] - 1) if t % 5 == ph]))
        for ph in range(5)
    ]

    has_aud = "audio" in d0
    a0_cm = d0["audio"].astype(np.float64).mean((0, 2, 3)) if has_aud else None

    rows: List[Dict[str, Any]] = []
    prev_tail = None
    max_pref_err = 0.0
    for i, mp in enumerate(clips, 1):
        d = load_file(str(mp.parent / "latent.safetensors"))
        v_full = d["video"][0].astype(np.float64)
        if i > 1 and prev_tail is not None and prefix_steps > 0:
            err = float(np.max(np.abs(prev_tail - v_full[:, :prefix_steps])))
            max_pref_err = max(max_pref_err, err)
        prev_tail = v_full[:, -prefix_steps:].copy() if prefix_steps > 0 else None
        body = v_full if i == 1 else v_full[:, prefix_steps:]

        fe = float(a.stat(body.transpose(1, 2, 3, 0))[0])
        te = float(a.stat(body[:, -10:].transpose(1, 2, 3, 0))[0])
        m_d = body.mean((1, 2, 3)) - r_mean
        st_r = body.std((1, 2, 3)) / (r_std + 1e-8)
        cd = float(np.linalg.norm(_corr_mat(body) - r_corr, "fro") / np.linalg.norm(r_corr, "fro"))

        bf = body.transpose(1, 2, 3, 0).reshape(-1, 24)
        bf = bf - bf.mean(0, keepdims=True)
        cb = (bf.T @ bf) / max(1, len(bf) - 1)
        evm = float((np.diag(evec_r.T @ cb @ evec_r)[6:] / (ev_r[6:] + 1e-12)).mean())

        cv, p10, p90, pr = _tile_hf(body)
        tdr = float(np.sqrt(((body[:, 1:] - body[:, :-1]) ** 2).mean()) / max(r_td, 1e-8))
        p0_off = (5 - (0 if i == 1 else prefix_steps % 5)) % 5
        p4_off = (p0_off - 1) % 5
        p04 = float((body[:, p0_off::5].std() / r_p0) / max(body[:, p4_off::5].std() / r_p4, 1e-8))
        ku = float(np.mean([kurtosis(body[c].ravel()) for c in range(24)]))

        brgb = np.einsum("dthw,dc->cthw", body, F_np)
        bg_y_d = float(brgb[:, :, : h_lat // 3, :].mean()) - r_bg_y
        fc_y_d = float(brgb[:, :, h_lat // 5 : 2 * h_lat // 3, w_lat // 4 : 3 * w_lat // 4].mean()) - r_fc_y

        seam_lat = 1.0
        if i > 1 and prefix_steps >= 2:
            ph = (prefix_steps - 1) % 5
            seam_lat = float(
                np.sqrt(((v_full[:, prefix_steps] - v_full[:, prefix_steps - 1]) ** 2).mean()) / max(r_td_ph[ph], 1e-8)
            )

        aud_l2 = 0.0
        if has_aud and "audio" in d and a0_cm is not None:
            aud_l2 = float(np.linalg.norm(d["audio"].astype(np.float64).mean((0, 2, 3)) - a0_cm))

        rows.append(
            {
                "shot": i,
                "full_exc": round(fe, 2),
                "tail_exc": round(te, 2),
                "mean_L2": round(float(np.linalg.norm(m_d)), 4),
                "ch16_d": round(float(m_d[16]), 4),
                "stdL": round(float(st_r[:14].mean()), 3),
                "stdH": round(float(st_r[14:].mean()), 3),
                "corrD": round(cd, 4),
                "evMin": round(evm, 3),
                "hfCV": round(cv, 4),
                "p10": round(p10, 4),
                "p90": round(p90, 4),
                "p90_10": round(pr, 3),
                "tdR": round(tdr, 3),
                "p0_p4": round(p04, 3),
                "kurt": round(ku, 3),
                "bg_fc_d": round(bg_y_d - fc_y_d, 4),
                "seam_lat": round(seam_lat, 3),
                "aud_L2": round(aud_l2, 4),
            }
        )

    cont = rows[1:] if len(rows) > 1 else rows
    summary: Dict[str, Any] = {
        "n_shots": len(rows),
        "prefix_max_err": max_pref_err,
        "root": rows[0],
        "mean_cont": {
            k: round(float(np.mean([r[k] for r in cont])), 4)
            for k in (
                "full_exc",
                "tail_exc",
                "mean_L2",
                "ch16_d",
                "stdL",
                "stdH",
                "corrD",
                "evMin",
                "hfCV",
                "p90_10",
                "tdR",
                "p0_p4",
                "kurt",
                "bg_fc_d",
                "seam_lat",
                "aud_L2",
            )
        },
        "shots": rows,
    }

    if mp4_path is not None and mp4_path.exists():
        px = _eval_mp4(mp4_path, len(rows))
        summary["pixel_audio"] = px
    return summary


def _eval_mp4(mp4: Path, n_shots: int) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(mp4))
    nF = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ref_hist = None
    px_rows = []
    for i in range(1, n_shots + 1):
        f0 = 0 if i == 1 else 158 + (i - 2) * 119
        f1 = 158 if i == 1 else f0 + 119
        if f0 >= nF:
            break
        idxs = np.linspace(f0 + 12, min(nF - 8, f1 - 12), 5).astype(int)
        ya, yb, yf, lf_, lbg, prs, fsims = [], [], [], [], [], [], []
        for f in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, bgr = cap.read()
            if not ok:
                continue
            hh, ww = bgr.shape[:2]
            rgb = bgr[:, :, ::-1].astype(np.float32)
            Y = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            bg = Y[: hh // 4, :]
            fc = Y[hh // 5 : hh // 2, ww // 3 : 2 * ww // 3]
            ya.append(float(Y.mean()))
            yb.append(float(bg.mean()))
            yf.append(float(fc.mean()))
            lf_.append(float(cv2.Laplacian(fc, cv2.CV_32F).var()))
            lbg.append(float(cv2.Laplacian(bg, cv2.CV_32F).var()))
            la = np.abs(cv2.Laplacian(Y, cv2.CV_32F))
            ts = np.array([la[y : y + 64, x : x + 64].mean() for y in range(0, hh - 63, 64) for x in range(0, ww - 63, 64)])
            prs.append(float(np.percentile(ts, 90) / (np.percentile(ts, 10) + 1e-6)))
            hr = cv2.calcHist([bgr[hh // 5 : hh // 2, ww // 3 : 2 * ww // 3]], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            cv2.normalize(hr, hr)
            if ref_hist is None and i == 1:
                ref_hist = hr.copy()
            fsims.append(float(cv2.compareHist(ref_hist, hr, cv2.HISTCMP_CORREL)))
        if ya:
            px_rows.append(
                {
                    "shot": i,
                    "Y": round(float(np.mean(ya)), 2),
                    "Y_bg": round(float(np.mean(yb)), 2),
                    "Y_fc": round(float(np.mean(yf)), 2),
                    "lap_f": round(float(np.mean(lf_)), 1),
                    "lap_bg": round(float(np.mean(lbg)), 1),
                    "f_bg": round(float(np.mean(lf_) / max(np.mean(lbg), 1e-6)), 3),
                    "p90_10_px": round(float(np.mean(prs)), 3),
                    "faceSim": round(float(np.mean(fsims)), 4),
                }
            )
    cap.release()

    # Audio
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    aud_stats = {}
    try:
        raw = subprocess.run([ffmpeg, "-v", "error", "-i", str(mp4), "-f", "f32le", "-ac", "1", "-ar", "32000", "-"], capture_output=True, check=True).stdout
        if raw:
            aud = np.frombuffer(raw, dtype=np.float32)
            w = aud[: (len(aud) // 3200) * 3200].reshape(-1, 3200)
            aud_stats = {
                "rms": round(float(np.sqrt((aud ** 2).mean())), 4),
                "peak": round(float(np.abs(aud).max()), 4),
                "clip_99": int((np.abs(aud) > 0.99).sum()),
                "nf10": round(float(np.percentile(np.sqrt((w ** 2).mean(1)), 10)), 5),
            }
    except Exception:
        pass
    return {"shots": px_rows, "audio": aud_stats}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("bin_dir", type=Path)
    p.add_argument("--mp4", type=Path, default=None)
    p.add_argument("--max-shots", type=int, default=None)
    args = p.parse_args()
    res = evaluate_chain(args.bin_dir, max_shots=args.max_shots, mp4_path=args.mp4)
    print(json.dumps(res, indent=2, ensure_ascii=False))
