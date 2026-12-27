"""Regenerate the 50s Huang Rong talking-head demo with full-mode Ref2V-Latent and compare vs v2.7.0.

Usage:
  run [--port 8197] [--shots 10]   Generate HR_TalkingHead_50s_ref2v (resumable, starts from exact v2.7.0 Shot 1) and export HuangRong_50s.mp4
  compare                          Read-only comparison vs v2.7.0 across degradation, seams, and no-cut continuity
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import hr_minute as h
import hr_short as a
import hr_talk50 as t50
from hr_seam_review import aligned_changes, band, frames as read_gray_frames, ratio as seam_ratio

V27_PROJECT = "HR_TalkingHead_50s"
NEW_PROJECT = "HR_TalkingHead_50s_ref2v"


def _seed_shot1() -> list[dict]:
    src = a.bins / V27_PROJECT
    dst = a.bins / NEW_PROJECT
    if not dst.exists():
        src_index = json.loads((src / ".bin_index.json").read_text(encoding="utf8"))
        shot1 = sorted(src_index["clips"], key=lambda c: c["clip_id"])[0]
        dst_clip = dst / shot1["clip_id"]
        dst_clip.mkdir(parents=True)
        for name in ("latent.safetensors", "first_frame.png", "tail_frame.png"):
            shutil.copyfile(src / shot1["clip_id"] / name, dst_clip / name)
        shot1_copy = dict(shot1)
        shot1_copy["project_name"] = NEW_PROJECT
        (dst_clip / "meta.json").write_text(json.dumps(shot1_copy), encoding="utf8")
        new_index = dict(src_index)
        new_index.update(project_name=NEW_PROJECT, clips=[shot1_copy], total_clips=1)
        (dst / ".bin_index.json").write_text(json.dumps(new_index), encoding="utf8")
        print(f"Seeded {NEW_PROJECT} with exact v2.7.0 Shot 1: {shot1['clip_id']}", flush=True)
    return sorted(
        (json.loads(p.read_text(encoding="utf8")) for p in dst.glob("*/meta.json")),
        key=lambda c: c["clip_id"],
    )


def run_demo(port: int, total_shots: int) -> None:
    h.port = int(port)
    h.project = NEW_PROJECT
    h.root = a.bins / NEW_PROJECT
    h.lines = t50.h.lines[:9] + ["下回你来，我一定看好火候。"]
    actions = t50.actions

    clips = _seed_shot1()
    a.setup(h.root / clips[0]["clip_id"])
    parent = clips[-1]["clip_id"]
    for i in range(len(clips) - 1):
        assert clips[i + 1]["parent_clip_id"] == clips[i]["clip_id"]

    for i in range(len(clips), int(total_shots)):
        g = h.make(i, parent, control=True)
        g["366"]["inputs"]["anchor_sink_mode"] = "Talking Head (口播模式)"
        if i in actions:
            prompt = g["92"]["inputs"]["value"]
            prompt = prompt.replace(
                "Her face remains centered, front facing and sharply focused in soft steady daylight.",
                "Her face and hands stay in sharp focus under the same steady daylight.",
            ).replace(
                "She maintains warm eye contact, blinks and makes subtle natural expressions as she says",
                actions[i] + " Throughout this action she says",
            )
            g["92"]["inputs"]["value"] = prompt
        if i == 9:
            g["92"]["inputs"]["value"] += (
                "\nShe finishes the short line within three seconds, then holds a gentle closed-mouth smile in silence."
            )
        print(f"shot {i + 1}/{total_shots} (seed={624100 + i})", flush=True)
        h.run(g)

        clips = sorted(
            (json.loads(p.read_text(encoding="utf8")) for p in h.root.glob("*/meta.json")),
            key=lambda c: c["clip_id"],
        )
        assert len(clips) == i + 1
        meta = clips[-1]
        assert meta["parent_clip_id"] == parent and meta["frames"] == 119
        old_v = load_file(str(h.root / parent / "latent.safetensors"))["video"]
        new_v = load_file(str(h.root / meta["clip_id"] / "latent.safetensors"))["video"]
        max_err = float(np.max(np.abs(old_v[:, :, -12:] - new_v[:, :, :12])))
        full_stat = a.stat(new_v[0, :, 12:].transpose(1, 2, 3, 0).astype(float))
        tail_stat = a.stat(a.tail(new_v))
        print(
            f"  saved={meta['clip_id']} prefix_max_err={max_err} "
            f"full_excess={full_stat[0]}% tail_excess={tail_stat[0]}%",
            flush=True,
        )
        if max_err > 0.0:
            raise AssertionError(f"Expected bit-exact 12-step prefix archival, got {max_err}")
        parent = meta["clip_id"]

    if len(clips) == 10:
        out_mp4 = h.out / NEW_PROJECT / "HuangRong_50s.mp4"
        if not out_mp4.exists():
            print(f"Exporting continuous lineage decode -> {out_mp4}", flush=True)
            g = h.make(0, None)
            g = {k: g[k] for k in ("7", "8", "368", "105")}
            g["368"]["inputs"]["clip_selection"] = parent
            g["379"] = {
                "class_type": "MiniMaxClipBinLineageDecode",
                "inputs": dict(video_vae=["7", 0], audio_vae=["8", 0], lineage=["368", 5], use_context_halo=True),
            }
            g["105"]["inputs"].update(filename_prefix=NEW_PROJECT + "/joined", crf=13)
            h.run(g)
            folder = h.out / NEW_PROJECT
            source = max(folder.glob("joined_*-audio.mp4"), key=lambda p: p.stat().st_mtime)
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-n", "-i", str(source),
                    "-t", "50", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-af", "afade=t=out:st=49.9:d=0.1",
                    "-movflags", "+faststart", str(out_mp4),
                ],
                check=True,
            )
            print(f"Exported {out_mp4}", flush=True)


def _load_video_color(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    out = []
    try:
        if not cap.isOpened():
            raise FileNotFoundError(path)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            out.append(fr)
    finally:
        cap.release()
    return out


def _label(img: np.ndarray, text: str) -> np.ndarray:
    tile = img.copy()
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(tile, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def compare_demos() -> None:
    root_dir = next((a.bins / V27_PROJECT).glob("*_Shot1"))
    a.setup(root_dir)
    template = cv2.imread(str(root_dir / "tail_frame.png"), 0)[189:258, 241:384]

    projects = [("v2.7.0", V27_PROJECT), ("Ref2V-Latent", NEW_PROJECT)]
    mp4s = {label: h.out / proj / "HuangRong_50s.mp4" for label, proj in projects}
    gray_by_label = {label: list(read_gray_frames(path)) for label, path in mp4s.items()}
    for label, gr in gray_by_label.items():
        if len(gr) != 1200:
            raise ValueError(f"{label}: expected 1200 frames, got {len(gr)}")

    # 1. Per-shot degradation metrics (Shots 1..10)
    shot_rows = []
    for n in range(1, 11):
        entry = {"shot": n}
        if n == 1:
            start_f, end_f = 0, 158
        else:
            start_f = 158 + (n - 2) * 119
            end_f = min(1200, start_f + 119)
        for label, proj in projects:
            lat_path = next((a.bins / proj).glob(f"*_Shot{n}/latent.safetensors"))
            v = load_file(str(lat_path))["video"]
            body = v[0, :, (0 if n == 1 else 12):].transpose(1, 2, 3, 0).astype(float)
            full_s = a.stat(body)
            tail_s = a.stat(a.tail(v))
            px_bands = []
            eye_hf = []
            for gray in gray_by_label[label][start_f:end_f]:
                px_bands.append(band(gray, template))
                corr = cv2.matchTemplate(gray[100:390, 120:490], template, cv2.TM_CCOEFF_NORMED)
                _, sc, _, (mx, my) = cv2.minMaxLoc(corr)
                if sc >= 0.60:
                    eye = gray[100 + my + 25:100 + my + 65, 120 + mx:120 + mx + 143].astype("f")
                    eye_hf.append(float((eye - cv2.GaussianBlur(eye, (5, 5), 1)).std()))
            valid_b = [x for x in px_bands if np.isfinite(x)]
            entry[label] = dict(
                full_excess_pct=float(full_s[0]),
                tail_excess_pct=float(tail_s[0]),
                cheek_8_32_median=float(np.median(valid_b)) if valid_b else None,
                cheek_valid_frames=len(valid_b),
                eye_hf_median=float(np.median(eye_hf)) if eye_hf else None,
            )
        shot_rows.append(entry)

    # 2. Seam metrics across all 9 joins (Shots 2..10)
    seam_rows = []
    for n, cut in enumerate(range(158, 1200, 119), 2):
        entry = {"join": f"{n - 1}->{n}", "time_s": round(cut / 24.0, 3), "frame": cut}
        for label, _ in projects:
            gr = gray_by_label[label]
            diffs = [float(cv2.absdiff(gr[k], gr[k - 1]).mean()) for k in range(cut, cut + 9)]
            checks = [aligned_changes(gr[k - 1], gr[k]) for k in range(cut, cut + 9)]
            join_abs, join_med, r_raw = seam_ratio(diffs)
            r_blur = seam_ratio([c[0] for c in checks])[2]
            r_warp = seam_ratio([c[1] for c in checks])[2]
            entry[label] = dict(
                join_abs=round(float(join_abs), 3),
                join_med=round(float(join_med), 3),
                ratio=round(float(r_raw), 3),
                ratio_blur=round(float(r_blur), 3),
                ratio_warp=round(float(r_warp), 3),
            )
        seam_rows.append(entry)

    report = {"shots": shot_rows, "seams": seam_rows}
    out_json = ROOT / "output" / "HR_Snap7" / "talk50_v27_vs_ref2v.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))

    # 3. Visual comparison strips
    color = {label: _load_video_color(path) for label, path in mp4s.items()}
    # 3a. Action seam pairs: 6->7 (31s), 7->8 (36s), 8->9 (41s), 9->10 (46s)
    seam_cuts = [(6, 753), (7, 872), (8, 991), (9, 1110)]
    rows_img = []
    for prev_s, cut in seam_cuts:
        tiles = []
        for label, _ in projects:
            for offset, tag in ((-1, f"S{prev_s} end"), (0, f"S{prev_s + 1} start")):
                small = cv2.resize(color[label][cut + offset], (304, 416), interpolation=cv2.INTER_AREA)
                tiles.append(_label(small, f"{label} {tag} f{cut + offset}"))
        rows_img.append(np.hstack(tiles))
    seam_png = ROOT / "output" / "HR_Snap7" / "talk50_v27_vs_ref2v_seams.png"
    cv2.imwrite(str(seam_png), np.vstack(rows_img))
    print(f"Saved {seam_png}")

    # 3b. Face timeline strip at mid-shot of Shots 2, 4, 6, 8, 10
    mid_shots = [(2, 217), (4, 455), (6, 693), (8, 931), (10, 1155)]
    face_rows = []
    for label, _ in projects:
        tiles = []
        for shot_n, fidx in mid_shots:
            crop = color[label][fidx][90:470, 114:494]
            small = cv2.resize(crop, (304, 304), interpolation=cv2.INTER_AREA)
            tiles.append(_label(small, f"{label} S{shot_n} f{fidx}"))
        face_rows.append(np.hstack(tiles))
    face_png = ROOT / "output" / "HR_Snap7" / "talk50_v27_vs_ref2v_faces.png"
    cv2.imwrite(str(face_png), np.vstack(face_rows))
    print(f"Saved {face_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--port", type=int, default=8197)
    p_run.add_argument("--shots", type=int, default=10)
    sub.add_parser("compare")
    args = parser.parse_args()
    if args.cmd == "run":
        run_demo(args.port, args.shots)
    else:
        compare_demos()


if __name__ == "__main__":
    main()
