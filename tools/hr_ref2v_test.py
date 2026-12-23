"""Standalone Ref2V-Refresh experiment: clean Shot-1 frames in native <Video 1> ref slot.

Supports:
  fixed [--ref-frames 39|22]   Shot 5 -> Shot 6 (seed 624105, 22f overlap, 119 new frames)
  move  [--ref-frames 22|39]   Pullback + turn-around from Shot 5 (22f overlap, 119 new frames)
  report [--project NAME]      Read-only comparison vs Base, V2, V3-C and move_base/move_Off
"""
import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import hr_minute as h
import hr_short as a
from hr_roll import early_frames, roll_diff
from hr_seam_review import aligned_changes, band, frames as read_gray_frames, ratio as seam_ratio

REF_VIDEO_SENTENCE = (
    "<Video 1> is a clean appearance and lighting reference clip of <Subject 1> in this scene; "
    "preserve her clean skin texture, eye clarity, and soft lighting from <Video 1> while "
    "following the new motion, pose, and camera framing."
)

MOVE_BODY = """summary:
One continuous pullback tracking shot of Huang Rong turning away and walking along the lake.
detailed_description:
[Shot 1] She stops speaking, turns to her left into a clear side profile facing screen right, then turns her back to the viewer and walks briskly away along the lakeside path. The camera steadily dollies backwards and widens from a chest-up portrait to a full-body rear view. By the end both shoes and the path are visible, her back still facing the viewer, braids and ribbons swinging. Pink blossoms sweep through the foreground with pronounced parallax. Bright steady daylight. No cut or captions.
overall_soundscape:
Quiet footsteps and wind in the trees. No dialogue.
non_diegetic_music:
None."""


def _inject_video_ref_sentence(prompt: str) -> str:
    marker = "Omit the sheet layout."
    if marker in prompt:
        return prompt.replace(marker, f"{marker} {REF_VIDEO_SENTENCE}", 1)
    lines = prompt.splitlines()
    for idx, line in enumerate(lines):
        if line.startswith("<Picture 1>"):
            lines[idx] = f"{line} {REF_VIDEO_SENTENCE}"
            return "\n".join(lines)
    return f"{REF_VIDEO_SENTENCE}\n{prompt}"


def _attach_ref_video_nodes(g: dict, root_clip_id: str, ref_frames: int) -> None:
    if ref_frames == 39:
        batch_index = 102
    elif ref_frames == 22:
        batch_index = 119
    else:
        raise ValueError(f"Expected ref_frames in (22, 39), got {ref_frames}")
    g["501"] = copy.deepcopy(g["368"])
    g["501"]["inputs"]["clip_selection"] = root_clip_id
    g["502"] = {
        "class_type": "MiniMaxSafeVAEDecode",
        "inputs": {"vae": ["7", 0], "samples": ["501", 0]},
    }
    g["503"] = {
        "class_type": "ImageFromBatch",
        "inputs": {"image": ["502", 0], "batch_index": batch_index, "length": ref_frames},
    }
    g["99"]["inputs"]["ref_videos.ref_video_0"] = ["503", 0]


def run_fixed(ref_frames: int) -> str:
    source = a.bins / "HR_Minute_6plus1_control"
    proj = "HR_AB_ref2v22_6" if ref_frames == 39 else f"HR_AB_ref2v22_r{ref_frames}_6"
    h.port = 8188
    h.project = proj
    h.root = a.bins / proj
    index = json.loads((source / ".bin_index.json").read_text(encoding="utf8"))
    clips = sorted(index["clips"], key=lambda c: c["clip_id"])[:5]
    if len(clips) != 5:
        raise RuntimeError(f"Expected 5 clips in {source}, found {len(clips)}")
    if h.root.exists():
        raise FileExistsError(f"Refusing to overwrite existing project bin: {h.root}")

    for item in clips:
        item_copy = dict(item)
        item_copy["project_name"] = proj
        p = h.root / item_copy["clip_id"]
        p.mkdir(parents=True)
        for name in ("latent.safetensors", "first_frame.png", "tail_frame.png"):
            shutil.copyfile(source / p.name / name, p / name)
        (p / "meta.json").write_text(json.dumps(item_copy), encoding="utf8")
    index.update(project_name=proj, clips=[dict(c, project_name=proj) for c in clips], total_clips=len(clips))
    (h.root / ".bin_index.json").write_text(json.dumps(index), encoding="utf8")

    parent_id = clips[-1]["clip_id"]
    root_id = clips[0]["clip_id"]
    g = h.make(5, parent_id, control=True)
    g["366"]["inputs"].update(
        continuation_frames="22",
        anchor_sink_mode="Off (Default)",
        dit_feature_guard=0.55,
        ref_lighting_balance=1.6,
    )
    g["99"]["inputs"]["length"] = 141
    g["92"]["inputs"]["value"] = _inject_video_ref_sentence(g["92"]["inputs"]["value"])
    _attach_ref_video_nodes(g, root_id, ref_frames)

    (h.root / "trial.json").write_text(json.dumps(g, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Submitting fixed Ref2V-Refresh project={proj} ref_frames={ref_frames} overlap=22f length=141", flush=True)
    h.run(g)

    old = load_file(str(h.root / parent_id / "latent.safetensors"))["video"]
    child_latent = next(h.root.glob("*_Shot6/latent.safetensors"))
    new = load_file(str(child_latent))["video"]
    max_err = float(np.max(np.abs(old[:, :, -7:] - new[:, :, :7])))
    print(f"prefix_steps=7 max_error={max_err} new_shape={new.shape}", flush=True)
    if not np.array_equal(old[:, :, -7:], new[:, :, :7]):
        raise AssertionError(f"7-step prefix mismatch: max_err={max_err}")
    return proj


def run_move(ref_frames: int) -> None:
    source = a.bins / "HR_Minute_6plus1_control"
    h.port = 8188
    h.project = "HR_Minute_6plus1_control"
    h.root = source
    parent = next(source.glob("*_Shot5"))
    root_clip = next(source.glob("*_Shot1"))

    g = h.make(5, parent.name, control=True)
    del g["376"]
    g["105"]["inputs"]["filename_prefix"] = "HR_OtherModes/move_ref2v22"
    g["366"]["inputs"].update(
        continuation_frames="22",
        anchor_sink_mode="Off (Default)",
        dit_feature_guard=0.55,
        ref_lighting_balance=1.6,
    )
    g["99"]["inputs"]["length"] = 141
    desc = g["92"]["inputs"]["value"].split("summary:")[0]
    g["92"]["inputs"]["value"] = _inject_video_ref_sentence(desc + MOVE_BODY)
    _attach_ref_video_nodes(g, root_clip.name, ref_frames)

    out_dir = h.out / "HR_OtherModes"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "move_ref2v22_trial.json").write_text(json.dumps(g, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Submitting move Ref2V-Refresh ref_frames={ref_frames} overlap=22f length=141", flush=True)
    h.run(g)


def _read_color_frames(path: Path, max_frames: int | None = None) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    out = []
    try:
        if not cap.isOpened():
            raise FileNotFoundError(path)
        while max_frames is None or len(out) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            out.append(frame)
    finally:
        cap.release()
    return out


def _label_tile(img: np.ndarray, text: str) -> np.ndarray:
    tile = img.copy()
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(tile, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def _face_crop(img: np.ndarray) -> np.ndarray:
    # Centered portrait crop matching HR_Snap7 framing (608x832).
    return img[90:470, 114:494]


def report_fixed(proj: str) -> None:
    base_name = "HR_Minute_6plus1_control"
    root_dir = next((a.bins / base_name).glob("*_Shot1"))
    a.setup(root_dir)
    template = cv2.imread(str(root_dir / "tail_frame.png"), 0)[189:258, 241:384]

    specs = [
        ("Base", base_name, 12),
        ("V2", "HR_AB_v2-2-0-0-0_6", 12),
        ("V3-C", "HR_AB_v3C-2-0-0-0_6", 12),
        ("Ref2V", proj, 7),
    ]

    ref_early = list(early_frames(base_name, 6))
    energies = []
    rows = []
    video_frames_by_label = {}
    masks = []
    ratios_by_label = {}

    for label, name, prefix_steps in specs:
        bin_dir = a.bins / name
        parent_dir = next(bin_dir.glob("*_Shot5"))
        child_dir = next(bin_dir.glob("*_Shot6"))
        old_v = load_file(str(parent_dir / "latent.safetensors"))["video"]
        new_v = load_file(str(child_dir / "latent.safetensors"))["video"]
        prefix_err = float(np.max(np.abs(old_v[:, :, -prefix_steps:] - new_v[:, :, :prefix_steps])))

        new_body = new_v[0, :, prefix_steps:].transpose(1, 2, 3, 0).astype(float)
        if new_body.shape[0] != 35:
            raise ValueError(f"{label}: expected 35 new latent steps, got {new_body.shape[0]}")
        z, g_mag = a.split(new_body)
        buckets = np.digitize(g_mag, a.edges)
        rel = (a.norms(z) / a.limits[buckets])[a.area]
        valid = buckets[a.area] < 4
        masks.append(valid)
        ratios_by_label[label] = (rel, valid)

        full_stat = a.stat(new_body)
        tail_stat = a.stat(new_body[-12:-2])

        vid_path = h.out / name / "part06_00001.mp4"
        aud_path = h.out / name / "part06_00001-audio.mp4"
        last_gray = cv2.imread(str(parent_dir / "tail_frame.png"), 0)
        diffs, vals, eye_hf, checks = [], [], [], []
        for gray in read_gray_frames(vid_path):
            if len(diffs) < 9:
                checks.append(aligned_changes(last_gray, gray))
            diffs.append(float(cv2.absdiff(gray, last_gray).mean()))
            vals.append(band(gray, template))
            corr = cv2.matchTemplate(gray[100:390, 120:490], template, cv2.TM_CCOEFF_NORMED)
            _, _, _, (mx, my) = cv2.minMaxLoc(corr)
            eye = gray[100 + my + 25:100 + my + 65, 120 + mx:120 + mx + 143].astype("f")
            eye_hf.append(float((eye - cv2.GaussianBlur(eye, (5, 5), 1)).std()))
            last_gray = gray
        if len(vals) != 119:
            raise ValueError(f"{label}: expected 119 new frames, got {len(vals)}")
        energies.append(vals)
        join_abs, join_med, join_ratio = seam_ratio(diffs[:9])
        blur_r = seam_ratio([c[0] for c in checks])[2]
        warp_r = seam_ratio([c[1] for c in checks])[2]

        roll_vals = [roll_diff(bf, of) for bf, of in zip(ref_early, early_frames(name, 6))]
        roll_med = float(np.nanmedian(roll_vals)) if label != "Base" else 0.0

        video_frames_by_label[label] = _read_color_frames(vid_path)
        rows.append(
            dict(
                label=label,
                project=name,
                prefix_steps=prefix_steps,
                prefix_max_error=prefix_err,
                audio_exists=aud_path.exists(),
                tail_excess_pct=float(tail_stat[0]),
                full_excess_pct=float(full_stat[0]),
                eye_hf=float(np.median(eye_hf)),
                join_abs=float(join_abs),
                join_med=float(join_med),
                seam_ratio=float(join_ratio),
                seam_ratio_blur=float(blur_r),
                seam_ratio_warp=float(warp_r),
                roll_deg=roll_med,
            )
        )

    common_lat = np.logical_and.reduce(masks)
    valid_px = np.isfinite(energies).all(axis=0)
    px_medians = np.median(np.array(energies)[:, valid_px], axis=1)
    for idx, row in enumerate(rows):
        rel, _ = ratios_by_label[row["label"]]
        row["common_full_pct"] = float(100 * np.mean(rel[common_lat] > 1))
        row["common_tail_pct"] = float(100 * np.mean(rel[-12:-2][common_lat[-12:-2]] > 1))
        row["cheek_8_32_energy"] = float(px_medians[idx])

    print(f"Shared pixel frames: {int(valid_px.sum())}/119 | Shared latent pos: full={int(common_lat.sum())} tail={int(common_lat[-12:-2].sum())}")
    print(json.dumps(rows, indent=2))

    # Build side-by-side comparison PNG at frames 20, 60, 100 (0-based indices 20, 60, 100 -> 21, 61, 101/119)
    strip_rows = []
    for fidx in (20, 60, 100):
        tiles = [
            _label_tile(_face_crop(video_frames_by_label[label][fidx]), f"{label} f{fidx + 1}/119")
            for label, _, _ in specs
        ]
        strip_rows.append(np.hstack(tiles))
    grid = np.vstack(strip_rows)
    out_png = ROOT / "output" / "HR_Snap7" / "ref2v_fixed_compare.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), grid)
    print(f"Saved {out_png}")


def report_move() -> None:
    specs = [
        ("move_base", h.out / "HR_OtherModes" / "move_base_00001.mp4"),
        ("move_Off (V2)", h.out / "HR_OtherModes" / "move_Off_00001.mp4"),
        ("move_ref2v22", h.out / "HR_OtherModes" / "move_ref2v22_00001.mp4"),
    ]
    loaded = []
    for label, path in specs:
        fr = _read_color_frames(path)
        aud = path.with_name(path.stem + "-audio.mp4")
        print(f"{label}: frames={len(fr)} audio_exists={aud.exists()} path={path}")
        loaded.append((label, fr))

    strip_rows = []
    for fidx in (4, 24, 48, 114):
        tiles = []
        for label, fr in loaded:
            img = fr[min(fidx, len(fr) - 1)]
            # Scale down uniformly to 304x416 for compact inspection strip
            small = cv2.resize(img, (304, 416), interpolation=cv2.INTER_AREA)
            tiles.append(_label_tile(small, f"{label} f{fidx}"))
        strip_rows.append(np.hstack(tiles))
    grid = np.vstack(strip_rows)
    out_png = ROOT / "output" / "HR_Snap7" / "ref2v_move_compare.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), grid)
    print(f"Saved {out_png}")


def _attach_latent_ref_nodes(g: dict, root_clip_id: str, start_step: int, ref_steps: int) -> None:
    g["501"] = copy.deepcopy(g["368"])
    g["501"]["inputs"]["clip_selection"] = root_clip_id
    g["504"] = {
        "class_type": "MiniMaxRef2VLatentInject",
        "inputs": {
            "conditioning": ["367", 1],
            "scene_root": ["501", 0],
            "start_step": int(start_step),
            "ref_steps": int(ref_steps),
        },
    }
    g["77"]["inputs"]["conditioning"] = ["504", 0]


def run_fixed_latent(start_step: int, ref_steps: int, port: int) -> str:
    source = a.bins / "HR_Minute_6plus1_control"
    proj = "HR_AB_ref2vlat22_6" if ref_steps == 12 else f"HR_AB_ref2vlat22_r{ref_steps}_6"
    h.port = int(port)
    h.project = proj
    h.root = a.bins / proj
    index = json.loads((source / ".bin_index.json").read_text(encoding="utf8"))
    clips = sorted(index["clips"], key=lambda c: c["clip_id"])[:5]
    if len(clips) != 5:
        raise RuntimeError(f"Expected 5 clips in {source}, found {len(clips)}")
    if h.root.exists():
        raise FileExistsError(f"Refusing to overwrite existing project bin: {h.root}")

    for item in clips:
        item_copy = dict(item)
        item_copy["project_name"] = proj
        p = h.root / item_copy["clip_id"]
        p.mkdir(parents=True)
        for name in ("latent.safetensors", "first_frame.png", "tail_frame.png"):
            shutil.copyfile(source / p.name / name, p / name)
        (p / "meta.json").write_text(json.dumps(item_copy), encoding="utf8")
    index.update(project_name=proj, clips=[dict(c, project_name=proj) for c in clips], total_clips=len(clips))
    (h.root / ".bin_index.json").write_text(json.dumps(index), encoding="utf8")

    parent_id = clips[-1]["clip_id"]
    root_id = clips[0]["clip_id"]
    g = h.make(5, parent_id, control=True)
    g["366"]["inputs"].update(
        continuation_frames="22",
        anchor_sink_mode="Off (Default)",
        dit_feature_guard=0.55,
        ref_lighting_balance=1.6,
    )
    g["99"]["inputs"]["length"] = 141
    # Zero prompt changes, zero ref_videos on g["99"], zero VAE decode/re-encode.
    _attach_latent_ref_nodes(g, root_id, start_step=start_step, ref_steps=ref_steps)

    (h.root / "trial.json").write_text(json.dumps(g, ensure_ascii=False, indent=2), encoding="utf8")
    print(
        f"Submitting fixed-latent Ref2V project={proj} port={port} start_step={start_step} ref_steps={ref_steps} overlap=22f length=141",
        flush=True,
    )
    h.run(g)

    old = load_file(str(h.root / parent_id / "latent.safetensors"))["video"]
    child_latent = next(h.root.glob("*_Shot6/latent.safetensors"))
    new = load_file(str(child_latent))["video"]
    max_err = float(np.max(np.abs(old[:, :, -7:] - new[:, :, :7])))
    print(f"prefix_steps=7 max_error={max_err} new_shape={new.shape}", flush=True)
    if max_err > 1e-5:
        raise AssertionError(f"7-step prefix mismatch exceeds FP32 tolerance: max_err={max_err}")
    return proj


def run_move_latent(start_step: int, ref_steps: int, port: int) -> None:
    source = a.bins / "HR_Minute_6plus1_control"
    h.port = int(port)
    h.project = "HR_Minute_6plus1_control"
    h.root = source
    parent = next(source.glob("*_Shot5"))
    root_clip = next(source.glob("*_Shot1"))

    g = h.make(5, parent.name, control=True)
    del g["376"]
    g["105"]["inputs"]["filename_prefix"] = "HR_OtherModes/move_ref2vlat22"
    g["366"]["inputs"].update(
        continuation_frames="22",
        anchor_sink_mode="Off (Default)",
        dit_feature_guard=0.55,
        ref_lighting_balance=1.6,
    )
    g["99"]["inputs"]["length"] = 141
    desc = g["92"]["inputs"]["value"].split("summary:")[0]
    # Exact MOVE_BODY prompt with zero <Video 1> text added.
    g["92"]["inputs"]["value"] = desc + MOVE_BODY
    _attach_latent_ref_nodes(g, root_clip.name, start_step=start_step, ref_steps=ref_steps)

    out_dir = h.out / "HR_OtherModes"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "move_ref2vlat22_trial.json").write_text(json.dumps(g, ensure_ascii=False, indent=2), encoding="utf8")
    print(
        f"Submitting move-latent Ref2V port={port} start_step={start_step} ref_steps={ref_steps} overlap=22f length=141",
        flush=True,
    )
    h.run(g)


def _run_fixed_comparison(specs: list[tuple[str, str, int]], out_png: Path) -> None:
    base_name = "HR_Minute_6plus1_control"
    root_dir = next((a.bins / base_name).glob("*_Shot1"))
    a.setup(root_dir)
    template = cv2.imread(str(root_dir / "tail_frame.png"), 0)[189:258, 241:384]

    ref_early = list(early_frames(base_name, 6))
    energies = []
    rows = []
    video_frames_by_label = {}
    masks = []
    ratios_by_label = {}

    for label, name, prefix_steps in specs:
        bin_dir = a.bins / name
        parent_dir = next(bin_dir.glob("*_Shot5"))
        child_dir = next(bin_dir.glob("*_Shot6"))
        old_v = load_file(str(parent_dir / "latent.safetensors"))["video"]
        new_v = load_file(str(child_dir / "latent.safetensors"))["video"]
        prefix_err = float(np.max(np.abs(old_v[:, :, -prefix_steps:] - new_v[:, :, :prefix_steps])))

        new_body = new_v[0, :, prefix_steps:].transpose(1, 2, 3, 0).astype(float)
        if new_body.shape[0] != 35:
            raise ValueError(f"{label}: expected 35 new latent steps, got {new_body.shape[0]}")
        z, g_mag = a.split(new_body)
        buckets = np.digitize(g_mag, a.edges)
        rel = (a.norms(z) / a.limits[buckets])[a.area]
        valid = buckets[a.area] < 4
        masks.append(valid)
        ratios_by_label[label] = (rel, valid)

        full_stat = a.stat(new_body)
        tail_stat = a.stat(new_body[-12:-2])

        vid_path = h.out / name / "part06_00001.mp4"
        aud_path = h.out / name / "part06_00001-audio.mp4"
        last_gray = cv2.imread(str(parent_dir / "tail_frame.png"), 0)
        diffs, vals, eye_hf, checks = [], [], [], []
        for gray in read_gray_frames(vid_path):
            if len(diffs) < 9:
                checks.append(aligned_changes(last_gray, gray))
            diffs.append(float(cv2.absdiff(gray, last_gray).mean()))
            vals.append(band(gray, template))
            corr = cv2.matchTemplate(gray[100:390, 120:490], template, cv2.TM_CCOEFF_NORMED)
            _, _, _, (mx, my) = cv2.minMaxLoc(corr)
            eye = gray[100 + my + 25:100 + my + 65, 120 + mx:120 + mx + 143].astype("f")
            eye_hf.append(float((eye - cv2.GaussianBlur(eye, (5, 5), 1)).std()))
            last_gray = gray
        if len(vals) != 119:
            raise ValueError(f"{label}: expected 119 new frames, got {len(vals)}")
        energies.append(vals)
        join_abs, join_med, join_ratio = seam_ratio(diffs[:9])
        blur_r = seam_ratio([c[0] for c in checks])[2]
        warp_r = seam_ratio([c[1] for c in checks])[2]

        roll_vals = [roll_diff(bf, of) for bf, of in zip(ref_early, early_frames(name, 6))]
        roll_med = float(np.nanmedian(roll_vals)) if label != "Base" else 0.0

        video_frames_by_label[label] = _read_color_frames(vid_path)
        rows.append(
            dict(
                label=label,
                project=name,
                prefix_steps=prefix_steps,
                prefix_max_error=prefix_err,
                audio_exists=aud_path.exists(),
                tail_excess_pct=float(tail_stat[0]),
                full_excess_pct=float(full_stat[0]),
                eye_hf=float(np.median(eye_hf)),
                join_abs=float(join_abs),
                join_med=float(join_med),
                seam_ratio=float(join_ratio),
                seam_ratio_blur=float(blur_r),
                seam_ratio_warp=float(warp_r),
                roll_deg=roll_med,
            )
        )

    common_lat = np.logical_and.reduce(masks)
    valid_px = np.isfinite(energies).all(axis=0)
    px_medians = np.median(np.array(energies)[:, valid_px], axis=1)
    for idx, row in enumerate(rows):
        rel, _ = ratios_by_label[row["label"]]
        row["common_full_pct"] = float(100 * np.mean(rel[common_lat] > 1))
        row["common_tail_pct"] = float(100 * np.mean(rel[-12:-2][common_lat[-12:-2]] > 1))
        row["cheek_8_32_energy"] = float(px_medians[idx])

    print(f"Shared pixel frames: {int(valid_px.sum())}/119 | Shared latent pos: full={int(common_lat.sum())} tail={int(common_lat[-12:-2].sum())}")
    print(json.dumps(rows, indent=2))

    strip_rows = []
    for fidx in (20, 60, 100):
        tiles = [
            _label_tile(_face_crop(video_frames_by_label[label][fidx]), f"{label} f{fidx + 1}/119")
            for label, _, _ in specs
        ]
        strip_rows.append(np.hstack(tiles))
    grid = np.vstack(strip_rows)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), grid)
    print(f"Saved {out_png}")


def _run_move_comparison(specs: list[tuple[str, Path]], out_png: Path) -> None:
    loaded = []
    for label, path in specs:
        fr = _read_color_frames(path)
        aud = path.with_name(path.stem + "-audio.mp4")
        print(f"{label}: frames={len(fr)} audio_exists={aud.exists()} path={path}")
        loaded.append((label, fr))

    strip_rows = []
    for fidx in (4, 24, 48, 114):
        tiles = []
        for label, fr in loaded:
            img = fr[min(fidx, len(fr) - 1)]
            small = cv2.resize(img, (304, 416), interpolation=cv2.INTER_AREA)
            tiles.append(_label_tile(small, f"{label} f{fidx}"))
        strip_rows.append(np.hstack(tiles))
    grid = np.vstack(strip_rows)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), grid)
    print(f"Saved {out_png}")


def report_latent(latent_proj: str) -> None:
    fixed_specs = [
        ("Base", "HR_Minute_6plus1_control", 12),
        ("V2", "HR_AB_v2-2-0-0-0_6", 12),
        ("V3-C", "HR_AB_v3C-2-0-0-0_6", 12),
        ("Ref2V", "HR_AB_ref2v22_6", 7),
        ("Ref2V-Latent", latent_proj, 7),
    ]
    _run_fixed_comparison(fixed_specs, ROOT / "output" / "HR_Snap7" / "ref2v_latent_fixed_compare.png")

    move_specs = [
        ("move_base", h.out / "HR_OtherModes" / "move_base_00001.mp4"),
        ("move_Off (V2)", h.out / "HR_OtherModes" / "move_Off_00001.mp4"),
        ("move_ref2v22", h.out / "HR_OtherModes" / "move_ref2v22_00001.mp4"),
        ("move_ref2vlat22", h.out / "HR_OtherModes" / "move_ref2vlat22_00001.mp4"),
    ]
    _run_move_comparison(move_specs, ROOT / "output" / "HR_Snap7" / "ref2v_latent_move_compare.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_fixed = sub.add_parser("fixed")
    p_fixed.add_argument("--ref-frames", type=int, default=39, choices=(22, 39))
    p_move = sub.add_parser("move")
    p_move.add_argument("--ref-frames", type=int, default=22, choices=(22, 39))
    p_rep = sub.add_parser("report")
    p_rep.add_argument("--project", default="HR_AB_ref2v22_6")
    p_rep.add_argument("--move-only", action="store_true")
    p_rep.add_argument("--fixed-only", action="store_true")
    p_flat = sub.add_parser("fixed-latent")
    p_flat.add_argument("--start-step", type=int, default=30)
    p_flat.add_argument("--ref-steps", type=int, default=12)
    p_flat.add_argument("--port", type=int, default=8197)
    p_mlat = sub.add_parser("move-latent")
    p_mlat.add_argument("--start-step", type=int, default=35)
    p_mlat.add_argument("--ref-steps", type=int, default=7)
    p_mlat.add_argument("--port", type=int, default=8197)
    p_rlat = sub.add_parser("report-latent")
    p_rlat.add_argument("--project", default="HR_AB_ref2vlat22_6")
    args = parser.parse_args()

    if args.cmd == "fixed":
        run_fixed(args.ref_frames)
    elif args.cmd == "move":
        run_move(args.ref_frames)
    elif args.cmd == "report":
        if not args.move_only:
            report_fixed(args.project)
        if not args.fixed_only:
            report_move()
    elif args.cmd == "fixed-latent":
        run_fixed_latent(args.start_step, args.ref_steps, args.port)
    elif args.cmd == "move-latent":
        run_move_latent(args.start_step, args.ref_steps, args.port)
    elif args.cmd == "report-latent":
        report_latent(args.project)


if __name__ == "__main__":
    main()
