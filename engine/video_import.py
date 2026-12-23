"""Queue-only Clip Bin import using the workflow's two VAE loaders."""
import json
import math
import shutil
from pathlib import Path
import subprocess
import tempfile

import torch

from .clip_bin_manager import load_project_index, project_locked, save_clip_asset
from .h3_grid import steps_for_frames
from .video_path_security import VIDEO_EXTENSIONS


def input_video(filename):
    import folder_paths
    root = Path(folder_paths.get_input_directory()).resolve()
    path = (root / "minimax_import" / filename).resolve()
    if (not filename or Path(filename).name != filename or ":" in filename
            or path.parent != root / "minimax_import" or not path.is_file()
            or path.suffix.lower() not in VIDEO_EXTENSIONS):
        raise ValueError("Invalid Clip Bin upload")
    return path


def display_size(video):
    """Match FFmpeg autorotation and normalize non-square pixels for H3."""
    width, height = video["width"], video["height"]
    sar = video.get("sample_aspect_ratio", "").split(":")
    if len(sar) == 2 and all(v.isdigit() and int(v) > 0 for v in sar):
        width = max(1, math.floor(width * int(sar[0]) / int(sar[1]) + .5))
    rotation = next((s["rotation"] for s in video.get("side_data_list", []) if "rotation" in s),
                    video.get("tags", {}).get("rotate", 0))
    return (height, width) if int(rotation) % 180 == 90 else (width, height)


AUTO_CROP_MAX_LOSS = 0.10


def canvas(project, parent, width, height, long_edge=0):
    """Return 32-aligned canvas and scaled dimensions (auto-crop <= 10%, else pad)."""
    if type(long_edge) is not int or long_edge not in (-1, 0) and not 32 <= long_edge <= 4096:
        raise ValueError("长边需为 32 至 4096 之间的整数")
    clips = load_project_index(project).get("clips", [])
    if parent:
        clips = [c for c in clips if c["clip_id"] == parent]
        if not clips:
            raise ValueError("父镜头已不存在，请刷新镜头库")
    target = None
    if long_edge == 0:
        for clip in clips:
            shape = clip.get("video_shape") or []
            if len(shape) == 5 and shape[1] == 24:
                target = shape[4] * 16, shape[3] * 16
                break
    if target:
        w, h = target
    else:
        edge = long_edge if long_edge > 0 else max(width, height)
        if long_edge == 0 and width * height > 768 * 1344:
            edge = math.floor(edge * math.sqrt(768 * 1344 / (width * height)) / 32) * 32
        scale = edge / max(width, height)
        initial = tuple(max(1, math.floor(d * scale + .5)) for d in (width, height))
        w, h = tuple((d + 31) // 32 * 32 for d in initial)
    if min(w, h) < 32 or max(w, h) > 4096 or w * h > 2097152:
        raise ValueError("入库尺寸过大，请选择较小的长边（最多 2,097,152 像素）")
    cover = max(w / width, h / height)
    contain = min(w / width, h / height)
    if 1.0 - contain / cover <= AUTO_CROP_MAX_LOSS:
        pw = max(w, math.floor(width * cover + .5))
        ph = max(h, math.floor(height * cover + .5))
    else:
        pw = min(w, max(1, math.floor(width * contain + .5)))
        ph = min(h, max(1, math.floor(height * contain + .5)))
    return w, h, pw, ph


def run_media(args):
    result = subprocess.run(args, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace")[-600:] or "视频读取失败")
    return result.stdout


def read_segment(path, project, parent, start, end, keep_audio, long_edge=0, preserve=False):
    from .timeline_session_manager import get_ffmpeg_path, get_ffprobe_path
    ffmpeg, probe = get_ffmpeg_path(), get_ffprobe_path()
    if not ffmpeg or not probe:
        raise RuntimeError("导入需要 FFmpeg 和 FFprobe")
    options = ["-v", "error", "-protocol_whitelist", "file",
               "-format_whitelist", "mov,matroska,webm,avi,flv,asf,gif"]
    info = json.loads(run_media([probe, *options, "-show_entries",
        "stream=codec_type,width,height,sample_aspect_ratio:stream_tags=rotate:stream_side_data=rotation",
        "-of", "json", str(path)]))
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if not video:
        raise ValueError("文件没有视频轨道")
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start and (end == 0 or start < end)):
        raise ValueError("请选择有效的视频区间")
    source_size = display_size(video)
    w, h, pw, ph = canvas(project, parent, *source_size, long_edge)
    command = [ffmpeg, "-nostdin", *options, "-ss", str(start), "-i", str(path)]
    # Count the actual CFR output, including for VFR sources without a duration.
    fps = "fps=24" + (f",trim=end={end - start}" if end else "")
    report = run_media([*command, "-map", "0:v:0", "-vf", fps,
                        "-progress", "pipe:1", "-f", "null", "-"])
    counts = [int(line[6:]) for line in report.splitlines() if line.startswith(b"frame=")]
    count = counts[-1] if counts else 0
    if count < 5:
        raise ValueError("所选视频不足 5 帧，请扩大区间")
    skip = 0 if preserve else (count - 5) % 17
    frames = count - skip
    if pw > w or ph > h:
        fit_vf = f"scale={pw}:{ph},crop={w}:{h}:{(pw-w)//2}:{(ph-h)//2},format=rgb24,setsar=1"
    elif pw < w or ph < h:
        fit_vf = f"scale={pw}:{ph},format=rgb24,setsar=1,pad={w}:{h}:{(w-pw)//2}:{(h-ph)//2}:black"
    else:
        fit_vf = f"scale={pw}:{ph},format=rgb24,setsar=1"
    vf = f"{fps},trim=start_frame={skip},setpts=PTS-STARTPTS,{fit_vf}"
    has_audio = keep_audio and any(s["codec_type"] == "audio" for s in info["streams"])
    start += skip / 24
    info = dict(filename=path.name, start=start, end=start + frames / 24, audio=has_audio,
                source_size=source_size, picture_size=[pw, ph], long_edge=long_edge)
    return command, vf, w, h, frames, skip, info


def prepare_pcm(command, pcm, frames, skip, has_audio):
    samples = round(frames * 32000 / 24)
    if has_audio:
        offset = round(skip * 32000 / 24)
        af = (f"aresample=32000:async=1:first_pts=0,atrim=start_sample={offset}:"
              f"end_sample={offset + samples},asetpts=PTS-STARTPTS")
        run_media([*command, "-map", "0:a:0", "-af", af, "-ac", "2", "-f", "f32le", str(pcm)])
    # Stereo float32, pad short tracks and silent clips without allocating a waveform.
    with pcm.open("ab") as f:
        f.truncate(samples * 8)


VIDEO_STRIDE = 17 * 3
AUDIO_STRIDE = 320


def encode_video(vae, command, vf, w, h, frames, pcm, preview, progress,
                 history=None, prefix=0, future=b"", padding=0):
    # Split the decoded stream once for the preview and the VAE. Never collect
    # a full movie worth of RGB pixels in RAM.
    args = [*command, "-f", "f32le", "-ar", "32000", "-ac", "2", "-i", str(pcm),
            "-filter_complex", f"[0:v:0]{vf},split=2[rgb][preview]",
            "-map", "[preview]", "-map", "1:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart", str(preview),
            "-map", "[rgb]", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    blocks = []
    carry = bytearray()
    frame_bytes = w * h * 3
    # Only the encoder sees context. The FFmpeg preview and posters stay body-only.
    body_end = prefix + frames
    frames = body_end + len(future) // frame_bytes + padding
    carry = history[-prefix * frame_bytes:] if prefix else bytearray()
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=errors) as proc:
        try:
            for pos in range(0, frames, VIDEO_STRIDE):
                size = min(VIDEO_STRIDE + 5, frames - pos)
                final = pos + size == frames
                raw = carry
                start = pos + len(raw) // frame_bytes
                stop = min(pos + size, body_end)
                if start < stop:
                    chunk = proc.stdout.read((stop - start) * frame_bytes)
                    if len(chunk) != (stop - start) * frame_bytes:
                        raise RuntimeError("视频帧读取不完整")
                    if history is not None:
                        history.extend(chunk[-17 * frame_bytes:])
                        del history[:-17 * frame_bytes]
                    raw.extend(chunk)
                    del chunk
                if pos + size > body_end:
                    offset = max(0, start - body_end) * frame_bytes
                    raw.extend(future[offset:(pos + size - body_end) * frame_bytes])
                    if padding:
                        raw.extend(raw[-frame_bytes:] * ((size * frame_bytes - len(raw)) // frame_bytes))
                if len(raw) != size * frame_bytes:
                    raise RuntimeError("视频帧读取不完整")
                images = torch.frombuffer(raw, dtype=torch.uint8).view(size, h, w, 3).float().div_(255)
                if pos == 0:
                    first = images[prefix].clone()
                if pos < body_end <= pos + size:
                    last = images[body_end - pos - 1].clone()
                z = vae.encode(images)
                if tuple(z.shape) != (1, 24, steps_for_frames(size), h // 16, w // 16):
                    raise ValueError("请连接支持编码的 H3 视频 VAE")
                # H3 processes independent 17-frame groups, then drops three
                # tokens once at EOF. Re-encode the final 5 frames in the next
                # block so only the actual last group receives end padding.
                blocks.append((z if final else z[:, :, :-2]).cpu())
                progress.update(1)
                if final:
                    break
                carry = raw[-5 * frame_bytes:]
                del images, z
            if proc.stdout.read(1):
                raise RuntimeError("视频帧数与预检不一致")
            if proc.wait():
                raise RuntimeError("预览视频编码失败")
        except BaseException as exc:
            proc.kill()
            proc.wait()
            errors.seek(0)
            detail = errors.read().decode(errors="replace").strip()
            if detail:
                exc.add_note(detail[-600:])
            raise
    return torch.cat(blocks, dim=2), torch.stack([first, last])


def encode_audio(vae, pcm, ticks, progress, start_sample=0, samples=None):
    # Use absolute 40 Hz positions and context on both sides of each boundary.
    parts = []
    with pcm.open("rb") as stream:
        for start in range(0, ticks, AUDIO_STRIDE):
            end = min(ticks, start + AUDIO_STRIDE)
            left, right = max(0, start - 40), min(ticks, end + 40)
            stream.seek((start_sample + left * 800) * 8)
            buf = bytearray((right - left) * 800 * 8)
            limit = len(buf) if samples is None else max(0, samples - left * 800) * 8
            stream.readinto(memoryview(buf)[:limit])
            audio = torch.frombuffer(buf, dtype=torch.float32).view(1, -1, 2)
            sound = vae.encode(audio)
            if tuple(sound.shape) != (1, 32, 2, right - left):
                raise ValueError("请连接 H3 音频 VAE")
            parts.append(sound[..., start - left:end - left].cpu())
            progress.update(1)
    return torch.cat(parts, dim=-1)


@project_locked
def publish(project_name, parent, **kwargs):
    if parent and not any(c["clip_id"] == parent for c in load_project_index(project_name)["clips"]):
        raise ValueError("导入期间父镜头已删除")
    return save_clip_asset(project_name=project_name, parent_clip_id=parent,
                           link_type="scene_cut", **kwargs)[0].clip_id


def _samples(frames):
    return round(frames * 32000 / 24)


def _continuous_import(video_vae, audio_vae, files, project, parent, name, start, end,
                       keep_audio, long_edge, progress_cls):
    if not isinstance(files, list) or not files or not all(isinstance(f, str) for f in files):
        raise ValueError("请选择连续视频文件")
    if len(files) > 1 and (start or end):
        raise ValueError("连续导入仅支持完整片段")
    segments = [read_segment(input_video(f), project, parent, start, end, keep_audio,
                             long_edge, preserve=True) for f in files]
    if len({s[2:4] for s in segments}) != 1:
        raise ValueError("连续片段的入库尺寸必须一致，请选择统一长边或匹配项目尺寸")
    windows = []
    total = 0
    for segment in segments:
        body = segment[4]
        prefix = next(n for n in (17, 13, 9, 5, 1, 0) if n <= total)
        tail = (5 - prefix - body) % 17
        windows.append((total, prefix, tail, prefix + body + tail))
        total += body
    progress = progress_cls(sum(max(1, math.ceil((n - 5) / VIDEO_STRIDE))
                                + math.ceil(round(n * 40 / 24) / AUDIO_STRIDE) + 2
                                for _, _, _, n in windows))
    history = bytearray()
    ids = []
    with tempfile.TemporaryDirectory(prefix="minimax_sequence_") as tmp:
        root = Path(tmp)
        timeline = root / "timeline.pcm"
        with timeline.open("wb") as stream:
            for i, (cmd, _, _, _, body, _, info) in enumerate(segments):
                pcm = root / f"{i}.pcm"
                prepare_pcm(cmd, pcm, body, 0, info["audio"])
                with pcm.open("rb") as src:
                    shutil.copyfileobj(src, stream)
                stream.truncate(_samples(windows[i][0] + body) * 8)
                stream.seek(0, 2)
                progress.update(1)
        for i, (cmd, vf, w, h, body, _, info) in enumerate(segments):
            origin, prefix, tail, n = windows[i]
            frame_bytes = w * h * 3
            future = bytearray()
            missing = tail
            for next_cmd, next_vf, _, _, count, _, _ in segments[i+1:]:
                if not missing:
                    break
                take = min(count, missing)
                future.extend(run_media([*next_cmd, "-map", "0:v:0", "-vf", next_vf,
                                         "-frames:v", str(take), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]))
                missing -= take
            if len(future) != (tail - missing) * frame_bytes:
                raise RuntimeError("无法读取相邻片段的重叠帧")
            preview = root / f"{i}.mp4"
            video, posters = encode_video(video_vae, cmd, vf, w, h, body, root / f"{i}.pcm",
                                          preview, progress, history, prefix, future, missing)
            sound = encode_audio(audio_vae, timeline, round(n * 40 / 24), progress,
                                 start_sample=_samples(origin - prefix), samples=_samples(n))
            info.update(body_frames=body, timeline_start=origin, borrowed_before=prefix,
                        borrowed_after=tail - missing, padded_after=missing)
            tag = name.strip() if len(files) == 1 else ""
            parent = publish(project, parent, video_tensor=video, audio_tensor=sound,
                             images=posters, shot_tag=(tag or Path(files[i]).stem)[:60],
                             raw_video_source=str(preview), import_info=info,
                             continuation_state={"minimax_prefix_frames": prefix,
                                                 "minimax_import_tail_frames": tail})
            ids.append(parent)
            progress.update(1)
    return {"ui": {"imported_clip": ids}, "result": ()}


class ImportVideo:
    CATEGORY = "_for_testing"
    OUTPUT_NODE = True
    FUNCTION = "import_video"
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video_vae": ("VAE",), "audio_vae": ("VAE",),
            "filename": ("STRING",), "project": ("STRING",), "parent": ("STRING",),
            "name": ("STRING",), "start": ("FLOAT",), "end": ("FLOAT",),
            "keep_audio": ("BOOLEAN",),
        }, "optional": {
            "long_edge": ("INT", {"default": 0, "min": -1, "max": 4096}),
            "sequence": ("STRING", {"default": ""}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    @torch.inference_mode()
    def import_video(self, video_vae, audio_vae, filename, project, parent, name, start, end, keep_audio,
                     long_edge=0, sequence=""):
        from comfy.utils import ProgressBar
        if sequence:
            return _continuous_import(video_vae, audio_vae, json.loads(sequence), project,
                                      parent, name, start, end, keep_audio, long_edge, ProgressBar)
        path = input_video(filename)
        command, vf, w, h, n, skip, info = read_segment(path, project, parent, start, end, keep_audio, long_edge)
        ticks = round(n * 40 / 24)
        progress = ProgressBar(max(1, math.ceil((n - 5) / VIDEO_STRIDE)) + math.ceil(ticks / AUDIO_STRIDE) + 2)
        with tempfile.TemporaryDirectory(prefix="minimax_import_") as tmp:
            pcm = Path(tmp) / "audio.pcm"
            preview = Path(tmp) / "video.mp4"
            prepare_pcm(command, pcm, n, skip, info["audio"])
            progress.update(1)
            video, posters = encode_video(video_vae, command, vf, w, h, n, pcm, preview, progress)
            sound = encode_audio(audio_vae, pcm, ticks, progress)
            clip_id = publish(project, parent, video_tensor=video, audio_tensor=sound,
                images=posters, shot_tag=(name.strip() or path.stem)[:60], raw_video_source=str(preview),
                continuation_state={"minimax_prefix_frames": 0}, import_info=info)
        progress.update(1)
        return {"ui": {"imported_clip": [clip_id]}, "result": ()}
