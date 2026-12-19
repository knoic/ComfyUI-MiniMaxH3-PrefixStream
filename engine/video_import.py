"""Queue-only Clip Bin import using the workflow's two VAE loaders."""
import json
import math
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


def canvas(project, parent, width, height):
    clips = load_project_index(project).get("clips", [])
    if parent:
        clips = [c for c in clips if c["clip_id"] == parent]
        if not clips:
            raise ValueError("父镜头已不存在，请刷新镜头库")
    for clip in clips:
        shape = clip.get("video_shape") or []
        if len(shape) == 5 and shape[1] == 24:
            # Older ClipMeta.resolution assumes 8x compression. H3 uses 16x.
            return shape[4] * 16, shape[3] * 16
    scale = min(1, math.sqrt(768 * 1344 / (width * height)))
    return tuple(max(32, round(d * scale / 32) * 32) for d in (width, height))


def run_media(args):
    result = subprocess.run(args, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace")[-600:] or "视频读取失败")
    return result.stdout


def read_segment(path, project, parent, start, end, keep_audio):
    from .timeline_session_manager import get_ffmpeg_path, get_ffprobe_path
    ffmpeg, probe = get_ffmpeg_path(), get_ffprobe_path()
    if not ffmpeg or not probe:
        raise RuntimeError("导入需要 FFmpeg 和 FFprobe")
    options = ["-v", "error", "-protocol_whitelist", "file",
               "-format_whitelist", "mov,matroska,webm,avi,flv,asf,gif"]
    info = json.loads(run_media([probe, *options, "-show_entries",
        "stream=codec_type,width,height,duration:format=duration", "-of", "json", str(path)]))
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if not video:
        raise ValueError("文件没有视频轨道")
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start and (end == 0 or start < end)):
        raise ValueError("请选择有效的视频区间")
    w, h = canvas(project, parent, video["width"], video["height"])
    if min(w, h) < 32 or max(w, h) > 4096 or w * h > 2097152:
        raise ValueError("项目分辨率超出导入范围")
    command = [ffmpeg, "-nostdin", *options, "-ss", str(start), "-i", str(path)]
    # Count the actual CFR output, including for VFR sources without a duration.
    fps = "fps=24" + (f",trim=end={end - start}" if end else "")
    report = run_media([*command, "-map", "0:v:0", "-vf", fps,
                        "-progress", "pipe:1", "-f", "null", "-"])
    counts = [int(line[6:]) for line in report.splitlines() if line.startswith(b"frame=")]
    count = counts[-1] if counts else 0
    if count < 5:
        raise ValueError("所选视频不足 5 帧，请扩大区间")
    skip = (count - 5) % 17
    frames = count - skip
    vf = (f"{fps},trim=start_frame={skip},setpts=PTS-STARTPTS,"
          f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1")
    has_audio = keep_audio and any(s["codec_type"] == "audio" for s in info["streams"])
    start += skip / 24
    info = dict(filename=path.name, start=start, end=start + frames / 24, audio=has_audio)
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


def encode_video(vae, command, vf, w, h, frames, pcm, preview, progress):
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
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=errors) as proc:
        try:
            for pos in range(0, frames, VIDEO_STRIDE):
                size = min(VIDEO_STRIDE + 5, frames - pos)
                final = pos + size == frames
                raw = carry
                raw.extend(proc.stdout.read(size * frame_bytes - len(raw)))
                if len(raw) != size * frame_bytes:
                    raise RuntimeError("视频帧读取不完整")
                images = torch.frombuffer(raw, dtype=torch.uint8).view(size, h, w, 3).float().div_(255)
                if pos == 0:
                    first = images[0].clone()
                z = vae.encode(images)
                if tuple(z.shape) != (1, 24, steps_for_frames(size), h // 16, w // 16):
                    raise ValueError("请连接支持编码的 H3 视频 VAE")
                # H3 processes independent 17-frame groups, then drops three
                # tokens once at EOF. Re-encode the final 5 frames in the next
                # block so only the actual last group receives end padding.
                blocks.append((z if final else z[:, :, :-2]).cpu())
                progress.update(1)
                if final:
                    last = images[-1].clone()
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


def encode_audio(vae, pcm, ticks, progress):
    # Use absolute 40 Hz positions and context on both sides of each boundary.
    parts = []
    with pcm.open("rb") as stream:
        for start in range(0, ticks, AUDIO_STRIDE):
            end = min(ticks, start + AUDIO_STRIDE)
            left, right = max(0, start - 40), min(ticks, end + 40)
            stream.seek(left * 800 * 8)
            buf = bytearray((right - left) * 800 * 8)
            stream.readinto(buf)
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
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    @torch.inference_mode()
    def import_video(self, video_vae, audio_vae, filename, project, parent, name, start, end, keep_audio):
        from comfy.utils import ProgressBar
        path = input_video(filename)
        command, vf, w, h, n, skip, info = read_segment(path, project, parent, start, end, keep_audio)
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
