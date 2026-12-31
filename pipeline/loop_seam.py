"""Local corrections for a complete, phase-aligned H3 loop at export time.

Features:
- Chained, flow-advected bidirectional motion compensation (tracks moving subjects
  across the blend radius instead of warping with a single static seam field).
- Multi-scale photometric alignment (per-channel affine gain+bias plus 2-scale
  zero-mean spatial illumination field) with strict safety guards.
- Correlation-adaptive power-law audio crossfade with zero-endpoint WSOLA phase
  alignment, cross-seam RMS envelope equalization, and micro de-clicking,
  preserving the exact sample period and untouched interior.
"""

import math

import torch
import torch.nn.functional as F


def _calc_flow(gray_a, gray_b, cv2, scale: int):
    import numpy as np

    h, w = gray_a.shape[:2]
    sw = max(16, w // scale)
    sh = max(16, h // scale)
    ga = cv2.resize(gray_a, (sw, sh), interpolation=cv2.INTER_AREA) if scale > 1 else gray_a
    gb = cv2.resize(gray_b, (sw, sh), interpolation=cv2.INTER_AREA) if scale > 1 else gray_b
    field = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 15, 4, 7, 1.5, 0)
    if scale > 1:
        fx = cv2.resize(field[..., 0], (w, h), interpolation=cv2.INTER_LINEAR) * (w / float(sw))
        fy = cv2.resize(field[..., 1], (w, h), interpolation=cv2.INTER_LINEAR) * (h / float(sh))
        return np.stack((fx, fy), axis=-1).astype(np.float32)
    return field.astype(np.float32)


def _compute_advected_offsets(images: torch.Tensor, radius: int, act: float, cv2):
    """Compute excess-motion seam offsets and advect them along per-frame motion."""
    import numpy as np

    n = int(images.shape[0])
    height, width = int(images.shape[1]), int(images.shape[2])
    scale = 1 if min(height, width) < 192 else (2 if min(height, width) < 512 else 3)
    grid = np.stack(
        np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        ),
        axis=-1,
    )

    def _to_gray(frame_t: torch.Tensor):
        arr = (frame_t.detach().float().clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    g_tail = [_to_gray(images[n - 1 - i]) for i in range(radius + 1)]
    g_head = [_to_gray(images[i]) for i in range(radius + 1)]

    f_fwd = _calc_flow(g_tail[0], g_head[0], cv2, scale)
    f_bwd = _calc_flow(g_head[0], g_tail[0], cv2, scale)
    f_prev = _calc_flow(g_tail[1], g_tail[0], cv2, scale)
    f_next = _calc_flow(g_head[0], g_head[1], cv2, scale)

    def _endpoint_offset(across, reverse, along):
        back = cv2.remap(reverse, grid + across, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        error = np.linalg.norm(across + back, axis=-1, keepdims=True)
        speed = np.linalg.norm(across, axis=-1, keepdims=True)
        confidence = np.exp(-error / (2.0 + 0.25 * speed))
        # Pull both endpoints toward the predicted trajectory while preserving one frame interval.
        return (-0.48 * float(act) * (across - along) * confidence).astype(np.float32)

    off_l0 = _endpoint_offset(f_fwd, f_bwd, f_prev)
    off_r0 = _endpoint_offset(f_bwd, f_fwd, -f_next)

    tail_offs = [off_l0]
    cur = off_l0
    for i in range(1, radius):
        step_flow = _calc_flow(g_tail[i], g_tail[i - 1], cv2, scale)
        cur = cv2.remap(cur, grid + step_flow, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        tail_offs.append(cur)

    head_offs = [off_r0]
    cur = off_r0
    for i in range(1, radius):
        step_flow = _calc_flow(g_head[i], g_head[i - 1], cv2, scale)
        cur = cv2.remap(cur, grid + step_flow, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        head_offs.append(cur)

    return grid, tail_offs, head_offs


def repair_loop_video(images: torch.Tensor) -> bool:
    """Correct only the first and last adaptive radius frames of a closed loop, in place."""
    n = int(images.shape[0])
    if n < 16 or images.shape[-1] != 3 or not images.is_floating_point():
        return False
    height, width = int(images.shape[1]), int(images.shape[2])
    before = images[-2].float()
    last = images[-1].float()
    first = images[0].float()
    after = images[1].float()

    jump = float((last - first).abs().mean().item())
    normal = 0.5 * float(((last - before).abs().mean() + (after - first).abs().mean()).item())
    denom = max(normal, 1e-5)
    ratio = jump / denom
    # Smooth activation from 1.06x to 1.35x; upper abort cap raised to 0.28 relying on FB-flow gating.
    if jump < 0.0015 or ratio < 1.06 or jump > 0.28:
        return False

    act = max(0.0, min(1.0, (ratio - 1.06) / 0.29))
    radius = max(6, min(12, n // 6, int(round(6.0 + 3.5 * (ratio - 1.0)))))

    # ComfyUI ships OpenCV; keep multi-scale photometric correction usable on minimal installs.
    try:
        import cv2
    except ImportError:
        cv2 = None

    if cv2 is not None and min(height, width) >= 48:
        grid, tail_offs, head_offs = _compute_advected_offsets(images, radius, act, cv2)

        def _warp(frame: torch.Tensor, offset, weight: float) -> torch.Tensor:
            if weight <= 1e-5:
                return frame.float()
            pixels = frame.detach().float().cpu().numpy()
            result = cv2.remap(
                pixels,
                grid + offset * float(weight),
                None,
                cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            return torch.from_numpy(result).to(device=frame.device, dtype=torch.float32)

    else:
        tail_offs = [None] * radius
        head_offs = [None] * radius

        def _warp(frame: torch.Tensor, offset, weight: float) -> torch.Tensor:
            return frame.float()

    tail0 = _warp(last, tail_offs[0], 1.0)
    head0 = _warp(first, head_offs[0], 1.0)

    # Multi-scale photometric alignment: per-channel affine (gain + bias) toward seam midpoint.
    t_mu = tail0.mean(dim=(0, 1))
    h_mu = head0.mean(dim=(0, 1))
    t_sd = tail0.std(dim=(0, 1), unbiased=False).clamp_min(1e-3)
    h_sd = head0.std(dim=(0, 1), unbiased=False).clamp_min(1e-3)
    mid_mu = 0.5 * (t_mu + h_mu)
    mid_sd = 0.5 * (t_sd + h_sd)
    gain_t = (mid_sd / t_sd).clamp(0.90, 1.12)
    gain_h = (mid_sd / h_sd).clamp(0.90, 1.12)

    def _affine(x: torch.Tensor, mu: torch.Tensor, gain: torch.Tensor, target_mu: torch.Tensor, w_blend: float) -> torch.Tensor:
        g_eff = 1.0 + (gain - 1.0) * w_blend
        b_eff = (target_mu - mu) * w_blend
        return (x - mu) * g_eff + mu + b_eff

    tail_aff = _affine(tail0, t_mu, gain_t, mid_mu, act)
    head_aff = _affine(head0, h_mu, gain_h, mid_mu, act)

    # Two-scale (1/8 + 1/4) zero-mean spatial illumination field preserving high-frequency detail.
    residual = head_aff - tail_aff
    rf = residual.permute(2, 0, 1).unsqueeze(0)
    f8 = F.interpolate(rf, size=(max(1, height // 8), max(1, width // 8)), mode="area")
    f8 = F.avg_pool2d(f8, 3, stride=1, padding=1, count_include_pad=False)
    f8 = F.interpolate(f8, size=(height, width), mode="bilinear", align_corners=False)
    f4 = F.interpolate(rf, size=(max(1, height // 4), max(1, width // 4)), mode="area")
    f4 = F.avg_pool2d(f4, 3, stride=1, padding=1, count_include_pad=False)
    f4 = F.interpolate(f4, size=(height, width), mode="bilinear", align_corners=False)
    sp_field = (0.65 * f8 + 0.35 * f4)[0].permute(1, 2, 0)
    sp_field = (sp_field - sp_field.mean(dim=(0, 1), keepdim=True)).clamp(-0.10, 0.10)

    cand_tail0 = (tail_aff + 0.48 * act * sp_field).clamp_(0.0, 1.0)
    cand_head0 = (head_aff - 0.48 * act * sp_field).clamp_(0.0, 1.0)
    new_jump = float((cand_head0 - cand_tail0).abs().mean().item())
    if not math.isfinite(new_jump) or new_jump >= jump:
        return False

    images[-1] = cand_tail0.to(images.dtype)
    images[0] = cand_head0.to(images.dtype)
    for i in range(1, radius):
        weight = 0.5 + 0.5 * math.cos(math.pi * i / float(radius))
        wt_a = weight * act
        ti = _warp(images[-1 - i], tail_offs[i], weight)
        hi = _warp(images[i], head_offs[i], weight)
        ti = (_affine(ti, t_mu, gain_t, mid_mu, wt_a) + 0.48 * wt_a * sp_field).clamp_(0.0, 1.0)
        hi = (_affine(hi, h_mu, gain_h, mid_mu, wt_a) - 0.48 * wt_a * sp_field).clamp_(0.0, 1.0)
        images[-1 - i] = ti.to(images.dtype)
        images[i] = hi.to(images.dtype)
    return True


def blend_loop_audio(waveform: torch.Tensor, start: int, end: int, sample_rate: int) -> torch.Tensor:
    """Blend the two decoded copies of the same seam with WSOLA phase alignment and RMS equalization.

    Preserves the exact period `end - start` and leaves `body[..., radius:-radius]` untouched.
    Stage 1 applies zero-endpoint sin-windowed WSOLA lag alignment (<= 4.5 ms) inside the halo
    before correlation-adaptive power-law crossfading.
    Stage 2 smoothly equalizes circular-halo cross-seam RMS jumps (> 1.5 dB) and micro de-clicks
    any sharp sample discontinuity at the wrap boundary.
    """
    body = waveform[..., start:end].clone()
    wav_len = int(waveform.shape[-1])
    radius = min(round(0.04 * sample_rate), start, wav_len - end, (end - start) // 2)
    if radius < 2 or wav_len < 2:
        return body

    seg_a = waveform[..., end - radius:end + radius]
    a_f = seg_a.float()

    # Stage 1: Zero-endpoint WSOLA phase-aligned crossfade.
    max_lag = min(round(0.0045 * sample_rate), radius // 4, start - radius, wav_len - end - radius)
    if max_lag >= 1:
        cand = waveform[..., start - radius - max_lag:start + radius + max_lag].float()
        wins = cand.unfold(-1, 2 * radius, 1)
        reduce_dims = tuple(range(wins.ndim - 2)) + (wins.ndim - 1,)
        a_norm = a_f.norm().clamp_min(1e-8)
        dots = (wins * a_f.unsqueeze(-2)).sum(dim=reduce_dims)
        norms = wins.pow(2).sum(dim=reduce_dims).sqrt().clamp_min(1e-8)
        rhos = dots / (a_norm * norms)
        rho0 = float(rhos[max_lag].item())
        best_idx = int(rhos.argmax().item())
        best_lag = best_idx - max_lag
        best_rho = float(rhos[best_idx].item())
        if best_lag != 0 and best_rho > rho0 + 0.05 and best_rho > 0.15:
            win_len = 2 * radius
            idx_base = torch.arange(win_len, device=waveform.device, dtype=torch.float32)
            env = torch.sin(math.pi * idx_base / float(win_len - 1))
            pos_local = float(max_lag) + idx_base + float(best_lag) * env
            cand_len = int(cand.shape[-1])
            idx0 = pos_local.floor().long().clamp(0, cand_len - 2)
            frac = (pos_local - idx0.float()).clamp(0.0, 1.0)
            seg_b_f = cand[..., idx0] * (1.0 - frac) + cand[..., idx0 + 1] * frac
            eff_rho = best_rho
        else:
            seg_b_f = waveform[..., start - radius:start + radius].float()
            eff_rho = rho0
    else:
        seg_b_f = waveform[..., start - radius:start + radius].float()
        denom = (a_f.norm() * seg_b_f.norm()).clamp_min(1e-8)
        eff_rho = float((a_f * seg_b_f).sum().item() / denom.item())

    alpha = max(0.0, min(1.0, (eff_rho - 0.2) / 0.5))
    power = 0.5 + 0.5 * alpha

    phase = torch.linspace(0.0, math.pi, 2 * radius, device=waveform.device, dtype=torch.float32)
    w_lin = 0.5 - 0.5 * phase.cos()
    wa = (1.0 - w_lin).clamp_min(0.0).pow(power)
    wb = w_lin.clamp_min(0.0).pow(power)
    seam = (a_f * wa + seg_b_f * wb).to(dtype=waveform.dtype)
    body[..., -radius:] = seam[..., :radius]
    body[..., :radius] = seam[..., radius:]

    # Stage 2: Cross-seam RMS envelope equalizer (strictly inside [-radius:] and [:radius]).
    m = min(round(0.01 * sample_rate), radius // 2)
    if m >= 2:
        r_t = float(body[..., -m:].float().pow(2).mean().sqrt().item())
        r_h = float(body[..., :m].float().pow(2).mean().sqrt().item())
        rms_jump_db = 20.0 * abs(math.log10((r_h + 1e-7) / (r_t + 1e-7)))
        if rms_jump_db > 1.5 and max(r_t, r_h) > 0.005:
            r_mid = math.sqrt(0.5 * (r_t * r_t + r_h * r_h))
            if min(r_t, r_h) < 1e-3:
                if r_t >= r_h:
                    g_t = max(0.70, min(1.0, r_mid / max(r_t, 1e-6)))
                    g_h = 1.0
                else:
                    g_t = 1.0
                    g_h = max(0.70, min(1.0, r_mid / max(r_h, 1e-6)))
            else:
                g_t = max(0.55, min(1.80, r_mid / max(r_t, 1e-6)))
                g_h = max(0.55, min(1.80, r_mid / max(r_h, 1e-6)))
            w = 0.5 - 0.5 * torch.cos(
                torch.linspace(0.0, math.pi, radius, device=waveform.device, dtype=torch.float32)
            )
            body[..., -radius:] = (body[..., -radius:].float() * (1.0 + (g_t - 1.0) * w)).to(dtype=waveform.dtype)
            body[..., :radius] = (body[..., :radius].float() * (1.0 + (g_h - 1.0) * w.flip(0))).to(dtype=waveform.dtype)

    # Micro de-clicker across the inner 4 ms boundary.
    dm = min(round(0.004 * sample_rate), radius // 4)
    if dm >= 4:
        step_diff = float((body[..., 0] - body[..., -1]).abs().float().mean().item())
        tail_step = float((body[..., -dm:-1] - body[..., -dm + 1:]).abs().float().mean().item())
        head_step = float((body[..., 1:dm] - body[..., :dm - 1]).abs().float().mean().item())
        local_step = 0.5 * (tail_step + head_step)
        if step_diff > max(1e-4, 1.5 * local_step):
            delta = (body[..., 0:1] - body[..., -1:]).float()
            ramp = 0.5 * (
                1.0 - torch.cos(torch.linspace(0.0, math.pi, dm, device=waveform.device, dtype=torch.float32))
            )
            body[..., -dm:] = (body[..., -dm:].float() + 0.5 * delta * ramp).to(dtype=waveform.dtype)
            body[..., :dm] = (body[..., :dm].float() - 0.5 * delta * ramp.flip(0)).to(dtype=waveform.dtype)
    return body
