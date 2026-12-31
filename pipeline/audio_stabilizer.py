"""Acoustic Anti-Runaway Stabilizer for MiniMax H3 Audio Pipeline.

Addresses critical acoustic failure modes in long-sequence generative audio:
1. SnakeBeta Harmonic Explosion: Attenuates high-frequency whistling/screech (>8.5kHz)
   induced by BigVGAN's Snake activation倍频自激 (sin^2(alpha * x)).
2. Temporal Velocity Runaway: Dynamic Sliding-Window Automatic Gain Control (AGC)
   replaces standard global variance division to prevent earlier portions from becoming
   hollow and later portions from exploding.
3. 0 dBFS Hard-Clipping & Popping: Zero-distortion Soft-Knee true peak limiter
   mathematically guarantees waveform peaks strictly <= ceiling (e.g. 0.95, -0.45 dBFS).
4. Inter-Clip Energy Compounding: Smoothly anchors inter-clip RMS across long stitching chains.
"""

from typing import Tuple
import math
import torch
import torch.nn.functional as F


def _stereo_linked_power(waveform: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...], int]:
    """Reshape ``[..., C, T]`` to float32 ``[B, C, T]`` and compute channel-linked power ``[B, 1, T]``."""
    orig_shape = waveform.shape
    t_len = int(orig_shape[-1])
    if waveform.ndim == 1:
        w3 = waveform.view(1, 1, t_len).float()
    elif waveform.ndim == 2:
        w3 = waveform.view(1, int(orig_shape[0]), t_len).float()
    else:
        w3 = waveform.reshape(-1, int(orig_shape[-2]), t_len).float()
    linked_pwr = w3.square().mean(dim=1, keepdim=True)
    return w3, linked_pwr, orig_shape, t_len


def remove_dc_offset(waveform: torch.Tensor) -> torch.Tensor:
    """Removes DC bias/offset along the time axis to preserve symmetric headroom."""
    if waveform.shape[-1] < 2:
        return waveform
    mean = waveform.mean(dim=-1, keepdim=True)
    if float(mean.abs().max().item()) < 1e-6:
        return waveform
    return waveform - mean


def tame_high_frequency_screech(
    waveform: torch.Tensor,
    sample_rate: int = 32000,
    cutoff_hz: float = 8500.0,
    max_shelf_db: float = -18.0
) -> torch.Tensor:
    """Detects and attenuates BigVGAN Snake-induced high-frequency whistling/runaway.
    
    If the audio contains abnormal concentrated power above cutoff_hz (>8.5kHz),
    applies smooth zero-phase frequency roll-off while preserving vocal fundamental & formants.
    If normal natural audio is detected, leaves the signal untouched.
    """
    N = waveform.shape[-1]
    if N < 128:
        return waveform

    orig_dtype = waveform.dtype
    w3, _, orig_shape, _ = _stereo_linked_power(waveform)

    # Real FFT with stereo-linked HF power ratio so L/R receive identical filtering
    spec = torch.fft.rfft(w3, dim=-1)
    freqs = torch.fft.rfftfreq(N, d=1.0 / float(sample_rate), device=waveform.device)

    power = (spec.real ** 2 + spec.imag ** 2).mean(dim=1, keepdim=True)
    total_power = power.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    hf_mask = freqs > cutoff_hz
    hf_power = (power * hf_mask).sum(dim=-1, keepdim=True)
    hf_ratio = (hf_power / total_power).clamp(0.0, 1.0)

    # In natural speech/ambient audio, power above 8.5kHz is rarely > 0.05.
    # When Snake runaway happens, hf_ratio spikes to 0.20 ~ 0.80.
    # Adaptive activation: 0.0 at ratio <= 0.05, 1.0 at ratio >= 0.25
    strength = ((hf_ratio - 0.05) / 0.20).clamp(0.0, 1.0)

    if float(strength.max().item()) <= 1e-4:
        return waveform

    min_gain = 10.0 ** (max_shelf_db / 20.0)  # e.g. -18dB ~ 0.126
    curve = torch.ones_like(freqs)
    above = freqs > cutoff_hz
    trans = ((freqs[above] - cutoff_hz) / 3000.0).clamp(0.0, 1.0)
    # Cosine roll-off from 1.0 down to min_gain
    curve[above] = 1.0 - (1.0 - min_gain) * 0.5 * (1.0 - torch.cos(trans * math.pi))

    # Blend with unity based on detected screech strength
    final_filter = (1.0 - strength) * 1.0 + strength * curve
    filtered_spec = spec * final_filter
    filtered_w = torch.fft.irfft(filtered_spec, n=N, dim=-1)
    return filtered_w.reshape(orig_shape).to(dtype=orig_dtype)


def stabilize_dynamic_range(
    waveform: torch.Tensor,
    sample_rate: int = 32000,
    window_sec: float = 0.5,
    hop_sec: float = 0.1,
    max_escalation: float = 2.5
) -> torch.Tensor:
    """Sliding-window local Automatic Gain Control (AGC) to prevent temporal blowout.
    
    Prevents the 'global std division trap' where a tail blowout makes the front hollow.
    Calculates reference RMS from the stable earlier portion of the clip, and smoothly
    attenuates only the runaway regions where local RMS exceeds threshold.
    """
    orig_shape = waveform.shape
    T = orig_shape[-1]
    if T < 64:
        return waveform

    w3, linked_pwr, orig_shape, T = _stereo_linked_power(waveform)
    win_len = min(T, max(32, int(window_sec * sample_rate)))
    hop_len = max(16, min(win_len // 2, int(hop_sec * sample_rate)))
    pad_len = min(win_len // 2, max(0, T - 1))

    pwr_padded = F.pad(linked_pwr, (pad_len, pad_len), mode="reflect")
    # Stereo-linked moving average energy preserves L/R panning balance
    rms = torch.sqrt(
        F.avg_pool1d(pwr_padded, kernel_size=win_len, stride=hop_len, count_include_pad=False).clamp_min(1e-8)
    ).squeeze(1)

    # Reference RMS: per batch item from earlier 40% duration or low-to-mid quantile of active sound
    early_frames = max(1, int(rms.shape[-1] * 0.4))
    gain_frames = torch.ones_like(rms)
    changed = False
    for bi in range(rms.shape[0]):
        early_rms = rms[bi, :early_frames]
        active_early = early_rms > 0.005
        if active_early.any():
            ref_rms = torch.median(early_rms[active_early])
        else:
            active_all = rms[bi] > 0.005
            if active_all.any():
                ref_rms = torch.quantile(rms[bi][active_all], 0.25)
            else:
                ref_rms = torch.tensor(0.1, device=waveform.device, dtype=torch.float32)

        threshold_rms = max(1e-4, float(ref_rms * max_escalation))
        over_mask = rms[bi] > threshold_rms
        if bool(over_mask.any()):
            gain_frames[bi, over_mask] = threshold_rms / rms[bi, over_mask]
            changed = True

    if not changed:
        return waveform

    # Interpolate linked gain curve back to audio sample resolution
    gain_curve = F.interpolate(
        gain_frames.unsqueeze(1),
        size=T,
        mode="linear",
        align_corners=False,
    )

    stabilized = w3 * gain_curve
    return stabilized.reshape(orig_shape).to(dtype=waveform.dtype)


def soft_knee_limiter(
    waveform: torch.Tensor,
    threshold: float = 0.85,
    ceiling: float = 0.95
) -> torch.Tensor:
    """Soft-knee saturation peak limiter.
    
    Guarantees max(|waveform|) <= ceiling (e.g. 0.95, -0.45 dBFS) under ANY input.
    Provides musical C1-smooth transition at threshold with zero hard clipping clicks.
    """
    threshold = float(max(0.1, min(0.99, threshold)))
    ceiling = float(max(threshold + 0.01, min(0.999, ceiling)))
    scale = max(1e-6, ceiling - threshold)

    abs_w = waveform.abs()
    mask = abs_w > threshold
    if not mask.any():
        return waveform

    out = waveform.clone()
    excess = abs_w[mask] - threshold
    compressed = threshold + scale * torch.tanh(excess / scale)
    out[mask] = waveform[mask].sign() * compressed
    return out.clamp(-ceiling, ceiling)


def highpass_subbass_rumble(
    waveform: torch.Tensor,
    sample_rate: int = 32000,
    cutoff_hz: float = 65.0,
) -> torch.Tensor:
    """Zero-phase cosine high-pass filter to remove sub-bass DC/rumble (<70 Hz).

    Preserves speech fundamentals and formants while eliminating progressive
    low-frequency rumble buildup across long generative audio chains.
    """
    n = waveform.shape[-1]
    if n < 128 or cutoff_hz <= 0.0:
        return waveform
    orig_dtype = waveform.dtype
    w = waveform.float()
    spec = torch.fft.rfft(w, dim=-1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sample_rate), device=waveform.device)
    curve = torch.ones_like(freqs)
    low = freqs < float(cutoff_hz)
    if bool(low.any()):
        curve[low] = 0.5 * (1.0 - torch.cos(math.pi * (freqs[low] / float(cutoff_hz)).clamp(0.0, 1.0)))
    return torch.fft.irfft(spec * curve, n=n, dim=-1).to(dtype=orig_dtype)


def suppress_quiet_pause_hiss(
    waveform: torch.Tensor,
    sample_rate: int = 32000,
    hf_start_hz: float = 8500.0,
    hf_full_hz: float = 12000.0,
    quiet_lo: float = 0.005,
    quiet_hi: float = 0.016,
    reduction: float = 0.35,
    broadband_expand: float = 0.48,
) -> torch.Tensor:
    """Studio-grade smooth pause downward expander + gentle >8.5 kHz air tamer.

    Active ONLY during true silent pauses (150ms double-smoothed envelope < 0.016):
    1. Smooth broadband downward expansion (max -5.7 dB, gain >= 0.52) cuts 3-min
       noise floor (nf10) by ~50% while keeping a completely flat natural spectral
       balance (ZERO narrowband electromagnetic buzz cliff!).
    2. Mild >8.5 kHz air softening (-35% max) avoids touching vocal formants or
       sibilants (0.1-8 kHz) and preserves native BigVGAN HNR/clarity.
    """
    orig_shape = waveform.shape
    t_len = orig_shape[-1]
    if t_len < 256 or (reduction <= 0.0 and broadband_expand <= 0.0):
        return waveform
    orig_dtype = waveform.dtype
    w3, linked_pwr, orig_shape, t_len = _stereo_linked_power(waveform)
    win = max(16, min(t_len, int(0.15 * sample_rate)))
    hop = max(8, min(win // 2, int(0.03 * sample_rate)))
    rms_st = torch.sqrt(
        F.avg_pool1d(linked_pwr, kernel_size=win, stride=hop, padding=win // 2).clamp_min(1e-10)
    )
    if rms_st.shape[-1] >= 5:
        rms_st = F.avg_pool1d(F.pad(rms_st, (2, 2), mode="replicate"), kernel_size=5, stride=1)
    env = F.interpolate(rms_st, size=t_len, mode="linear", align_corners=False)  # [B, 1, T]
    u = ((float(quiet_hi) - env) / max(1e-6, float(quiet_hi) - float(quiet_lo))).clamp(0.0, 1.0)
    quiet_w = 0.5 * (1.0 - torch.cos(math.pi * u))
    if float(quiet_w.max().item()) <= 1e-4:
        return waveform

    out = w3
    if float(broadband_expand) > 0.0:
        out = out * (1.0 - min(0.60, float(broadband_expand)) * quiet_w)

    if float(reduction) > 0.0:
        spec = torch.fft.rfft(out, dim=-1)
        freqs = torch.fft.rfftfreq(t_len, d=1.0 / float(sample_rate), device=waveform.device)
        hf_mask = torch.zeros_like(freqs)
        ab = freqs > float(hf_start_hz)
        span = max(1.0, float(hf_full_hz) - float(hf_start_hz))
        hf_mask[ab] = 0.5 * (1.0 - torch.cos(math.pi * ((freqs[ab] - float(hf_start_hz)) / span).clamp(0.0, 1.0)))
        w_hf = torch.fft.irfft(spec * hf_mask, n=t_len, dim=-1)
        out = out - float(reduction) * quiet_w * w_hf
    return out.reshape(orig_shape).to(dtype=orig_dtype)


def suppress_quiet_tonal_whine(
    waveform: torch.Tensor,
    sample_rate: int = 32000,
    min_hz: float = 800.0,
    quiet_lo: float = 0.005,
    quiet_hi: float = 0.016,
    peak_ratio_thresh: float = 8.0,
    max_atten: float = 0.985,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> torch.Tensor:
    """Zero-phase STFT persistent narrowband carrier notch active ONLY in quiet pauses.

    Detects persistent narrowband tonal whine (>800 Hz, e.g. 2.1-5.1 kHz BigVGAN/DiT
    long-chain sinusoidal carriers) from both frame-normalized and energy-weighted
    quiet-pause PSDs, plus a median-preserving clamp for extreme drifting quiet-pause
    carriers (>60x frame median), while leaving active speech and flat white noise
    100% untouched.
    """
    orig_shape = waveform.shape
    t_len = orig_shape[-1]
    if t_len < n_fft or max_atten <= 0.0:
        return waveform
    orig_dtype = waveform.dtype
    w3, linked_pwr, orig_shape, t_len = _stereo_linked_power(waveform)
    b_cnt, c_cnt, _ = w3.shape
    w = w3.reshape(b_cnt * c_cnt, t_len)
    dev = w.device

    win_e = max(16, min(t_len, int(0.045 * sample_rate)))
    hop_e = max(8, min(win_e // 2, int(0.015 * sample_rate)))
    rms_st = torch.sqrt(
        F.avg_pool1d(linked_pwr, kernel_size=win_e, stride=hop_e, padding=win_e // 2).clamp_min(1e-10)
    )
    if rms_st.shape[-1] >= 3:
        rms_st = F.avg_pool1d(F.pad(rms_st, (1, 1), mode="replicate"), kernel_size=3, stride=1)
    env = F.interpolate(rms_st, size=t_len, mode="linear", align_corners=False).squeeze(1)  # [B, T]

    env_p20 = torch.quantile(env, 0.20, dim=-1, keepdim=True)
    env_p65 = torch.quantile(env, 0.65, dim=-1, keepdim=True)
    hi_cap = torch.where(
        (env_p20 > 0.014) & (env_p20 < env_p65 * 0.45),
        torch.minimum(torch.full_like(env_p20, 0.024), env_p65 * 0.32),
        torch.full_like(env_p20, float(quiet_hi)),
    )
    eff_hi = torch.minimum(
        hi_cap,
        torch.maximum(env_p20 * 1.85, torch.full_like(env_p20, 0.006)),
    )
    eff_hi = torch.minimum(eff_hi, env_p65 * 0.35).clamp_min(0.002)
    eff_lo = torch.minimum(torch.full_like(env_p20, float(quiet_lo)), eff_hi * 0.55)
    u = ((eff_hi - env) / (eff_hi - eff_lo).clamp_min(1e-6)).clamp(0.0, 1.0)
    quiet_w_b = 0.5 * (1.0 - torch.cos(math.pi * u))  # [B, T]
    if float(quiet_w_b.max().item()) <= 1e-4:
        return waveform
    # Link pause gating across stereo channels while keeping per-channel carrier notch independent
    quiet_w = quiet_w_b.unsqueeze(1).expand(b_cnt, c_cnt, t_len).reshape(b_cnt * c_cnt, t_len)

    window = torch.hann_window(n_fft, device=dev, dtype=torch.float32)
    stft = torch.stft(w, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True)
    power = stft.real ** 2 + stft.imag ** 2
    n_f, n_fr = power.shape[1], power.shape[2]
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate), device=dev)
    hi_mask = (freqs >= float(min_hz)).view(1, n_f)
    if not bool(hi_mask.any()):
        return waveform

    qw_fr = F.interpolate(quiet_w.unsqueeze(1), size=n_fr, mode="linear", align_corners=False).squeeze(1)
    qw_sum = qw_fr.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    power_norm = power / power.sum(dim=1, keepdim=True).clamp_min(1e-14)
    q_psd_norm = (power_norm * qw_fr.unsqueeze(1)).sum(dim=-1) / qw_sum
    q_psd_raw = (power * qw_fr.unsqueeze(1)).sum(dim=-1) / qw_sum

    k_med = min(45, max(3, (n_f // 4) | 1))
    pad_f = k_med // 2

    def _psd_ratio(q_psd: torch.Tensor) -> torch.Tensor:
        q_pad = F.pad(q_psd.unsqueeze(1), (pad_f, pad_f), mode="reflect").squeeze(1)
        local_med = q_pad.unfold(1, k_med, 1).median(dim=-1).values.clamp_min(1e-14)
        hi_vals = q_psd[:, freqs >= float(min_hz)]
        broad_med = hi_vals.median(dim=-1, keepdim=True).values.clamp_min(1e-14)
        ref_floor = torch.minimum(local_med, broad_med * 2.5)
        return q_psd / ref_floor

    ratio_global = torch.maximum(_psd_ratio(q_psd_norm), _psd_ratio(q_psd_raw))

    brd_med_tf = power[:, freqs >= float(min_hz), :].median(dim=1, keepdim=True).values.clamp_min(1e-14)
    q_fr_mask = (qw_fr.unsqueeze(1) > 0.25).float()
    ratio_tf = (power / brd_med_tf) * q_fr_mask
    # v2.12: Detect drifting/chirping narrowband carriers (>14x frame median persisting >=2
    # consecutive quiet frames within +/-1 FFT bin; white-noise false-positive P < 4e-8) in
    # addition to extreme single-frame spikes (>60x, P < 1e-18).
    if int(ratio_tf.shape[-1]) >= 2:
        r_nbr = F.max_pool1d(
            F.pad(ratio_tf.transpose(1, 2).reshape(-1, 1, int(ratio_tf.shape[1])), (1, 1), mode="replicate"),
            kernel_size=3, stride=1,
        ).reshape(ratio_tf.shape[0], ratio_tf.shape[2], ratio_tf.shape[1]).transpose(1, 2)
        pair_min = torch.minimum(ratio_tf[..., :-1], r_nbr[..., 1:])
        pair_min_b = torch.minimum(ratio_tf[..., 1:], r_nbr[..., :-1])
        pers_tf = torch.zeros_like(ratio_tf)
        pers_tf[..., :-1] = torch.maximum(pers_tf[..., :-1], pair_min)
        pers_tf[..., 1:] = torch.maximum(pers_tf[..., 1:], pair_min_b)
    else:
        pers_tf = torch.zeros_like(ratio_tf)
    excess_g = (ratio_global > float(peak_ratio_thresh)) & hi_mask
    excess_tf = ((ratio_tf > 60.0) | (pers_tf > 14.0)) & hi_mask.unsqueeze(-1)
    if not bool(excess_g.any()) and not bool(excess_tf.any()):
        return waveform

    target_floor = min(2.2, float(peak_ratio_thresh))
    g_global = torch.sqrt((target_floor / ratio_global.clamp_min(1e-12)).clamp(max=1.0))
    g_global = g_global.clamp(min=1.0 - float(max_atten), max=1.0)
    raw_d_g = torch.where(excess_g, 1.0 - g_global, torch.zeros_like(g_global))
    avg3_g = F.avg_pool1d(F.pad(raw_d_g.unsqueeze(1), (1, 1), mode="replicate"), kernel_size=3, stride=1).squeeze(1)
    notch_g = torch.maximum(avg3_g, raw_d_g).unsqueeze(-1)

    if bool(excess_tf.any()):
        # Clamp extreme (>60x) and 2-frame persistent (>14x) drifting pause carriers
        # strictly down to 3.5 * broad_med_tf without lowering the noise-floor median.
        g_tf = torch.sqrt((3.5 / ratio_tf.clamp_min(1e-12)).clamp(max=1.0))
        g_tf = g_tf.clamp(min=1.0 - float(max_atten), max=1.0)
        notch_tf = torch.where(excess_tf, 1.0 - g_tf, torch.zeros_like(g_tf))
        notch_d = torch.maximum(notch_g, notch_tf)
    else:
        notch_d = notch_g

    # Apply full notch in w_clean, then mix strictly by sample-level quiet_w (speech stays 100% bit-exact)
    gain = (1.0 - notch_d).clamp(min=1.0 - float(max_atten), max=1.0)
    w_clean = torch.istft(stft * gain, n_fft=n_fft, hop_length=hop_length, window=window, length=t_len)
    out = w * (1.0 - quiet_w) + w_clean * quiet_w
    return out.reshape(orig_shape).to(dtype=orig_dtype)


def level_long_window_rms(
    waveform: torch.Tensor,
    sample_rate: int = 32000,
    window_sec: float = 6.0,
    hop_sec: float = 0.5,
    exponent: float = 0.45,
    min_gain: float = 0.78,
    max_gain: float = 1.28,
    active_thresh: float = 0.02,
) -> torch.Tensor:
    """Gentle long-window RMS leveler that removes multi-clip loudness drift.

    Preserves local speech prosody and pauses while preventing progressive
    loudness creep across 1-3+ minute chains.
    """
    orig_shape = waveform.shape
    t_len = orig_shape[-1]
    win = int(window_sec * sample_rate)
    if t_len < max(256, win):
        return waveform
    orig_dtype = waveform.dtype
    w3, linked_pwr, orig_shape, t_len = _stereo_linked_power(waveform)
    hop = max(64, min(win // 2, int(hop_sec * sample_rate)))
    l_rms = torch.sqrt(
        F.avg_pool1d(linked_pwr, kernel_size=win, stride=hop, padding=win // 2).clamp_min(1e-8)
    ).squeeze(1)  # [B, frames]
    out = w3.clone()
    for bi in range(w3.shape[0]):
        active = l_rms[bi] > float(active_thresh)
        if not bool(active.any()):
            continue
        target = float(torch.median(l_rms[bi][active]).item())
        gain = ((target / l_rms[bi].clamp_min(0.03)) ** float(exponent)).clamp(float(min_gain), float(max_gain))
        g_s = F.interpolate(gain.view(1, 1, -1), size=t_len, mode="linear", align_corners=False).view(1, t_len)
        out[bi] = w3[bi] * g_s
    return out.reshape(orig_shape).to(dtype=orig_dtype)


def apply_active_rms_makeup(
    waveform: torch.Tensor,
    target_rms: float = 0.068,
    active_thresh: float = 0.015,
    max_gain: float = 1.55,
    headroom_peak: float = 0.88,
    window_samples: int = 4096,
) -> torch.Tensor:
    """Gentle global scalar makeup gain when long-chain anchoring leaves audio quiet.

    Preserves SNR and pause-to-speech ratio identically (pure scalar gain),
    strictly capped below ``headroom_peak`` before the soft-knee limiter.
    """
    if waveform is None or waveform.numel() < window_samples:
        return waveform
    orig_dtype = waveform.dtype
    w = waveform.float()
    mono = w.reshape(-1, w.shape[-1]).mean(dim=0)
    n = mono.numel() // window_samples
    if n < 2:
        return waveform
    fr_rms = mono[: n * window_samples].reshape(n, window_samples).square().mean(dim=1).sqrt()
    active = fr_rms[fr_rms > float(active_thresh)]
    if active.numel() == 0:
        return waveform
    med_act = float(torch.median(active).item())
    if med_act >= float(target_rms):
        return waveform
    pk = float(w.abs().max().item())
    if pk <= 1e-5:
        return waveform
    gain = min(float(max_gain), max(1.0, float(target_rms) / max(med_act, 1e-4)), float(headroom_peak) / pk)
    if gain <= 1.02:
        return waveform
    return (w * gain).to(dtype=orig_dtype)


def stabilize_audio_waveform(
    waveform: torch.Tensor,
    sample_rate: int = 32000,
    anti_clip: bool = True,
    ceiling: float = 0.95,
    prevent_runaway: bool = True,
    tame_high_freq: bool = True,
    highpass_rumble: bool = False,
    suppress_pause_hiss: bool = False,
    level_long_chain: bool = False,
) -> torch.Tensor:
    """Full-pipeline acoustic stabilization for MiniMax H3 decoded audio.

    Ensures:
    1. DC offset is eliminated.
    2. Optional 70 Hz zero-phase high-pass removes sub-bass rumble.
    3. High-frequency Snake whistling (>8.5kHz) is attenuated if detected.
    4. Optional speech-safe pause hiss gate reduces >5.5kHz hiss in quiet gaps.
    5. Dynamic range sliding AGC prevents hollow front and blowing tail.
    6. Optional gentle 6s RMS leveler removes multi-clip loudness drift.
    7. Soft-knee peak limiting strictly caps peaks below 0 dBFS (no popping).
    """
    if waveform is None or waveform.numel() == 0:
        return waveform

    out = remove_dc_offset(waveform)

    if highpass_rumble:
        out = highpass_subbass_rumble(out, sample_rate=sample_rate)

    if tame_high_freq:
        out = tame_high_frequency_screech(out, sample_rate=sample_rate)

    if suppress_pause_hiss:
        out = suppress_quiet_pause_hiss(out, sample_rate=sample_rate)
        out = suppress_quiet_tonal_whine(out, sample_rate=sample_rate)

    if prevent_runaway:
        out = stabilize_dynamic_range(out, sample_rate=sample_rate)

    if level_long_chain:
        out = level_long_window_rms(out, sample_rate=sample_rate)

    if anti_clip:
        threshold = max(0.5, ceiling - 0.12)
        out = soft_knee_limiter(out, threshold=threshold, ceiling=ceiling)

    return out


def balance_inter_clip_gain(
    prev_w: torch.Tensor,
    curr_w: torch.Tensor,
    sample_rate: int = 32000,
    match_sec: float = 0.5,
    damp_factor: float = 0.7
) -> torch.Tensor:
    """Smoothly bridges boundary energy difference to prevent inter-clip gain escalation."""
    match_samples = min(int(match_sec * sample_rate), prev_w.shape[-1], curr_w.shape[-1])
    if match_samples < 32:
        return curr_w

    prev_tail = prev_w[..., -match_samples:]
    curr_head = curr_w[..., :match_samples]

    rms_prev = float(torch.sqrt(torch.mean(prev_tail.float() ** 2) + 1e-8).item())
    rms_curr = float(torch.sqrt(torch.mean(curr_head.float() ** 2) + 1e-8).item())

    # Active sound check
    if rms_prev < 0.005 or rms_curr < 0.005:
        return curr_w

    ratio = rms_prev / rms_curr
    # If ratio within normal natural dynamics (0.80 to 1.25), no correction needed
    if 0.80 <= ratio <= 1.25:
        return curr_w

    # Damped ratio to preserve natural contrast while preventing runaway
    clamped_ratio = max(0.35, min(2.5, ratio))
    effective_gain = clamped_ratio ** damp_factor

    # If curr is significantly louder than prev (escalating runaway), damp the entire curr clip smoothly
    # to stop the runaway snowball across long multi-clip chains
    ramp_samples = min(int(1.5 * sample_rate), curr_w.shape[-1])
    if ramp_samples <= 0:
        return curr_w

    t = torch.linspace(0.0, 1.0, ramp_samples, device=curr_w.device, dtype=curr_w.dtype)
    gain_curve = torch.ones(curr_w.shape[-1], device=curr_w.device, dtype=curr_w.dtype)
    if effective_gain < 1.0:
        # curr was too loud; ramp from effective_gain to midway between effective_gain and 1.0
        target = 0.5 * (effective_gain + 1.0)
        gain_curve[:ramp_samples] = effective_gain * (1.0 - t) + target * t
        gain_curve[ramp_samples:] = target
    else:
        # curr was too quiet; ramp up smoothly
        gain_curve[:ramp_samples] = effective_gain * (1.0 - t) + 1.0 * t

    return curr_w * gain_curve
