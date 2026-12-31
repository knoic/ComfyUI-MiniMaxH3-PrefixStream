"""Local motion evidence for H3 temporal damping. No frame synthesis."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .subspace_ops import get_subspace_ops


def _patch_mse(diff: torch.Tensor) -> torch.Tensor:
    # Pool before choosing the displacement, never after a per-pixel minimum.
    return F.avg_pool2d(diff.square().mean(1), 5, stride=1, padding=2)


def aligned_neighbors(x: torch.Tensor, offset: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Read symmetric neighbors using signed linear offsets [B,T-2,H,W]."""
    h, w = x.shape[-2:]
    index = torch.arange(h * w, device=x.device).view(1, 1, h, w)

    def read(source, positions):
        indices = positions.flatten(2).unsqueeze(1).expand(-1, x.shape[1], -1, -1)
        return source.flatten(3).gather(3, indices).view_as(source)

    return read(x[:, :, :-2], index - offset), read(x[:, :, 2:], index + offset)


def motion_evidence(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate motion from the two endpoints, then check against the center.

    Input is the generated body [B,3,T,H,W] in the H3 RGB projection.
    Only accept trajectories that beat zero displacement on both sides.
    A static texture alternating between two states has identical endpoints
    and cannot win. Neither the prefix nor the root is needed for matching.
    """
    h, w = rgb.shape[-2:]
    prev, cur, nxt = rgb[:, :, :-2], rgb[:, :, 1:-1], rgb[:, :, 2:]
    baseline = _patch_mse(prev - nxt)
    best = baseline
    offset = torch.zeros_like(best, dtype=torch.long)
    # Every candidate must have two complete 5x5 patches inside the image.
    rows = torch.arange(h, device=rgb.device)[:, None]
    cols = torch.arange(w, device=rgb.device)[None, :]
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy == dx == 0:
                continue
            valid = ((rows >= 2 + abs(dy)) & (rows < h - 2 - abs(dy))
                     & (cols >= 2 + abs(dx)) & (cols < w - 2 - abs(dx)))
            diff = prev.roll((dy, dx), (-2, -1)) - nxt.roll((-dy, -dx), (-2, -1))
            cost = _patch_mse(diff)
            better = valid & (cost < best)
            best = torch.where(better, cost, best)
            offset = torch.where(better, dy * w + dx, offset)

    left, right = aligned_neighbors(rgb, offset)

    def improvement(old, new):
        return (old - new) / old.clamp_min(1e-8)

    support = torch.minimum(
        improvement(_patch_mse(cur - prev), _patch_mse(cur - left)),
        improvement(_patch_mse(cur - nxt), _patch_mse(cur - right)),
    )
    score = torch.minimum(support, improvement(baseline, best))
    confidence = ((score - 0.25) / 0.60).clamp(0, 1)
    return confidence.unsqueeze(1), offset


def protect_motion(body: torch.Tensor, temporal_delta: torch.Tensor) -> torch.Tensor:
    """Remove the predictable moving component of the temporal filter update.

    Estimate that component from adjacent *corrections*, leaving the center
    out. Only withdraw a positive projection when both neighbors agree.
    Center on the supported region to preserve per-frame channel means.
    """
    f_mat = get_subspace_ops(body.device)[2]
    rgb = torch.einsum("bdthw,dc->bcthw", body, f_mat)
    confidence, offset = motion_evidence(rgb)
    delta = temporal_delta[:, :, 1:-1]
    left, right = aligned_neighbors(temporal_delta, offset)

    def dot(a, b):
        return (a * b).sum(1, keepdim=True)

    agreement = 2 * dot(left, right) / (dot(left, left) + dot(right, right)).clamp_min(1e-12)
    prediction = 0.5 * (left + right)
    projection = dot(delta, prediction) / dot(prediction, prediction).clamp_min(1e-12)
    weight = confidence * agreement.clamp(0, 1) * projection.clamp(0, 1)
    mass = weight.sum((-2, -1), keepdim=True)
    mean = (weight * prediction).sum((-2, -1), keepdim=True) / mass.clamp_min(1e-12)
    withdrawal = weight * (prediction - mean)
    # Centering can change the projection. Bound the final step by the
    # least-squares minimum of ||delta - step * withdrawal|| for each frame.
    def frame_dot(a, b):
        return dot(a, b).sum((-2, -1), keepdim=True)

    step = frame_dot(delta, withdrawal) / frame_dot(withdrawal, withdrawal).clamp_min(1e-12)
    result = temporal_delta.clone()
    result[:, :, 1:-1] -= step.clamp(0, 1) * withdrawal
    return result
