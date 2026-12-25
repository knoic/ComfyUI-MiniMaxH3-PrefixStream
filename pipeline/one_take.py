"""Decide whether a same-phase root window can safely replace older history."""
import logging
import torch
import torch.nn.functional as F

from .anchor_sink import _H3_LATENT_RGB_FACTORS

log = logging.getLogger("minimax_prefix_stream")


def should_refresh(root, history):
    scores = history_scores(root, history)
    if scores is None:
        log.info("[One-Take] Native history: incompatible window or insufficient cycles")
        return False
    drift, alignment, framing, motion = scores
    # Conservative pilot thresholds, measured on H3 single-shot archives.
    active = drift >= .15 and alignment >= .80 and framing >= .90 and motion >= .93
    log.info("[One-Take] refresh=%s drift=%.3f alignment=%.3f framing=%.3f motion_similarity=%.3f",
             active, drift, alignment, framing, motion)
    return active


@torch.no_grad()
def history_scores(root, history):
    """Compare the actual prefix and root tail, including the two seam steps."""
    if root.ndim != 5 or history.ndim != 5:
        return None
    t = history.shape[2]
    if (t < 7 or t % 5 != 2 or root.shape[2] < t or root.shape[2] % 5 != 2
            or root.shape[:2] != (1,24) or root.shape[3:] != history.shape[3:]
            or history.shape[:2] != (1,24)):
        return None
    x = torch.cat([root[:,:,-t:].detach().float().cpu(),history.detach().float().cpu()])
    if not torch.isfinite(x).all():
        return None
    # Remove the approximate RGB subspace before measuring channel drift.
    rgb = _H3_LATENT_RGB_FACTORS.cpu().float()
    u = torch.linalg.qr(rgb)[0]
    means = x.mean((-2,-1)).transpose(1,2)
    delta = (means[1]-means[0])[:-2]
    delta = delta - (delta@u)@u.T
    rms = delta.mean(0).square().mean().sqrt()
    # Suppress isolated differences that do not persist across phases.
    alignment = F.cosine_similarity(delta,delta.mean(0)[None],dim=1).median()
    y = F.adaptive_avg_pool2d(x.transpose(1,2).flatten(0,1),(12,12))
    y = (y.flatten(2).transpose(1,2) @ rgb).reshape(2,t,-1,3)
    y = y-y.mean(2,keepdim=True)
    feature = y.flatten(2)
    similarity = F.cosine_similarity(feature[0],feature[1],dim=1)
    framing = torch.minimum(similarity.median(),similarity[-2:].mean())
    # Compare equal temporal phases to avoid measuring the VAE packing pattern.
    movement = F.cosine_similarity(feature[1,-7:-5],feature[1,-2:],dim=1).mean()
    return tuple(float(v) for v in (rms,alignment,framing,movement))


@torch.no_grad()
def root_interior_framing_score(root, history):
    """Compare Shot-1 interior Ref2V window [5:12] against the current seam tail.

    Prevents a mathematical tautology on Shot 2 where ``history == root[:, :, -t:]``
    makes ``framing == 1.000`` trivially even when Shot 1 already walked away from
    its opening framing (e.g. One-Take walking out of a room into a courtyard).
    """
    if root is None or history is None or root.ndim != 5 or history.ndim != 5:
        return None
    if root.shape[:2] != (1, 24) or history.shape[:2] != (1, 24) or root.shape[3:] != history.shape[3:]:
        return None
    n = min(7, int(history.shape[2]), int(root.shape[2]) - 5)
    if n < 5:
        return None
    x = torch.cat([root[:, :, 5:5 + n].detach().float().cpu(), history[:, :, -n:].detach().float().cpu()])
    if not torch.isfinite(x).all():
        return None
    rgb = _H3_LATENT_RGB_FACTORS.cpu().float()
    y = F.adaptive_avg_pool2d(x.transpose(1, 2).flatten(0, 1), (12, 12))
    y = (y.flatten(2).transpose(1, 2) @ rgb).reshape(2, n, -1, 3)
    y = y - y.mean(2, keepdim=True)
    feat = y.flatten(2)
    return float(F.cosine_similarity(feat[0], feat[1], dim=1).mean().item())
