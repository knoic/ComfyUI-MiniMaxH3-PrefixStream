"""Experimental H3 phase-wise common drift estimator for frozen 12-step prefixes."""
import logging
import torch
import torch.nn.functional as F
from .anchor_sink import _H3_LATENT_RGB_FACTORS

log = logging.getLogger("minimax_prefix_stream")


def phase_means(x, offset, proj):
    # Keep complete cycles only. Clip outlier frames within each phase.
    values = x.float().mean((-2,-1)).transpose(1,2)
    n = values.shape[1]//5
    cycles = values[:, :5*n].reshape(values.shape[0],n,5,24).roll(offset,2)
    center = cycles.median(1,keepdim=True).values
    distance = (cycles-center).square().mean(-1,keepdim=True).sqrt()
    weight = (0.15/distance.clamp_min(1e-6)).clamp_max(1) if n>2 else torch.ones_like(distance)
    return ((cycles*weight).sum(1)/weight.sum(1)) @ proj.to(values)


def bounded(delta):
    rms = delta.square().mean(-1,keepdim=True).sqrt()
    return delta * (0.60 * (rms-.015).clamp_min(0)).clamp_max(.14)/rms.clamp_min(1e-6)


class PhaseDrift:
    def __init__(self, root, mode):
        u = torch.linalg.qr(_H3_LATENT_RGB_FACTORS)[0]
        self.proj = torch.eye(24)-u@u.T
        self.baseline = phase_means(root.detach().cpu(),0,self.proj)
        self.mode = mode
        self.previous = None

    def delta(self, x, offset):
        return phase_means(x,offset,self.proj)-self.baseline.to(x.device)

    def history(self, x, span=10):
        correction = bounded(self.delta(x[:,:,:span],0))
        y = x.clone()
        y[:,:,:span] -= correction.repeat(1,span//5,1).transpose(1,2)[...,None,None].to(x)
        return y

    def velocity(self, step, x, v, sigma):
        if step <= 2 or step >= 7:
            self.previous = None
            return v
        clean = x[:,:,12:].float()-sigma*v[:,:,12:].float()
        d = self.delta(clean,2)
        prev = self.previous
        self.previous = (step,d.detach())
        if prev is None or prev[0]!=step-1 or prev[1].shape!=d.shape or (step>=5 and len(prev)<3):
            return v
        cosine = F.cosine_similarity(d,prev[1],dim=-1)
        if step < 5:
            self.previous = (step,d.detach(),cosine>=.75)
            return v
        gate = (cosine>=.75) & prev[2]
        self.previous = (step,d.detach(),gate)
        change = bounded(d)*gate.unsqueeze(-1)
        log.info("[PhaseDrift] %s step=%d phases=%d x0_rms=%.5f",self.mode,step,
                 int(gate.sum()),float(change.square().mean().sqrt()))
        # First two new video steps untouched, then fade in over five steps.
        idx = torch.arange(clean.shape[2], device=x.device)
        ramp = ((idx-1)/5).clamp(0,1)
        shift = change[:,(idx+2)%5].transpose(1,2)*ramp
        result = v.clone()
        result[:,:,12:] = (v[:,:,12:].float()+shift[...,None,None]/sigma).to(v)
        return result
