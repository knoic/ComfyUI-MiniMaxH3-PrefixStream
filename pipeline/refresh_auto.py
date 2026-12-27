"""Per-sampling-run H3 refresh. Sigma intervals, not model calls, own the budget."""
import logging
import math
from contextvars import ContextVar

import torch
import torch.nn.functional as F

from .refresh_drift import PhaseDrift, bounded

log = logging.getLogger("minimax_prefix_stream")


def sigma_plan(sigmas):
    """Return (refresh start, per-step gains) or None for an unsafe grid."""
    s = sigmas.detach().double().cpu().tolist()
    if (len(s) < 3 or not all(math.isfinite(x) for x in s)
            or not 0 <= s[-1] < s[0] <= 1.001
            or any(a <= b for a, b in zip(s, s[1:]))):
        return None
    n = len(s)-1
    span = s[0]-s[-1]
    # Keep the native opening until the sampler has actually moved.
    start = next((i for i in range(1,n) if s[0]-s[i] >= .015*span), n)
    weights = [0.0]*n
    # A short schedule needs only two preceding observations. Never change
    # the final prediction or divide by a near-zero sigma.
    for i in range(2,n-1):
        if s[i] >= .06 and (s[i] <= .86 or s[i+1] < .71 or i == n-2):
            weights[i] = (s[i]-s[i+1])/s[i]
    # At most two full corrections per run. Preserve the two measured DMAD
    # updates when only two eligible intervals exist.
    if sum(w>0 for w in weights)<=2:
        weights = [float(w>0) for w in weights]
    else:
        budget = sum(weights)
        weights = [min(1.,2*w/budget) for w in weights]
    return start, weights


class Run:
    def __init__(self, sigmas, solver, drift):
        self.grid = sigmas.detach().double().cpu().tolist()
        self.start, self.weights = sigma_plan(sigmas)
        self.correct = solver == "sample_euler" and any(self.weights)
        self.drift = drift
        self.last = -1
        self.prev = None
        self.warned = False
        log.info("[Refresh Auto] solver=%s intervals=%d start=%d drift=%s budget=%.3f",
                 solver,len(self.weights),self.start+1,self.correct and drift is not None,
                 sum(self.weights) if self.correct else 0.)

    def observe(self, i, sigma, video, velocity, prefix):
        # A repeated or off-grid evaluation is not a new Euler step.
        if not self.correct:
            return velocity
        if i != self.last+1 or abs(self.grid[i]-sigma)>1e-4:
            self.correct = False
            log.warning("[Refresh Auto] Extra/off-grid call; using history only")
            return velocity
        self.last = i
        if i == len(self.weights)-1:
            return velocity
        vel = velocity[:,:,prefix:].float()
        x0 = video[:,:,prefix:].float()-sigma*vel
        d = self.drift.delta(x0,prefix%5)
        # Small pooled x0 keeps the trajectory check independent of resolution.
        coarse = F.adaptive_avg_pool3d(x0,(3,4,4))
        prev = self.prev
        stable = torch.zeros_like(d[...,0],dtype=torch.bool)
        if prev is not None and prev[0].shape == d.shape:
            # Each sample must pass independently. Batch changes restart observation.
            diff = (coarse-prev[1]).square().flatten(1).mean(1)
            relative = diff/coarse.square().flatten(1).mean(1).clamp_min(1e-6)
            stable = (F.cosine_similarity(d,prev[0],dim=-1)>=.75) & (relative[:,None]<.25)
        else:
            prev = None
        self.prev = (d.detach(),coarse.detach(),stable)
        gain = self.weights[i]
        if not gain or prev is None:
            return velocity
        gate = stable & prev[2] & torch.isfinite(d).all(-1)
        change = torch.where(gate[...,None],bounded(d)*gain,0.)
        idx = torch.arange(vel.shape[2], device=vel.device)
        shift = change[:,(idx+prefix)%5].transpose(1,2)*((idx-1)/5).clamp(0,1)
        log.info("[Refresh Auto] step=%d sigma=%.5f gain=%.3f phases=%d",i+1,sigma,gain,int(gate.sum()))
        result = velocity.clone()
        result[:,:,prefix:] = (vel+shift[...,None,None]/sigma).to(velocity)
        return result


def make_auto(root, window, prefix, total, mode, first, last, gap, full_middle):
    from .refresh_v2 import gap_layout
    state = ContextVar("h3_refresh_run",default=None)
    span = window.shape[2]-2
    drift = PhaseDrift(root,mode) if mode in ("A","B","C") else None

    def outer(executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
        import comfy.utils
        from .two_pass import is_final_sigma_grid
        shapes = kwargs.get("latent_shapes")
        solver = getattr(getattr(sampler,"sampler_function",None),"__name__","unknown")
        if (not shapes or len(shapes)!=2 or len(shapes[0])!=5 or shapes[0][2]!=total
                or tuple(shapes[0][3:])!=tuple(window.shape[3:])
                or sigmas.ndim!=1 or sigma_plan(sigmas) is None):
            log.warning("[Refresh Auto] Unsupported AV layout or sigma grid, bypassing")
            return executor(noise,latent_image,sampler,sigmas,*args,**kwargs)
        run = Run(sigmas,solver,drift)
        if drift and mode in ("B","C") and not run.correct:
            log.warning("[Refresh Auto] No verified single-stage Euler trajectory; prediction correction disabled")
        ends_clean = is_final_sigma_grid(sigmas)
        original = comfy.utils.unpack_latents(latent_image,shapes)[0][:,:,:prefix].clone() if ends_clean else None
        token = state.set(run)
        try:
            out = executor(noise,latent_image,sampler,sigmas,*args,**kwargs)
        finally:
            state.reset(token)
        if run.warned or not ends_clean or original is None:
            return out
        parts = list(comfy.utils.unpack_latents(out,shapes))
        parts[0] = parts[0].clone()
        parts[0][:,:,:prefix] = original.to(parts[0])
        return comfy.utils.pack_latents(parts)[0]

    def diffusion(executor,x,timestep,context,transformer_options,minimax_payload=None,denoise_mask=None,**kw):
        run = state.get()
        if run and not run.warned and (
                not isinstance(x,(list,tuple)) or x[0].shape[2]!=total or denoise_mask is None
                or not bool((denoise_mask[:,:,:prefix]==0).all() & (denoise_mask[:,:,prefix:]==1).all())):
            run.warned = True
            log.warning("[Refresh Auto] Nonstandard or non-frozen mask; bypassing")
        if not run or run.warned:
            return executor(x,timestep,context,transformer_options,minimax_payload=minimax_payload,
                            denoise_mask=denoise_mask,**kw)
        sigma = float(timestep.flatten()[0])/1000
        n = len(run.weights)
        i = min(range(n),key=lambda j:abs(run.grid[j]-sigma))
        if mode=="A":
            x = [drift.history(x[0],prefix-2),*x[1:]]
        elif mode!="B" and max(first-1,run.start)<=i<(last or n):
            count = span+2 if full_middle and run.weights[i]>0 else span
            video = x[0].clone()
            video[:,:,:count] = window[:,:,:count].to(video)
            x = [video,*x[1:]]
            if gap:
                payload = dict(minimax_payload or {})
                layout = payload.get("layout")
                if layout is None:
                    from comfy.ldm.minimax.model import PackedLayout
                    layout = PackedLayout(context.shape[1],*video.shape[2:],x[1].shape[-1],
                                          keyframes=payload.get("keyframes"),refs=payload.get("refs"))
                payload["layout"] = gap_layout(layout,gap,span)
                minimax_payload = payload
        out = executor(x,timestep,context,transformer_options,minimax_payload=minimax_payload,
                       denoise_mask=denoise_mask,**kw)
        if drift and mode in ("B","C"):
            out = [run.observe(i,sigma,x[0],out[0],prefix),*out[1:]]
        return out
    return diffusion,outer
