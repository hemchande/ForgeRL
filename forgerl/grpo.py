"""Token-aligned clipped group-relative policy loss; no rollout generation here."""
import math

def advantages(rewards):
    if len(rewards)<2 or any(not math.isfinite(r) for r in rewards): raise ValueError("invalid reward group")
    mean=sum(rewards)/len(rewards)
    std=math.sqrt(sum((r-mean)**2 for r in rewards)/len(rewards))
    return [(r-mean)/(std+1e-8) for r in rewards]

def loss(logp,old_logp,ref_logp,mask,adv,epsilon=.2,beta=.01):
    import torch
    if logp.shape!=old_logp.shape or logp.shape!=ref_logp.shape or logp.shape!=mask.shape or adv.shape!=(logp.shape[0],):
        raise ValueError("unaligned token tensors")
    if not torch.all(mask.sum(-1)>0): raise ValueError("empty action mask")
    # Mask before exponentiation to avoid invalid padded values.
    delta=torch.where(mask.bool(),logp-old_logp.detach(),0.)
    ratio=delta.exp()
    a=adv.detach()[:,None]
    surrogate=torch.minimum(ratio*a,ratio.clamp(1-epsilon,1+epsilon)*a)
    d=torch.where(mask.bool(),ref_logp.detach()-logp,0.)
    kl=d.exp()-d-1
    return (((-surrogate+beta*kl)*mask).sum(-1)/mask.sum(-1)).mean()
