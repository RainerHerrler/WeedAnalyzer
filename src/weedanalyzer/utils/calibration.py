"""Temperature scaling on dedicated calibration split, never on test."""
import torch
from torch.nn import functional as F


def fit_temperature(logits, targets):
    valid = targets != 255
    logits, targets = logits[valid].detach().float(), targets[valid].detach().long()
    if not len(targets):
        raise ValueError('No calibration labels')
    log_t = torch.zeros((), requires_grad=True, device=logits.device)
    opt = torch.optim.LBFGS([log_t], lr=.1, max_iter=50)
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits/log_t.exp().clamp(.05, 20), targets)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp().clamp(.05, 20).detach())


def coverage(mask, roi, weights=None):
    """Image-plane coverage unless positive pixel-area map supplied."""
    import numpy as np
    mask, roi = np.asarray(mask), np.asarray(roi, dtype=bool)
    if mask.shape != roi.shape:
        raise ValueError('ROI/mask dimensions differ')
    if weights is None:
        weights = np.ones(mask.shape, float)
    weights = np.asarray(weights, float)
    if weights.shape != mask.shape or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Invalid pixel-area weights')
    if (mask[roi] == 255).any():
        raise ValueError('Unknown pixels inside ROI; define a fully annotated measurement ROI')
    denominator = weights[roi].sum()
    if denominator <= 0:
        raise ValueError('Empty valid ground area')
    return float(100*weights[roi & (mask == 1)].sum()/denominator)
