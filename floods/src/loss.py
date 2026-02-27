# loss.py

import torch
import torch.nn.functional as F

def masked_loss(logits, gt):
    """
    logits: (B,1,H,W)
    gt: (B,H,W)  contains {-1,0,1}
    """
    valid = (gt != -1).float()
    target = (gt == 1).float()

    bce = F.binary_cross_entropy_with_logits(
        logits.squeeze(1), target, weight=valid, reduction='sum'
    ) / (valid.sum() + 1e-6)

    return bce