# temporal_diff.py

import torch.nn as nn

class TemporalDifferenceHead(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, F):
        """
        F: (B,4,C,h,w)
        """
        F_pre_avg = F[:, :3].mean(dim=1)
        F_flood = F[:, 3]
        F_diff = self.refine(F_flood - F_pre_avg)
        return F_diff, F_flood
