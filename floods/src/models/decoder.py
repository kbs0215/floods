# decoder.py — 원본 그대로 써야 함

import torch
import torch.nn as nn

class FloodDecoder(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()

        self.fuse = nn.Sequential(
            nn.Conv2d(dim*2, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

        self.up1 = self._up(dim, 256)
        self.up2 = self._up(256, 128)
        self.up3 = self._up(128, 64)
        self.up4 = self._up(64, 32)

        self.head = nn.Conv2d(32, 1, 1)

    def _up(self, cin, cout):
        return nn.Sequential(
            nn.ConvTranspose2d(cin, cout, 2, stride=2),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, f_flood, f_diff):
        x = self.fuse(torch.cat([f_flood, f_diff], dim=1))
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        return self.head(x)