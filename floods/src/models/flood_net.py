# flood_net.py

import torch.nn as nn
from .cloud_masker import CloudPatchMasker
from .prithvi_encoder import PrithviEncoder
from .temporal_diff import TemporalDifferenceHead
from .decoder import FloodDecoder

class CloudMaskedFloodNet(nn.Module):
    def __init__(self, freeze_prithvi=True):
        super().__init__()
        self.masker = CloudPatchMasker(
            patch_size=16,
            cloud_threshold=0.05,
            chip_mask_limit=0.25
        )
        self.encoder = PrithviEncoder(freeze_backbone=freeze_prithvi)
        self.temp = TemporalDifferenceHead(dim=1024)
        self.decoder = FloodDecoder(dim=1024)

    def forward(self, frames, cloud_mask):
        # frames: (B,4,6,224,224)
        masked_frames, patch_mask, valid = self.masker(frames, cloud_mask)
    
        # → (B,6,4,224,224)
        masked_frames = masked_frames.permute(0,2,1,3,4)
    
        F = self.encoder(masked_frames)
        F_diff, F_flood = self.temp(F)
        logits = self.decoder(F_flood, F_diff)
        return logits, valid


