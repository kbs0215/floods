# prithvi_encoder.py

import torch.nn as nn
from terratorch.registry import BACKBONE_REGISTRY

class PrithviEncoder(nn.Module):
    def __init__(self, freeze_backbone=True):
        super().__init__()
        from terratorch.registry import BACKBONE_REGISTRY
        self.backbone = BACKBONE_REGISTRY.build(
            'prithvi_eo_v2_300_tl',
            pretrained=True,
            num_frames=4,
            in_chans=6,
            img_size=224
        )

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        
            # 마지막 2개 block만 열기 (mask_token gradient 전파용)
            for block in self.backbone.blocks[-2:]:
                for p in block.parameters():
                    p.requires_grad = True

    def forward(self, x):
        out = self.backbone.forward_features(x)
    
        # If multi-scale list, take the first level
        if isinstance(out, (list, tuple)):
            out = out[0]  # shape (B, N, C)
    
        B, N, C = out.shape
        T = 4
        num_patches = 14 * 14  # 196
    
        # TL version returns: 1 meta token + 784 patch tokens = 785
        # → So drop the first token
        patch_tokens = out[:, 1:, :]   # (B,784,C)
    
        # reshape into T frames
        patch_tokens = patch_tokens.reshape(B, T, num_patches, C)   # (B,4,196,C)
        patch_tokens = patch_tokens.reshape(B, T, 14, 14, C)        # (B,4,14,14,C)
    
        # reorder dims for Conv2d
        patch_tokens = patch_tokens.permute(0, 1, 4, 2, 3)          # (B,4,C,14,14)
    
        return patch_tokens




