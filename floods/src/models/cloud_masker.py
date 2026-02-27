import torch
import torch.nn as nn


class CloudPatchMasker(nn.Module):
    """
    모든 프레임(Pre-event + Flood)에 패치 단위 클라우드 마스킹 적용.

    - Flood Frame: 외부 cloud_mask (SCL 기반) 사용
    - Pre-event Frames: Blue band 밝기 기반으로 내부에서 cloud_mask 자동 생성

    두 경우 모두 동일한 로직:
      1. 픽셀 단위 cloud mask → 패치 단위 cloud ratio 계산
      2. cloud ratio > threshold인 패치 → learnable mask token으로 치환
      3. 전체 칩의 마스킹 비율이 chip_mask_limit를 넘으면 invalid 처리
    """

    def __init__(self, patch_size=16, cloud_threshold=0.05,
                 chip_mask_limit=0.25, blue_bright_threshold=0.25):
        """
        Args:
            patch_size: 패치 크기 (Prithvi ViT와 동일하게)
            cloud_threshold: 패치 내 구름 비율이 이 값을 넘으면 마스킹 (0.05 = 5%)
            chip_mask_limit: 칩 전체에서 마스킹된 패치 비율이 이 값을 넘으면 invalid (0.25 = 25%)
            blue_bright_threshold: Pre-event Blue band 구름 판별 임계값 (반사율 기준)
        """
        super().__init__()
        self.patch_size = patch_size
        self.cloud_threshold = cloud_threshold
        self.chip_mask_limit = chip_mask_limit
        self.blue_bright_threshold = blue_bright_threshold

        # Learnable mask token (C=6 bands)
        self.mask_token = nn.Parameter(torch.randn(1, 6, 1, 1) * 0.02)

    def _make_patch_mask(self, pixel_mask):
        """
        픽셀 단위 마스크 → 패치 단위 마스크 변환

        Args:
            pixel_mask: (B, 1, H, W) - 값이 1이면 구름
        Returns:
            patch_mask: (B, nH, nW) - 패치별 구름 여부
            cloud_ratio: (B, nH, nW) - 패치별 구름 비율
        """
        P = self.patch_size
        # (B, 1, nH, nW, P, P)
        unfolded = pixel_mask.unfold(2, P, P).unfold(3, P, P)
        cloud_ratio = unfolded.mean(dim=(-2, -1)).squeeze(1)  # (B, nH, nW)
        patch_mask = (cloud_ratio > self.cloud_threshold).float()
        return patch_mask, cloud_ratio

    def _apply_mask(self, frame, patch_mask):
        """
        패치 마스크 기반으로 프레임에 mask token 적용

        Args:
            frame: (B, C, H, W)
            patch_mask: (B, nH, nW)
        Returns:
            masked_frame: (B, C, H, W)
        """
        P = self.patch_size
        # 패치 마스크를 픽셀 해상도로 확장: (B, nH, nW) → (B, 1, H, W)
        pm_expanded = (patch_mask
                       .unsqueeze(1)
                       .repeat_interleave(P, dim=2)
                       .repeat_interleave(P, dim=3))  # (B, 1, H, W)

        mask_val = self.mask_token.expand_as(frame)
        masked_frame = frame * (1 - pm_expanded) + mask_val * pm_expanded
        return masked_frame

    def forward(self, frames, cloud_mask):
        """
        Args:
            frames: (B, T, 6, H, W) - T=4 (Pre 3장 + Flood 1장)
            cloud_mask: (B, 1, H, W) - Flood Frame의 SCL 기반 구름 마스크

        Returns:
            out: (B, T, 6, H, W) - 마스킹된 프레임들
            all_patch_masks: (B, T, nPatches) - 각 프레임별 패치 마스크
            valid_chips: (B,) - 유효한 칩 여부
        """
        B, T, C, H, W = frames.shape
        P = self.patch_size
        nH, nW = H // P, W // P

        out = frames.clone()
        all_patch_masks = []
        all_masked_ratios = []  # 각 프레임별 마스킹된 패치 비율

        # -----------------------------------------------------------
        # 1. Pre-event Frames (T=0,1,2) - Blue band 기반 자동 마스킹
        # -----------------------------------------------------------
        for t in range(T - 1):
            pre_frame = frames[:, t]  # (B, C, H, W)

            # Blue band (index 0) 기반 구름 픽셀 마스크 생성
            blue = pre_frame[:, 0:1, :, :]  # (B, 1, H, W)
            pixel_cloud = (blue > self.blue_bright_threshold).float()

            # 패치 마스크 생성 및 적용
            patch_mask, _ = self._make_patch_mask(pixel_cloud)
            out[:, t] = self._apply_mask(pre_frame, patch_mask)

            all_patch_masks.append(patch_mask.view(B, -1))
            all_masked_ratios.append(patch_mask.mean())

        # -----------------------------------------------------------
        # 2. Flood Frame (T=-1, 마지막) - 외부 cloud_mask 사용
        # -----------------------------------------------------------
        flood_frame = frames[:, -1]  # (B, C, H, W)
        flood_patch_mask, _ = self._make_patch_mask(cloud_mask)
        out[:, -1] = self._apply_mask(flood_frame, flood_patch_mask)

        all_patch_masks.append(flood_patch_mask.view(B, -1))
        all_masked_ratios.append(flood_patch_mask.mean())

        # -----------------------------------------------------------
        # 3. Valid Chip 판별 - 어떤 프레임이든 마스킹 비율이 너무 높으면 제외
        # -----------------------------------------------------------
        # 각 프레임별 마스킹 비율: (B, T)
        stacked_masks = torch.stack(all_patch_masks, dim=1)  # (B, T, nPatches)
        masked_ratio_per_frame = stacked_masks.mean(dim=2)   # (B, T)

        # 어떤 프레임이든 chip_mask_limit(25%)를 넘으면 invalid
        is_invalid = (masked_ratio_per_frame > self.chip_mask_limit).any(dim=1)  # (B,)
        valid_chips = ~is_invalid

        # all_patch_masks: (B, T, nPatches)
        all_patch_masks = stacked_masks

        return out, all_patch_masks, valid_chips