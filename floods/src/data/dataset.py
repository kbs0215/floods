"""
dataset.py (Modified)
=====================
수정 사항:
1. Pre-event 이미지가 1장이라도 있으면 복사(Replication)해서 n_pre 개수를 맞춤.
   -> '누락(Missing)' 데이터 대폭 감소
2. Test 모드에서는 구름 필터링(Chip filtering)을 강제로 해제하여 어려운 케이스 포함.
\
"""

import os
import random
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset, DataLoader


class FloodDataset(Dataset):
    """
    frames: (4, 6, H, W)
    cloud_mask: (1, H, W)
    gt_label: (H, W)
    """
# Prithvi-EO-2.0 기준으로 교체
    BAND_MEAN = np.array([1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0], dtype=np.float32)
    BAND_STD  = np.array([2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0], dtype=np.float32)

    def __init__(
        self,
        data_dir: str,
        chip_names: list[str],
        mode: str,    # "train" or "test"
        img_size: int = 224,
        n_pre: int = 3,
        cloud_threshold: float = 0.05,
        chip_mask_limit: float = 0.25,
        patch_size: int = 16,
        augment: bool = False,
        normalize: bool = True,
        filter_chips: bool = True,
    ):
        super().__init__()
        assert mode in ["train", "test"]
        self.mode = mode

        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.n_pre = n_pre
        self.cloud_threshold = cloud_threshold
        self.chip_mask_limit = chip_mask_limit
        self.patch_size = patch_size
        self.augment = augment
        self.normalize = normalize

        # Train only cloud mask root
        self.index_label_root = Path(
            "/home/beomsik/data_2_intern_students/beomsik/"
            "floods/data/v1.1/data/flood_events/WeaklyLabeled/S2IndexLabelWeak"
        )

        # -------------------------------
        # Chip filtering Logic
        # -------------------------------
        self.chips = []
        skipped_missing = 0
        skipped_cloud = 0

        # Test 모드일 때는 구름 필터링 끄기 (어려운 케이스 평가 목적)
        if self.mode == "test":
            filter_chips = False

        for name in chip_names:
            chip_dir = self.data_dir / name
            
            # 1. 필수 파일 경로 확인
            gt_path = chip_dir / "gt.tif"
            flood_path = chip_dir / "optical" / "flood_t0.tif"
            optical_dir = chip_dir / "optical"

            # GT나 Flood 이미지가 없으면 진짜 누락 -> Skip
            if not gt_path.exists() or not flood_path.exists():
                skipped_missing += 1
                continue

            # 2. Pre-event 파일 유연하게 찾기
            available_pres = sorted(list(optical_dir.glob("pre_*.tif")))

            # 하나도 없으면 진짜 누락 -> Skip
            if len(available_pres) == 0:
                skipped_missing += 1
                continue

            # 3. Replication (개수 채우기)
            final_pre_paths = []
            curr_idx = 0
            while len(final_pre_paths) < self.n_pre:
                final_pre_paths.append(available_pres[curr_idx])
                curr_idx = (curr_idx + 1) % len(available_pres)
            
            final_pre_paths.sort()

            # 4. Train 모드 필수 체크 (S2IndexLabelWeak)
            if self.mode == "train":
                idx_path = self.index_label_root / f"{name}_S2IndexLabelWeak.tif"
                if not idx_path.exists():
                    skipped_missing += 1
                    continue

            # 5. 구름 필터링 (filter_chips=True 일 때만)
            if filter_chips:
                cloud_ratio = self._compute_cloud_ratio(name)
                if cloud_ratio > chip_mask_limit:
                    skipped_cloud += 1
                    continue

            # 최종 리스트에 추가
            self.chips.append({
                "name": name,
                "gt_path": str(gt_path),
                "flood_path": str(flood_path),
                "pre_paths": [str(p) for p in final_pre_paths],
            })

        print(f"[FloodDataset/{self.mode}] 유효 chip: {len(self.chips)} "
              f"(누락 {skipped_missing}, cloud 제외 {skipped_cloud}, 전체 {len(chip_names)})")


    # -------------------------------
    # Cloud ratio
    # -------------------------------
    def _compute_cloud_ratio(self, chip_name: str) -> float:
        if self.mode == "train":
            idx_path = self.index_label_root / f"{chip_name}_S2IndexLabelWeak.tif"
            if not idx_path.exists():
                return 0.0
            with rasterio.open(idx_path) as src:
                arr = src.read(1)
            return float((arr == -1).mean())

        else:
            gt_path = self.data_dir / chip_name / "gt.tif"
            with rasterio.open(gt_path) as src:
                gt = src.read(1)
            return float((gt == -1).mean())


    # -------------------------------
    # __getitem__
    # -------------------------------
    def __len__(self):
        return len(self.chips)

    def __getitem__(self, idx):
        chip = self.chips[idx]

        flood = self._load_tif(chip["flood_path"])
        pres = [self._load_tif(p) for p in chip["pre_paths"]]

        with rasterio.open(chip["gt_path"]) as src:
            gt_label = src.read(1).astype(np.float32)

        flood = self._resize(flood)
        pres = [self._resize(p) for p in pres]
        gt_label = self._resize_label(gt_label)

        # ---------------------
        # TOA → BOA 매칭
        # flood(TOA 1장)를 pre(BOA 3장) 기준으로 보정
        # pre는 이미 BOA이므로 그대로 유지
        # ---------------------
        boa_reference = pres[0]  # BOA 중 첫 번째를 reference로 사용
        flood = self._match_toa_to_boa(flood, boa_reference)

        # ---------------------
        # Cloud mask
        # ---------------------
        if self.mode == "train":
            idx_path = self.index_label_root / f"{chip['name']}_S2IndexLabelWeak.tif"
            idx_label = self._load_tif(str(idx_path))[0]
            idx_label = self._resize_label(idx_label)
            cloud_mask = (idx_label == -1).astype(np.float32)
        else:
            cloud_mask = (gt_label == -1).astype(np.float32)

        frames = np.stack(pres + [flood], axis=0)

        if self.normalize:
            mean = self.BAND_MEAN.reshape(1, 6, 1, 1)
            std = self.BAND_STD.reshape(1, 6, 1, 1)
            frames = (frames - mean) / (std + 1e-6)

        if self.augment:
            frames, gt_label, cloud_mask = self._augment(frames, gt_label, cloud_mask)

        return {
            "frames": torch.from_numpy(frames.copy()).float(),
            "cloud_mask": torch.from_numpy(cloud_mask.copy()).float().unsqueeze(0),
            "gt_label": torch.from_numpy(gt_label.copy()).float(),
            "chip_name": chip["name"],
        }


    # -------------------------------
    # I/O utils
    # -------------------------------
    def _load_tif(self, path: str) -> np.ndarray:
        with rasterio.open(path) as src:
            return src.read().astype(np.float32)

    def _resize(self, arr):
        C, H, W = arr.shape
        if H == self.img_size:
            return arr
        t = torch.from_numpy(arr).unsqueeze(0)
        out = torch.nn.functional.interpolate(
            t, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
        )
        return out.squeeze(0).numpy()

    def _resize_label(self, lab):
        H, W = lab.shape
        if H == self.img_size:
            return lab
        t = torch.from_numpy(lab).unsqueeze(0).unsqueeze(0)
        out = torch.nn.functional.interpolate(
            t, size=(self.img_size, self.img_size), mode="nearest"
        )
        return out.squeeze().numpy()

    def _match_toa_to_boa(self, toa_source, boa_reference):
        """
        TOA flood 이미지를 BOA pre-event 기준으로 보정.
        TOA는 대기 산란 때문에 특히 Blue/Green 밴드가 높으므로
        밴드별로 선형 변환하여 BOA 분포에 맞춤.

        Args:
            toa_source:    (C, H, W) TOA 이미지 (flood)
            boa_reference: (C, H, W) BOA 이미지 (pre-event 중 1장)
        Returns:
            (C, H, W) BOA 스케일로 보정된 이미지
        """
        src_valid = np.any(toa_source != 0, axis=0)      # (H, W)
        ref_valid = np.any(boa_reference != 0, axis=0)    # (H, W)

        # 유효 픽셀이 너무 적으면 보정 불가 → 원본 반환
        if src_valid.sum() < 100 or ref_valid.sum() < 100:
            return toa_source.copy()

        # TOA 구름이 더 밝게 나타남 → 상위 10% 제거 (공격적)
        # BOA는 상위 5% 제거
        src_blue = toa_source[0]
        ref_blue = boa_reference[0]

        src_p90 = np.percentile(src_blue[src_valid], 90)
        ref_p95 = np.percentile(ref_blue[ref_valid], 95)

        src_clean = src_valid & (src_blue < src_p90)
        ref_clean = ref_valid & (ref_blue < ref_p95)

        # clean 픽셀이 너무 적으면 valid 전체로 fallback
        if src_clean.sum() < 100:
            src_clean = src_valid
        if ref_clean.sum() < 100:
            ref_clean = ref_valid

        matched = toa_source.copy()
        for c in range(toa_source.shape[0]):
            src_mean = toa_source[c][src_clean].mean()
            src_std  = toa_source[c][src_clean].std() + 1e-6
            ref_mean = boa_reference[c][ref_clean].mean()
            ref_std  = boa_reference[c][ref_clean].std() + 1e-6

            # 선형 변환: TOA 분포 → BOA 분포
            matched[c][src_valid] = (
                (toa_source[c][src_valid] - src_mean) * (ref_std / src_std) + ref_mean
            )

            # BOA 범위로 클리핑 (음수 방지 + 상한)
            matched[c][src_valid] = np.clip(matched[c][src_valid], 0, 10000)

        return matched

    def _augment(self, frames, gt, cloud):
        if random.random() > 0.5:
            frames = frames[:, :, :, ::-1]
            gt = gt[:, ::-1]
            cloud = cloud[:, ::-1]

        if random.random() > 0.5:
            frames = frames[:, :, ::-1, :]
            gt = gt[::-1, :]
            cloud = cloud[::-1, :]

        k = random.randint(0, 3)
        if k > 0:
            frames = np.rot90(frames, k, axes=(2, 3))
            gt = np.rot90(gt, k, axes=(0, 1))
            cloud = np.rot90(cloud, k, axes=(0, 1))

        return frames.copy(), gt.copy(), cloud.copy()


# -------------------------------
# DataLoader
# -------------------------------
def load_split(path: str) -> list[str]:
    with open(path, "r") as f:
        return [l.strip() for l in f if l.strip()]


def build_dataloaders(
    data_dir: str,
    split_dir: str,
    batch_size: int = 8,
    img_size: int = 224,
    num_workers: int = 4,
    val_ratio: float = 0.15,
    seed: int = 42,
):
    split_dir = Path(split_dir)
    test_names = load_split(split_dir / "test.txt")
    all_train_names = load_split(split_dir / "train.txt")

    random.seed(seed)
    random.shuffle(all_train_names)
    n_val = max(1, int(len(all_train_names) * val_ratio))
    val_names = all_train_names[:n_val]
    train_names = all_train_names[n_val:]

    train_ds = FloodDataset(data_dir, train_names, mode="train",
                            augment=True, normalize=True)
    val_ds   = FloodDataset(data_dir, val_names, mode="train",
                            augment=False, normalize=True)
    test_ds  = FloodDataset(data_dir, test_names, mode="test",
                            augment=False, normalize=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader
