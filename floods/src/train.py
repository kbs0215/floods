# train.py

# ==========================================
# 1. 환경변수 및 로깅 설정 (가장 먼저 실행)
# ==========================================
import logging
import os

# GDAL 경고 끄기
os.environ["CPL_LOG"] = "OFF"
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "YES"
os.environ["CPL_DEBUG"] = "OFF"

import rasterio

# Rasterio/GDAL 로거 레벨 조정
logging.getLogger("rasterio").setLevel(logging.CRITICAL)

# 파이썬 경고 무시
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 2. 라이브러리 임포트
# ==========================================
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

# 사용자 모듈 임포트
from src.data.dataset import build_dataloaders
from src.models.flood_net import CloudMaskedFloodNet
from src.loss import masked_loss


def calculate_water_iou(logits, gt, threshold=0.5):
    """
    logits: (N, 1, H, W) - 모델 출력 (Sigmoid 전)
    gt: (N, H, W) - 정답 라벨 (-1: NoData/Cloud, 0: 비홍수, 1: 홍수)
    """
    probs = torch.sigmoid(logits).squeeze(1)
    preds = (probs > threshold).float()
    
    # -1 (NoData/Cloud) 제외
    valid_mask = (gt != -1)
    
    preds = preds[valid_mask]
    gt = gt[valid_mask]

    intersection = ((preds == 1) & (gt == 1)).sum().item()
    union = ((preds == 1) | (gt == 1)).sum().item()

    if union == 0:
        return 0.0
    
    return intersection / union


def train(
    data_dir="data/Dataset_Structured",
    split_dir="data/Dataset_Structured/splits",
    epochs=100,
    batch_size=16,
    lr=3e-4,
    device="cuda"
):
    # -------------------------------------------------------
    # 1. Dataloaders
    # -------------------------------------------------------
    train_loader, val_loader, test_loader = build_dataloaders(
        data_dir=data_dir,
        split_dir=split_dir,
        batch_size=batch_size
    )

    # -------------------------------------------------------
    # 2. Model Setup
    # -------------------------------------------------------
    model = CloudMaskedFloodNet(freeze_prithvi=True).to(device)

    # -------------------------------------------------------
    # 3. Optimizer / Scheduler
    # -------------------------------------------------------
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_iou = 0.0
    
    writer = SummaryWriter("runs/flood_experiment")

    print(f"Training Started... (Epochs: {epochs}, Device: {device})")

    # -------------------------------------------------------
    # 4. Training Loop
    # -------------------------------------------------------
    for epoch in range(1, epochs+1):
        model.train()
        train_loss = 0
        train_iou = 0
        valid_batches = 0

        for batch in train_loader:
            frames = batch["frames"].to(device)
            cloud = batch["cloud_mask"].to(device)
            gt = batch["gt_label"].to(device)

            logits, valid_chips = model(frames, cloud)

            if valid_chips.sum() > 0:
                logits_valid = logits[valid_chips]
                gt_valid = gt[valid_chips]

                loss = masked_loss(logits_valid, gt_valid)
                batch_iou = calculate_water_iou(logits_valid, gt_valid)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                train_iou += batch_iou
                valid_batches += 1

        scheduler.step()

        train_loss = train_loss / valid_batches if valid_batches > 0 else 0
        train_iou = train_iou / valid_batches if valid_batches > 0 else 0

        # -------------------------------------------------------
        # 5. Validation Loop
        # -------------------------------------------------------
        model.eval()
        val_loss = 0
        val_iou = 0
        val_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                frames = batch["frames"].to(device)
                cloud = batch["cloud_mask"].to(device)
                gt = batch["gt_label"].to(device)

                logits, valid_chips = model(frames, cloud)

                if valid_chips.sum() > 0:
                    logits_valid = logits[valid_chips]
                    gt_valid = gt[valid_chips]

                    loss = masked_loss(logits_valid, gt_valid)
                    batch_iou = calculate_water_iou(logits_valid, gt_valid)

                    val_loss += loss.item()
                    val_iou += batch_iou
                    val_batches += 1

        val_loss = val_loss / val_batches if val_batches > 0 else 0
        val_iou = val_iou / val_batches if val_batches > 0 else 0

        # -------------------------------------------------------
        # 6. 결과 출력 및 기록
        # -------------------------------------------------------
        print(f"[{epoch}/{epochs}] Train Loss={train_loss:.4f} IoU={train_iou:.4f} | Val Loss={val_loss:.4f} IoU={val_iou:.4f}")
        
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("IoU/Train", train_iou, epoch)
        writer.add_scalar("IoU/Val", val_iou, epoch)

        # -------------------------------------------------------
        # 7. Best Model 저장 (IoU 기준)
        # -------------------------------------------------------
        if val_batches > 0 and val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), "best_flood_model.pth")
            print(f"Best IoU Updated: {val_iou:.4f} - Model Saved!")

    print(f"Training complete. Best Val IoU: {best_iou:.4f}")
    writer.close()

if __name__ == "__main__":
    train()