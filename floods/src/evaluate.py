import torch
import numpy as np
from tqdm import tqdm
from src.data.dataset import build_dataloaders
from src.models.flood_net import CloudMaskedFloodNet

def calculate_metrics(pred, target):
    """
    pred, target: (B, H, W) binary tensor {0, 1}
    Returns: intersection, union, target_true_count (for recall), pred_true_count (for precision)
    """
    # TP, FP, FN 계산
    tp = (pred * target).sum().item()
    fp = (pred * (1 - target)).sum().item()
    fn = ((1 - pred) * target).sum().item()
    
    intersection = tp
    union = tp + fp + fn
    
    return intersection, union, tp, (tp + fp), (tp + fn)

def evaluate(
    checkpoint_path="best_model.pth",
    data_dir="data/Dataset_Structured",
    split_dir="data/Dataset_Structured/splits",
    device="cuda"
):
    # 1. Test Dataloader 준비
    _, _, test_loader = build_dataloaders(
        data_dir=data_dir, 
        split_dir=split_dir, 
        batch_size=1  # 평가는 한 장씩 정확하게
    )
    
    # 2. 모델 로드
    model = CloudMaskedFloodNet(freeze_prithvi=True).to(device)
    model.load_state_dict(torch.load(checkpoint_path))
    model.eval()
    print(f"✅ Loaded model from {checkpoint_path}")

    total_inter = 0
    total_union = 0
    
    print("🚀 Starting Evaluation on Test Set...")
    
    with torch.no_grad():
        for batch in tqdm(test_loader):
            frames = batch["frames"].to(device)
            cloud = batch["cloud_mask"].to(device)
            gt = batch["gt_label"].to(device)

            # Forward
            logits, valid_chips = model(frames, cloud)
            
            # 유효한 칩만 평가 (Test셋은 HandLabeled라 대부분 유효하겠지만 안전장치)
            if valid_chips.sum() == 0:
                continue

            # Probability & Thresholding
            probs = torch.sigmoid(logits).squeeze(1) # (B, H, W)
            preds = (probs > 0.5).float()
            
            # GT에서 -1 (NoData/Cloud) 제외하고 평가
            valid_mask = (gt != -1)
            
            # 마스킹 적용 (유효한 픽셀만 남김)
            preds_masked = preds[valid_mask]
            gt_masked = gt[valid_mask]
            
            if len(gt_masked) > 0:
                inter, union, tp, pred_pos, real_pos = calculate_metrics(preds_masked, gt_masked)
                total_inter += inter
                total_union += union

    # 최종 Metric 계산
    iou = total_inter / (total_union + 1e-6)
    print(f"\n📊 [Final Test Result]")
    print(f"   - IoU (Intersection over Union): {iou:.4f}")
    print(f"   - Accuracy logic check needed based on class imbalance") 

if __name__ == "__main__":
    evaluate()