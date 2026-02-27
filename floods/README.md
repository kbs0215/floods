# CloudMaskedFloodNet

> **구름 마스킹 기반 위성 영상 홍수 탐지 딥러닝 모델**  
> Cloud-Aware Flood Segmentation using Prithvi-EO-2.0 Foundation Model with SAR-Optical Temporal Fusion

---

## 프로젝트 개요

CloudMaskedFloodNet은 **구름에 가려진 위성 영상에서도 홍수 지역을 정확하게 탐지**하기 위해 설계된 딥러닝 모델이다. NASA의 Prithvi-EO-2.0 지구 관측 파운데이션 모델을 백본으로 활용하며, 패치 단위 구름 마스킹과 시간 차분 학습(Temporal Difference Learning)을 결합하여 기존 CNN 기반 접근법 대비 크게 향상된 성능을 달성한다.

재해 발생 시 위성 영상은 구름으로 인해 지표면 관측이 어려운 경우가 빈번하다. 본 모델은 이러한 현실적 한계를 극복하기 위해, 구름이 있는 패치를 학습 가능한 마스크 토큰으로 대체하고, 홍수 전후 다중 시점 영상의 시간적 변화를 명시적으로 모델링한다.

### 핵심 기여

- **패치 단위 구름 마스킹**: Flood 영상(SCL 기반)과 Pre-event 영상(Blue band 기반)에 대해 각각 다른 전략의 구름 마스킹 적용
- **Prithvi-EO-2.0 파운데이션 모델 활용**: 사전 학습된 ViT 백본을 동결(freeze)하고 마지막 2개 블록만 파인튜닝하여 효율적으로 학습
- **Temporal Difference Head**: Pre-event 평균과 Flood 시점의 피처 차이를 명시적으로 학습하여 변화 탐지 성능 강화
- **TOA → BOA 방사 보정**: Flood 영상(TOA)을 Pre-event(BOA) 기준으로 밴드별 선형 변환하여 대기 효과 보정

---

## 모델 아키텍처

```
입력: Pre-event 3장 + Flood 1장 (각 6밴드, 224×224)
        │
        ▼
┌─────────────────────────┐
│   CloudPatchMasker      │  ← 패치 단위 구름 마스킹 (learnable mask token)
│   - Pre: Blue band 기반 │
│   - Flood: SCL mask 기반│
└────────┬────────────────┘
         │  (B, 6, 4, 224, 224)
         ▼
┌─────────────────────────┐
│   PrithviEncoder        │  ← Prithvi-EO-2.0 ViT 백본 (동결 + 마지막 2블록 학습)
│   prithvi_eo_v2_300_tl  │
└────────┬────────────────┘
         │  (B, 4, 1024, 14, 14)
         ▼
┌─────────────────────────┐
│  TemporalDifferenceHead │  ← F_diff = refine(F_flood − mean(F_pre))
└────────┬────────────────┘
         │  F_flood (B, 1024, 14, 14)
         │  F_diff  (B, 1024, 14, 14)
         ▼
┌─────────────────────────┐
│     FloodDecoder        │  ← Conv Transpose 기반 4단계 업샘플링
│   (1024 → 256 → 128     │
│    → 64 → 32 → 1)       │
└────────┬────────────────┘
         │  (B, 1, 224, 224)
         ▼
      홍수 세그멘테이션 맵
```

---

## 프로젝트 구조

```
floods/
├── configs/                  # 설정 파일
├── data/
│   └── data.md               # 데이터 설명 (Sen1Floods11, GEE)
├── notebooks/
│   └── figure/
│       ├── 01_pakistan_flood_visualization_fixed.ipynb     # Pakistan 2022 홍수 시각화
│       ├── 02_baseline_cnn_train_eval.ipynb                # Baseline CNN 학습/평가
│       └── 03_comparison_and_features_fixed.ipynb          # 모델 비교 및 Feature 분석
├── src/
│   ├── __init__.py
│   ├── data/
│   │   └── dataset.py        # FloodDataset, DataLoader 구성
│   ├── models/
│   │   ├── cloud_masker.py   # CloudPatchMasker (패치 단위 구름 마스킹)
│   │   ├── prithvi_encoder.py# PrithviEncoder (Prithvi-EO-2.0 백본)
│   │   ├── temporal_diff.py  # TemporalDifferenceHead (시간 차분)
│   │   ├── decoder.py        # FloodDecoder (업샘플링 디코더)
│   │   └── flood_net.py      # CloudMaskedFloodNet (전체 모델)
│   ├── loss.py               # Masked BCE Loss
│   ├── train.py              # 학습 스크립트
│   ├── evaluate.py           # 평가 스크립트
│   └── outputs/              # 학습 결과 저장
└── README.md
```

---

## 데이터셋

**Sen1Floods11** 데이터셋과 **Google Earth Engine (GEE)** 기반 Sentinel-2 영상을 사용한다.

| 항목 | 내용 |
|------|------|
| 입력 밴드 | Sentinel-2 6밴드 (Blue, Green, Red, NIR, SWIR1, SWIR2) |
| 시간 구성 | Pre-event 3장 + Flood 1장 = 총 4 프레임 |
| 이미지 크기 | 224 × 224 pixels |
| GT 라벨 | -1 (NoData/Cloud), 0 (비홍수), 1 (홍수) |
| 학습 라벨 | WeaklyLabeled S2IndexLabelWeak (학습용) + HandLabeled (테스트용) |

### 데이터 전처리 특징

- **Pre-event 복제(Replication)**: Pre-event 이미지가 부족할 경우 기존 이미지를 반복 복제하여 3장을 맞춤
- **TOA → BOA 보정**: Flood 영상의 TOA 반사율을 Pre-event BOA 기준으로 밴드별 선형 변환
- **구름 필터링**: 학습 시 구름 비율이 25%를 초과하는 칩은 제외, 테스트 시에는 어려운 케이스를 포함하기 위해 필터링 해제
- **정규화**: Prithvi-EO-2.0 기준 밴드별 Mean/Std 정규화 적용

---

## 모듈별 상세 설명

### CloudPatchMasker (`src/models/cloud_masker.py`)

16×16 패치 단위로 구름 마스킹을 수행한다. 구름으로 판별된 패치는 학습 가능한 마스크 토큰(`nn.Parameter`)으로 대체되어, 모델이 구름 영역의 정보 부재를 인지하고 주변 문맥으로부터 보완 학습할 수 있도록 한다.

- **Flood 프레임**: 외부 SCL(Scene Classification Layer) 기반 cloud mask 사용
- **Pre-event 프레임**: Blue band 밝기 임계값(0.25) 초과 시 구름으로 자동 판별
- **유효성 판별**: 어떤 프레임이든 마스킹 비율이 25%를 초과하면 해당 칩을 invalid로 처리

### PrithviEncoder (`src/models/prithvi_encoder.py`)

NASA의 Prithvi-EO-2.0 (300M 파라미터) ViT 모델을 인코더로 사용한다. TerraTorch 레지스트리를 통해 사전 학습 가중치를 로드하며, 대부분의 파라미터를 동결하고 마지막 2개 Transformer 블록만 파인튜닝한다.

- 입력: `(B, 6, 4, 224, 224)` → 출력: `(B, 4, 1024, 14, 14)`
- 1개의 메타 토큰을 제거하고 784개의 패치 토큰을 4 프레임 × 14×14 공간 구조로 재배열

### TemporalDifferenceHead (`src/models/temporal_diff.py`)

Pre-event 3장의 평균 피처와 Flood 피처의 차이를 계산하고, 3×3 Conv + BN + ReLU로 정제하여 시간적 변화 정보를 추출한다.

```
F_diff = refine(F_flood − mean(F_pre[:3]))
```

### FloodDecoder (`src/models/decoder.py`)

F_flood와 F_diff를 concat 후 1×1 Conv로 융합하고, 4단계 ConvTranspose 업샘플링(14×14 → 224×224)을 수행하여 최종 홍수 세그멘테이션 맵을 출력한다.

### Masked BCE Loss (`src/loss.py`)

GT 라벨에서 NoData/Cloud(-1)인 픽셀을 제외하고 유효한 영역에 대해서만 Binary Cross-Entropy Loss를 계산한다.

---

## 학습 및 평가

### 학습

```bash
python -m src.train \
    --data_dir data/Dataset_Structured \
    --split_dir data/Dataset_Structured/splits \
    --epochs 100 \
    --batch_size 16 \
    --lr 3e-4 \
    --device cuda
```

- **Optimizer**: AdamW (weight_decay=1e-4)
- **Scheduler**: CosineAnnealingLR
- **평가 지표**: Water IoU (valid 픽셀 기준)
- **모델 저장**: Validation IoU 기준 best model 자동 저장
- **로깅**: TensorBoard (`runs/flood_experiment`)

### 평가

```bash
python -m src.evaluate \
    --checkpoint_path best_flood_model.pth \
    --data_dir data/Dataset_Structured \
    --split_dir data/Dataset_Structured/splits
```

테스트 시에는 구름 필터링을 해제하여 구름이 낀 어려운 케이스를 포함한 전체 테스트셋에 대해 평가를 수행한다.

---

## 노트북 가이드

| 노트북 | 내용 |
|--------|------|
| `01_pakistan_flood_visualization` | Pakistan 2022 대홍수 Sentinel-2 영상 GEE 다운로드 및 3시점 True Color 시각화 |
| `02_baseline_cnn_train_eval` | Baseline CNN 모델 학습 및 평가 (비교 실험용) |
| `03_comparison_and_features` | CloudMaskedFloodNet vs Baseline CNN 정량/정성 비교, F_flood/F_diff PCA 시각화 |

---

## 의존성

```
torch
numpy
rasterio
terratorch          # Prithvi-EO-2.0 모델 로드
tensorboard
tqdm
earthengine-api     # GEE 데이터 다운로드 (노트북용)
matplotlib          # 시각화 (노트북용)
```

---

## 참고 문헌

- **Prithvi-EO-2.0**: NASA/IBM Geospatial Foundation Model for Earth Observation
- **Sen1Floods11**: Bonafilia et al., "Sen1Floods11: A Georeferenced Dataset to Train and Test Deep Learning Flood Algorithms for Sentinel-1"
- **TerraTorch**: IBM/NASA TerraTorch Framework for Geospatial Foundation Models
