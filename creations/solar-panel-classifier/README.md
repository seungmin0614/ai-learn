# 태양광 패널 결함 자동 판독 (RGB 프로토타입 → 열화상 3모델 비교)

태양광 패널 이미지에서 정상 여부와 결함 유형을 자동으로 판독하는 딥러닝 분류 프로젝트입니다.
**1단계 RGB 프로토타입(885장, 6종)**으로 가능성을 검증한 뒤, 실무 판별력을 높이기 위해 **2단계 열화상(IR) 데이터(20,000장, 12종)**로 확장하고 **3가지 CNN 모델(`ResNet18`, `EfficientNet-B0`, `ConvNeXt-Tiny`)을 공정 비교**했습니다.

> **비주얼 리포트 보기**: [report/index.html](report/index.html)을 로컬 브라우저로 열면 3단계 흐름도, 그래프 6종, 실제 RGB/열화상 판독 사진과 클릭 확대 기능을 한 화면에서 바로 볼 수 있습니다.

---

## 1. 왜 RGB에서 열화상(IR)으로 확장했는가?

- **STEP 1 (RGB 프로토타입 — 885장, 6종)**: 일반 사진으로 외관 오염·파손(`Clean`, `Bird-drop`, `Dusty`, `Snow-Covered`, `Electrical-damage`, `Physical-Damage`)을 분류해 **Val Acc 91.01%, Macro-F1 0.9124**를 달성했습니다.
- **한계 및 확장 이유**: 885장은 실무 적용에 데이터가 적고, RGB 사진만으로는 눈에 보이지 않는 **내부 발열(Hot-Spot), 셀 이상, 바이패스 다이오드 불량**을 잡기 어렵습니다. 이에 Raptor Maps의 대규모 열화상 데이터셋(`InfraredSolarModules`, **20,000장 · 12종**)으로 확장했습니다.

---

## 2. 핵심 설계 이유

### STEP 1 · RGB 프로토타입 (`train.py`)
- **3배 불균형 보정**: 조류 배설물(학습 166장) vs 물리적 파손(학습 55장) 차이에 역빈도 가중치(**0.71 vs 2.14, 3.02배**)를 적용해 소수 클래스도 **Val F1 0.8889**를 확보했습니다.
- **소규모 데이터 대응**: ImageNet 사전학습 `ResNet18` 전이학습 + 회전·반전·밝기 증강 + Stratified 8:2 분할(Train 707 / Val 178)을 적용했습니다.

### STEP 2~3 · 열화상(IR) 3모델 공정 비교 (`train_thermal.py`)
- **57배 불균형 보정 & Macro-F1 기준**: 정상(`No-Anomaly`, 학습 8,000장)과 소수 결함(`Diode-Multi`, 학습 140장)의 극심한 불균형에 역빈도 가중치(**0.17 vs 9.52, 약 57배**)를 적용하고, Accuracy 착시를 피하기 위해 **Val Macro-F1 최고 시점**의 가중치를 저장했습니다.
- **온도 정보 보존 전처리**: 열화상은 밝기 자체가 온도 분포이므로 색·밝기를 왜곡하는 **`ColorJitter`를 완전 제외**하고, 온도값을 보존하는 상하·좌우 반전과 회전만 적용했습니다.
- **100% 동일 조건 공정 비교**: 3모델 모두 동일한 Stratified 8:2 분할(`seed=42`, Train 16,000 / Val 4,000), `Resize(224, 224)`, `AdamW(lr=1e-4)`, 15 Epoch, AMP(`torch.amp`) 조건으로 학습했습니다.
- **현장 실용성 동시 측정**: 정확도 외에 **파라미터 수(M), 체크포인트 용량(MB), GPU 장당 추론 시간(ms, 워밍업 후 측정)**을 함께 기록했습니다.

---

## 3. 열화상(IR) 3모델 비교 결과 및 목적별 추천

상세 12클래스별 Precision/Recall/F1과 Top-5 오분류 쌍은 [report/model_comparison.md](report/model_comparison.md)에서 확인할 수 있습니다.

| 모델 | Best Epoch | 학습 시간 | Best Val Acc | Best Val Macro-F1 | 파라미터(M) | 체크포인트(MB) | GPU 장당 추론(ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet18` | 13 | 145.4s (2.4m) | 76.68% | 0.6571 | 11.18M | 42.73 MB | **1.38 ms** |
| `efficientnet_b0` | 13 | 266.0s (4.4m) | 73.92% | 0.6421 | **4.02M** | **15.63 MB** | 5.11 ms |
| `convnext_tiny` | 14 | 519.7s (8.7m) | **81.20%** | **0.6965** | 27.83M | 106.22 MB | 4.22 ms |

### 목적별 추천
- **서버 정밀 판독 (최고 성능)**: **`ConvNeXt-Tiny`** — Acc 81.20%, Macro-F1 0.6965로 12종 결함 전반에서 가장 우수하며 장당 4.22ms로 실시간성도 충분합니다. (`No-Anomaly → Offline-Module` 오분류를 ResNet18 164건 대비 71건으로 절반 이상 감소)
- **초고속 실시간 처리 (최고 속도)**: **`ResNet18`** — 장당 **1.38ms**로 가장 빠르고 학습 시간도 2.4분으로 가볍습니다.
- **드론·엣지 탑재 (최소 용량)**: **`EfficientNet-B0`** — 12클래스 분류층 기준 **4.02M 파라미터, 15.63MB**로 메모리 제약이 큰 현장 장비에 유리합니다.

---

## 4. 시각화 결과

### STEP 1 · RGB 프로토타입 (885장, 6종, ResNet18)
| 클래스별 데이터 분포 | 클래스별 F1 점수 |
| :---: | :---: |
| ![RGB 데이터 분포](report/01_class_distribution.png) | ![RGB 클래스별 F1](report/03_per_class_f1.png) |

![RGB 검증 혼동 행렬](report/02_confusion_matrix.png)
![RGB 검증 샘플 판독](report/04_sample_predictions.png)

### STEP 2~3 · 열화상(IR) 3모델 비교 (20,000장, 12종)
![열화상 3모델 비교](report/05_ir_model_comparison.png)
![열화상 검증 샘플 판독](report/08_ir_sample_predictions.png)

| 12종 결함별 F1 비교 | ConvNeXt-Tiny 혼동 행렬 |
| :---: | :---: |
| ![열화상 클래스별 F1](report/06_ir_per_class_f1.png) | ![ConvNeXt 혼동 행렬](report/07_ir_convnext_cm.png) |

---

## 5. 재현 안내

- **데이터셋·가중치 제외 사유**: 원본 이미지(RGB 885장, 열화상 20,000장)와 학습된 모델 체크포인트(`*.pt`, `*.pth`)는 용량 문제로 저장소에 포함하지 않았으며 `.gitignore`로 제외했습니다.
- **실행 명령 (GPU 서버 기준)**:
  ```bash
  # STEP 1: RGB 프로토타입 학습 (kagglehub로 데이터 자동 다운로드)
  python3 creations/solar-panel-classifier/train.py --model resnet18 --epochs 15

  # STEP 2~3: 열화상 3모델 비교 학습 (InfraredSolarModules 심볼릭 링크 폴더 기준)
  python3 creations/solar-panel-classifier/train_thermal.py --epochs 15 --batch-size 64 --lr 1e-4
  ```
- **비주얼 리포트 확인**: [report/index.html](report/index.html)을 로컬 브라우저로 열면 비주얼 리포트로 바로 확인할 수 있습니다.
