# 태양광 패널 정상/불량 자동 판독기

`pythonafroz/solar-panel-images` 데이터셋(6개 클래스: `Clean` 정상 + 5가지 불량/오염)을 사용해 태양광 패널 이미지를 분류합니다.

## 1. 로컬 → 원격 서버 Git 동기화
로컬(`C:\ocean-ai\work`)에서 변경 사항을 커밋·푸시한 뒤, 원격 서버(`oceanseungmin`)에서 `pull`합니다.

```bash
# 원격 서버 (oceanseungmin)
cd ~/work/ai-learn
git pull
```

## 2. 원격 GPU 학습 실행
원격 서버의 기본 `python3` 환경에 PyTorch/CUDA가 설치되어 있습니다. 여유 메모리가 있는 GPU(예: 2번)를 지정해 실행하세요.

```bash
CUDA_VISIBLE_DEVICES=2 python3 solar-panel-classifier/train.py --model resnet18 --epochs 15
```

- 체크포인트는 `outputs/solar_panel/best_model.pt`에 저장됩니다 (`.gitignore` 제외 대상).
- 평가 요약은 `outputs/solar_panel/metrics.json`에 저장됩니다.

## 3. 단일 이미지 판독
```bash
CUDA_VISIBLE_DEVICES=2 python3 solar-panel-classifier/predict.py --image /path/to/panel.jpg
```
