import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CLASS_KO = {
    "Clean": "정상 (Clean)",
    "Bird-drop": "불량/오염 - 조류 배설물 (Bird-drop)",
    "Dusty": "불량/오염 - 먼지 오염 (Dusty)",
    "Snow-Covered": "불량/오염 - 눈 덮임 (Snow-Covered)",
    "Electrical-damage": "불량 - 전기적 손상 (Electrical-damage)",
    "Physical-Damage": "불량 - 물리적 파손 (Physical-Damage)",
}


def build_model(model_name: str, num_classes: int) -> nn.Module:
    if model_name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"지원하지 않는 모델입니다: {model_name}")


def main():
    parser = argparse.ArgumentParser(description="태양광 패널 이미지 정상/불량 판독")
    parser.add_argument("--image", type=str, required=True, help="판독할 이미지 경로")
    parser.add_argument("--checkpoint", type=str, default="outputs/solar_panel/best_model.pt")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"체크포인트를 찾을 수 없습니다: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names: list[str] = ckpt["class_names"]
    img_size: int = ckpt["img_size"]

    model = build_model(ckpt["model_name"], len(class_names)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    with Image.open(args.image) as img:
        tensor = tf(img.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()

    ranked = sorted(zip(class_names, probs), key=lambda x: x[1], reverse=True)
    top_cls, top_prob = ranked[0]
    status = "정상" if top_cls == "Clean" else "불량/오염"

    print(f"이미지: {args.image}")
    print(f"판독 결과: [{status}] {CLASS_KO.get(top_cls, top_cls)} ({top_prob * 100:.1f}%)")
    print("\n클래스별 확률:")
    for cls, p in ranked:
        print(f"  - {cls:20s}: {p * 100:5.1f}%")


if __name__ == "__main__":
    main()
