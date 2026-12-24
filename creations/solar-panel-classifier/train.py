import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import kagglehub
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_data_root(data_dir: str | None) -> Path:
    if data_dir:
        root = Path(data_dir)
    else:
        downloaded = Path(kagglehub.dataset_download("pythonafroz/solar-panel-images"))
        candidate = downloaded / "Faulty_solar_panel"
        root = candidate if candidate.is_dir() else downloaded
    if not root.is_dir():
        raise FileNotFoundError(f"데이터 폴더를 찾을 수 없습니다: {root}")
    return root


def collect_samples(root: Path) -> tuple[list[tuple[Path, int]], list[str]]:
    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_dirs]
    samples: list[tuple[Path, int]] = []
    for idx, cdir in enumerate(class_dirs):
        for dirpath, _, filenames in os.walk(cdir):
            for fname in sorted(filenames):
                if Path(fname).suffix.lower() in IMG_EXTS:
                    samples.append((Path(dirpath) / fname, idx))
    return samples, class_names


def stratified_split(
    samples: list[tuple[Path, int]], val_ratio: float, seed: int
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    by_class: dict[int, list[tuple[Path, int]]] = defaultdict(list)
    for item in samples:
        by_class[item[1]].append(item)

    rng = random.Random(seed)
    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []

    for label, items in sorted(by_class.items()):
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio)))
        val_samples.extend(items[:n_val])
        train_samples.extend(items[n_val:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return train_samples, val_samples


class SolarPanelDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def build_model(model_name: str, num_classes: int) -> nn.Module:
    if model_name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"지원하지 않는 모델입니다: {model_name}")


def compute_metrics(preds: list[int], targets: list[int], num_classes: int):
    cm = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(targets, preds):
        cm[t][p] += 1

    correct = sum(cm[i][i] for i in range(num_classes))
    acc = correct / max(1, len(targets))

    per_class_f1 = []
    for i in range(num_classes):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(num_classes)) - tp
        fn = sum(cm[i][c] for c in range(num_classes)) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class_f1.append(f1)

    macro_f1 = sum(per_class_f1) / num_classes
    return acc, macro_f1, per_class_f1, cm


def main():
    parser = argparse.ArgumentParser(description="태양광 패널 정상/불량 6클래스 분류 학습")
    parser.add_argument("--data-dir", type=str, default=None, help="데이터 루트 경로 (미지정 시 kagglehub 자동 사용)")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="outputs/solar_panel")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    data_root = resolve_data_root(args.data_dir)
    samples, class_names = collect_samples(data_root)
    train_samples, val_samples = stratified_split(samples, args.val_ratio, args.seed)
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Total: {len(samples)} | Train: {len(train_samples)} | Val: {len(val_samples)}")

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        transforms.ToTensor(),
        normalize,
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(args.img_size * 1.14)),
        transforms.CenterCrop(args.img_size),
        transforms.ToTensor(),
        normalize,
    ])

    train_loader = DataLoader(
        SolarPanelDataset(train_samples, train_tf),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        SolarPanelDataset(val_samples, val_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )

    # 클래스 불균형 보정 가중치
    counts = [0] * len(class_names)
    for _, label in train_samples:
        counts[label] += 1
    total_train = sum(counts)
    class_weights = torch.tensor(
        [total_train / (len(class_names) * max(1, c)) for c in counts],
        dtype=torch.float32,
        device=device,
    )

    model = build_model(args.model, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_cm = None
    best_per_class_f1 = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        scheduler.step()
        train_loss /= len(train_samples)

        model.eval()
        val_loss = 0.0
        preds, targets = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                loss = criterion(logits, labels)
                val_loss += loss.item() * imgs.size(0)
                preds.extend(logits.argmax(dim=1).cpu().tolist())
                targets.extend(labels.cpu().tolist())
        val_loss /= len(val_samples)

        val_acc, macro_f1, per_class_f1, cm = compute_metrics(preds, targets, len(class_names))
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | macro_f1={macro_f1:.4f}"
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_cm = cm
            best_per_class_f1 = per_class_f1
            torch.save(
                {
                    "model_name": args.model,
                    "img_size": args.img_size,
                    "class_names": class_names,
                    "state_dict": model.state_dict(),
                    "best_macro_f1": best_f1,
                    "val_acc": val_acc,
                },
                out_dir / "best_model.pt",
            )

    print(f"\nBest Val Macro-F1: {best_f1:.4f} (saved to {out_dir / 'best_model.pt'})")
    print("\n클래스별 F1:")
    for name, f1 in zip(class_names, best_per_class_f1):
        print(f"  - {name:20s}: {f1:.4f}")

    summary = {
        "model": args.model,
        "best_macro_f1": best_f1,
        "class_names": class_names,
        "per_class_f1": dict(zip(class_names, best_per_class_f1)),
        "confusion_matrix": best_cm,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
