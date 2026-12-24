import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision import transforms

from train import build_model, collect_samples, resolve_data_root, stratified_split


def save_class_distribution(samples, class_names, out_path: Path):
    counts = [0] * len(class_names)
    for _, label in samples:
        counts[label] += 1

    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    colors = ["#4C78A8" if c != "Clean" else "#54A24B" for c in class_names]
    bars = ax.bar(class_names, counts, color=colors, width=0.6)
    ax.set_title("Solar Panel Dataset - Class Distribution (Total: 885)", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Images", fontsize=11)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=20, ha="right", fontsize=10)
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, cnt + 4, f"{cnt}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_confusion_matrix(cm, class_names, acc: float, macro_f1: float, out_path: Path):
    fig, ax = plt.subplots(figsize=(8, 6.8), dpi=160)
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=28, ha="right", fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Validation Confusion Matrix (Acc: {acc*100:.1f}%, Macro-F1: {macro_f1:.3f})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    max_val = max(max(row) for row in cm) or 1
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm[i][j]
            color = "white" if val > max_val * 0.55 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_per_class_f1(per_class_f1: dict, macro_f1: float, out_path: Path):
    items = sorted(per_class_f1.items(), key=lambda x: x[1])
    names = [k for k, _ in items]
    scores = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    colors = ["#54A24B" if n == "Clean" else "#4C78A8" for n in names]
    bars = ax.barh(names, scores, color=colors, height=0.58)
    ax.axvline(macro_f1, color="#E45756", linestyle="--", linewidth=1.8, label=f"Macro-F1 ({macro_f1:.3f})")
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("F1 Score", fontsize=11)
    ax.set_title("Validation Per-Class F1 Score (ResNet18)", fontsize=14, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=10)
    for bar, sc in zip(bars, scores):
        ax.text(sc + 0.015, bar.get_y() + bar.get_height() / 2, f"{sc:.3f}", va="center", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_sample_predictions(val_samples, ckpt_path: Path, out_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    img_size = ckpt["img_size"]

    model = build_model(ckpt["model_name"], len(class_names)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 검증 세트에서 클래스별 1장씩 선택
    picked = {}
    for path, label in val_samples:
        if label not in picked:
            picked[label] = path
        if len(picked) == len(class_names):
            break

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5), dpi=160)
    fig.suptitle("Validation Sample Predictions (Unseen Images)", fontsize=16, fontweight="bold", y=0.98)

    for idx, ax in enumerate(axes.flat):
        img_path = picked[idx]
        true_name = class_names[idx]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            tensor = tf(rgb).unsqueeze(0).to(device)
            display_img = rgb.copy()

        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
        pred_idx = max(range(len(probs)), key=lambda i: probs[i])
        pred_name = class_names[pred_idx]
        conf = probs[pred_idx] * 100
        ok = (pred_idx == idx)

        ax.imshow(display_img)
        ax.axis("off")
        title_color = "#1B7F3A" if ok else "#C62828"
        status = "OK" if ok else "MISS"
        ax.set_title(
            f"[{status}] True: {true_name}\nPred: {pred_name} ({conf:.1f}%)",
            fontsize=11,
            fontweight="bold",
            color=title_color,
            pad=8,
        )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="발표용 시각화 그래프 및 샘플 판독 이미지 생성")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="outputs/solar_panel")
    parser.add_argument("--report-dir", type=str, default="solar-panel-classifier/report")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    ckpt = torch.load(out_dir / "best_model.pt", map_location="cpu", weights_only=False)
    val_acc = float(ckpt.get("val_acc", 0.0))

    data_root = resolve_data_root(args.data_dir)
    samples, class_names = collect_samples(data_root)
    _, val_samples = stratified_split(samples, args.val_ratio, args.seed)

    save_class_distribution(samples, class_names, report_dir / "01_class_distribution.png")
    save_confusion_matrix(metrics["confusion_matrix"], metrics["class_names"], val_acc, metrics["best_macro_f1"], report_dir / "02_confusion_matrix.png")
    save_per_class_f1(metrics["per_class_f1"], metrics["best_macro_f1"], report_dir / "03_per_class_f1.png")
    save_sample_predictions(val_samples, out_dir / "best_model.pt", report_dir / "04_sample_predictions.png")
    print(f"Saved 4 visual figures to: {report_dir}")


if __name__ == "__main__":
    main()
