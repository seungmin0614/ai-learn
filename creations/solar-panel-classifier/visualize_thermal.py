import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import datasets, transforms

from train_thermal import build_model, stratified_split_indices


def save_model_comparison(metrics_list: list[dict], out_path: Path):
    names = [m["model_name"] for m in metrics_list]
    labels = ["ResNet18\n(Baseline)", "EfficientNet-B0\n(Lightweight)", "ConvNeXt-Tiny\n(Best CNN)"]
    accs = [m["best_val_acc"] * 100 for m in metrics_list]
    f1s = [m["best_macro_f1"] * 100 for m in metrics_list]
    infers = [m["infer_ms"] for m in metrics_list]
    sizes = [m["ckpt_mb"] for m in metrics_list]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)

    # Left: Accuracy & Macro-F1 grouped bar
    x = np.arange(len(names))
    w = 0.34
    b1 = ax1.bar(x - w / 2, accs, w, label="Val Accuracy (%)", color="#38BDF8")
    b2 = ax1.bar(x + w / 2, f1s, w, label="Val Macro-F1 (×100)", color="#22C55E")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Score (%)", fontsize=11)
    ax1.set_title("Accuracy vs Macro-F1 (Thermal 12-Class)", fontsize=13, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=9.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Right: Speed (ms) vs Macro-F1 bubble (size = checkpoint MB)
    colors = ["#38BDF8", "#F59E0B", "#22C55E"]
    for i, m in enumerate(metrics_list):
        ax2.scatter(infers[i], f1s[i], s=sizes[i] * 14, color=colors[i], alpha=0.82, edgecolors="black", linewidth=1.2)
        offset_y = 2.0 if i != 1 else -3.5
        ax2.annotate(
            f"{m['model_name']}\n({infers[i]:.2f}ms, {sizes[i]:.1f}MB)",
            (infers[i], f1s[i]),
            xytext=(0, 18 if offset_y > 0 else -30),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    ax2.set_xlim(0.5, max(infers) + 1.4)
    ax2.set_ylim(58, 76)
    ax2.set_xlabel("GPU Inference Time per Image (ms)  ← Faster", fontsize=10.5)
    ax2.set_ylabel("Val Macro-F1 (×100)  ↑ Better", fontsize=10.5)
    ax2.set_title("Speed vs Accuracy Trade-off (Bubble = Model Size)", fontsize=13, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_per_class_f1_comparison(metrics_list: list[dict], out_path: Path):
    by_name = {m["model_name"]: m for m in metrics_list}
    # Sort classes by ConvNeXt F1 ascending for clean horizontal bar chart
    classes = sorted(
        by_name["convnext_tiny"]["per_class"].keys(),
        key=lambda c: by_name["convnext_tiny"]["per_class"][c]["f1"],
    )

    y = np.arange(len(classes))
    h = 0.26
    fig, ax = plt.subplots(figsize=(11, 7.2), dpi=160)

    r_f1 = [by_name["resnet18"]["per_class"][c]["f1"] for c in classes]
    e_f1 = [by_name["efficientnet_b0"]["per_class"][c]["f1"] for c in classes]
    c_f1 = [by_name["convnext_tiny"]["per_class"][c]["f1"] for c in classes]

    ax.barh(y - h, r_f1, h, label="ResNet18", color="#38BDF8")
    ax.barh(y, e_f1, h, label="EfficientNet-B0", color="#F59E0B")
    ax.barh(y + h, c_f1, h, label="ConvNeXt-Tiny (Best)", color="#22C55E")

    for i, val in enumerate(c_f1):
        ax.text(val + 0.012, y[i] + h, f"{val:.2f}", va="center", fontsize=8.8, fontweight="bold", color="#15803D")

    ax.set_yticks(y)
    ax.set_yticklabels(classes, fontsize=10, fontweight="bold")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Validation F1 Score", fontsize=11)
    ax.set_title("12 Thermal Defect Classes — Per-Class F1 Comparison", fontsize=14, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_convnext_cm(convnext_metrics: dict, out_path: Path):
    cm = np.array(convnext_metrics["confusion_matrix"], dtype=float)
    class_names = convnext_metrics["class_names"]
    # Row-normalized percentages for readable colors, raw counts in text
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, where=row_sums > 0) * 100.0

    fig, ax = plt.subplots(figsize=(10.5, 8.8), dpi=160)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Recall (%)", fontsize=10)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9.5)
    ax.set_yticklabels(class_names, fontsize=9.5)
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(
        f"ConvNeXt-Tiny Confusion Matrix (Val 4,000 | Acc {convnext_metrics['best_val_acc']*100:.1f}%, Macro-F1 {convnext_metrics['best_macro_f1']:.3f})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = int(cm[i, j])
            if val > 0:
                color = "white" if cm_norm[i, j] > 55 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_thermal_sample_predictions(data_dir: Path, ckpt_path: Path, out_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]

    model = build_model(ckpt["model_name"], len(class_names)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    base_ds = datasets.ImageFolder(data_dir)
    _, val_idx = stratified_split_indices(base_ds.targets, 0.2, 42)

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    target_classes = ["No-Anomaly", "Diode", "Hot-Spot", "Cracking", "Cell", "Offline-Module"]
    picked = {}
    for idx in val_idx:
        path, label = base_ds.samples[idx]
        cname = class_names[label]
        if cname in target_classes and cname not in picked:
            picked[cname] = (path, label)
        if len(picked) == len(target_classes):
            break

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.2), dpi=160)
    fig.suptitle("Thermal IR Validation Samples — ConvNeXt-Tiny Predictions (Inferno Colormap)", fontsize=14.5, fontweight="bold", y=0.98)

    for ax, cname in zip(axes.flat, target_classes):
        img_path, true_idx = picked[cname]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            gray = np.array(im.convert("L"))
            tensor = tf(rgb).unsqueeze(0).to(device)

        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
        pred_idx = max(range(len(probs)), key=lambda i: probs[i])
        pred_name = class_names[pred_idx]
        conf = probs[pred_idx] * 100
        ok = (pred_idx == true_idx)

        ax.imshow(gray, cmap="inferno")
        ax.axis("off")
        color = "#15803D" if ok else "#B91C1C"
        tag = "OK" if ok else "MISS"
        ax.set_title(
            f"[{tag}] True: {cname}\nPred: {pred_name} ({conf:.1f}%)",
            fontsize=11,
            fontweight="bold",
            color=color,
            pad=8,
        )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def main():
    out_root = Path("outputs/solar_ir")
    report_dir = Path("solar-panel-classifier/report")
    report_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path("data/infrared_solar_by_class")

    metrics_list = [
        json.loads((out_root / m / "metrics.json").read_text(encoding="utf-8"))
        for m in ["resnet18", "efficientnet_b0", "convnext_tiny"]
    ]

    save_model_comparison(metrics_list, report_dir / "05_ir_model_comparison.png")
    save_per_class_f1_comparison(metrics_list, report_dir / "06_ir_per_class_f1.png")
    save_convnext_cm(metrics_list[2], report_dir / "07_ir_convnext_cm.png")
    save_thermal_sample_predictions(data_dir, out_root / "convnext_tiny" / "best_model.pt", report_dir / "08_ir_sample_predictions.png")
    print("Saved 4 thermal visual figures!")


if __name__ == "__main__":
    main()
