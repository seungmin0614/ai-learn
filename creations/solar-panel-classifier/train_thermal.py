import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stratified_split_indices(targets: list[int], val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, y in enumerate(targets):
        by_class[y].append(idx)

    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for cls in sorted(by_class.keys()):
        idxs = by_class[cls][:]
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_ratio)))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def build_model(model_name: str, num_classes: int) -> nn.Module:
    if model_name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if model_name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    if model_name == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
        return m
    raise ValueError(f"Unsupported model: {model_name}")


def compute_detailed_metrics(preds: list[int], targets: list[int], class_names: list[str]):
    n = len(class_names)
    cm = [[0] * n for _ in range(n)]
    for t, p in zip(targets, preds):
        cm[t][p] += 1

    correct = sum(cm[i][i] for i in range(n))
    acc = correct / max(1, len(targets))

    per_class = {}
    f1s = []
    for i, name in enumerate(class_names):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n)) - tp
        fn = sum(cm[i][c] for c in range(n)) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[name] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
        f1s.append(f1)

    macro_f1 = sum(f1s) / n

    # Top-5 misclassified pairs (True -> Pred, True != Pred)
    mis = []
    for i in range(n):
        for j in range(n):
            if i != j and cm[i][j] > 0:
                mis.append({"true": class_names[i], "pred": class_names[j], "count": cm[i][j]})
    mis.sort(key=lambda x: x["count"], reverse=True)
    return acc, macro_f1, per_class, cm, mis[:5]


def benchmark_inference_ms(model: nn.Module, device: torch.device, img_size: int = 224, warmup: int = 30, runs: int = 200) -> float:
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    return (elapsed / runs) * 1000.0


def train_one_model(
    model_name: str,
    data_dir: Path,
    out_root: Path,
    train_idx: list[int],
    val_idx: list[int],
    class_names: list[str],
    class_weights: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
):
    set_seed(seed)
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # 열화상: ColorJitter 제외, 온도값 보존하는 기하학적 증강만 적용
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        normalize,
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize,
    ])

    train_ds = Subset(datasets.ImageFolder(data_dir, transform=train_tf), train_idx)
    val_ds = Subset(datasets.ImageFolder(data_dir, transform=val_tf), val_idx)

    cur_bs = batch_size
    while True:
        try:
            train_loader = DataLoader(train_ds, batch_size=cur_bs, shuffle=True, num_workers=4, pin_memory=(device.type == "cuda"))
            val_loader = DataLoader(val_ds, batch_size=cur_bs, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

            model = build_model(model_name, len(class_names)).to(device)
            num_params_m = sum(p.numel() for p in model.parameters()) / 1e6
            criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

            save_dir = out_root / model_name
            save_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = save_dir / "best_model.pt"

            best_macro_f1 = -1.0
            best_epoch = 0
            best_val_acc = 0.0
            best_per_class = None
            best_cm = None
            best_top5_mis = None

            t_start = time.perf_counter()
            print(f"\n========== [{model_name}] Start (params={num_params_m:.2f}M, bs={cur_bs}, epochs={epochs}) ==========", flush=True)

            for epoch in range(1, epochs + 1):
                model.train()
                train_loss = 0.0
                for imgs, labels in train_loader:
                    imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        logits = model(imgs)
                        loss = criterion(logits, labels)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    train_loss += loss.item() * imgs.size(0)
                scheduler.step()
                train_loss /= len(train_idx)

                model.eval()
                val_loss = 0.0
                preds, targets = [], []
                with torch.no_grad():
                    for imgs, labels in val_loader:
                        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                            logits = model(imgs)
                            loss = criterion(logits, labels)
                        val_loss += loss.item() * imgs.size(0)
                        preds.extend(logits.argmax(dim=1).cpu().tolist())
                        targets.extend(labels.cpu().tolist())
                val_loss /= len(val_idx)

                val_acc, macro_f1, per_class, cm, top5_mis = compute_detailed_metrics(preds, targets, class_names)
                print(
                    f"[{model_name}] Epoch {epoch:02d}/{epochs} | "
                    f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                    f"val_acc={val_acc:.4f} | macro_f1={macro_f1:.4f}",
                    flush=True,
                )

                if macro_f1 > best_macro_f1:
                    best_macro_f1 = macro_f1
                    best_epoch = epoch
                    best_val_acc = val_acc
                    best_per_class = per_class
                    best_cm = cm
                    best_top5_mis = top5_mis
                    torch.save(
                        {
                            "model_name": model_name,
                            "img_size": 224,
                            "class_names": class_names,
                            "state_dict": model.state_dict(),
                            "best_epoch": best_epoch,
                            "best_macro_f1": best_macro_f1,
                            "best_val_acc": best_val_acc,
                        },
                        ckpt_path,
                    )

            train_time_sec = time.perf_counter() - t_start
            # 베스트 가중치로 추론 시간 측정
            best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(best_ckpt["state_dict"])
            infer_ms = benchmark_inference_ms(model, device, img_size=224)
            ckpt_mb = ckpt_path.stat().st_size / (1024 * 1024)

            result = {
                "model_name": model_name,
                "best_epoch": best_epoch,
                "train_time_sec": round(train_time_sec, 2),
                "best_val_acc": best_val_acc,
                "best_macro_f1": best_macro_f1,
                "params_m": round(num_params_m, 2),
                "ckpt_mb": round(ckpt_mb, 2),
                "infer_ms": round(infer_ms, 3),
                "class_names": class_names,
                "per_class": best_per_class,
                "confusion_matrix": best_cm,
                "top5_misclassified": best_top5_mis,
            }
            (save_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"==> [{model_name}] Done in {train_time_sec:.1f}s | Best Epoch={best_epoch} | "
                f"Val Acc={best_val_acc:.4f} | Macro-F1={best_macro_f1:.4f} | Infer={infer_ms:.2f}ms",
                flush=True,
            )
            return result
        except torch.cuda.OutOfMemoryError:
            if cur_bs <= 32:
                raise
            print(f"[{model_name}] OOM at batch_size={cur_bs}, retrying with batch_size=32...", flush=True)
            cur_bs = 32
            torch.cuda.empty_cache()


def write_comparison_markdown(results: list[dict], class_names: list[str], out_path: Path):
    lines = [
        "# 태양광 열화상(Infrared Solar Modules) 3모델 비교 실험 결과",
        "",
        "- **데이터셋**: Raptor Maps `InfraredSolarModules` (20,000장, 12클래스, Stratified 8:2 분할, `seed=42`)",
        "- **공정 비교 조건**: `Resize(224, 224)`, `ColorJitter` 제외(기하학적 증강만 적용), 역빈도 클래스 가중치, `AdamW(lr=1e-4)`, AMP 적용, Best Val Macro-F1 기준 저장",
        "",
        "## 1. 모델별 종합 성능 및 효율성 비교",
        "",
        "| 모델 | Best Epoch | 학습 시간 | Best Val Acc | Best Val Macro-F1 | 파라미터(M) | 체크포인트(MB) | GPU 장당 추론(ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        mins = r["train_time_sec"] / 60.0
        lines.append(
            f"| `{r['model_name']}` | {r['best_epoch']} | {r['train_time_sec']:.1f}s ({mins:.1f}m) | "
            f"{r['best_val_acc']*100:.2f}% | **{r['best_macro_f1']:.4f}** | "
            f"{r['params_m']:.2f}M | {r['ckpt_mb']:.2f} MB | {r['infer_ms']:.2f} ms |"
        )

    lines.extend([
        "",
        "## 2. 12개 클래스별 Precision / Recall / F1 비교",
        "",
        "| 클래스 | ResNet18 (P / R / F1) | EfficientNet-B0 (P / R / F1) | ConvNeXt-Tiny (P / R / F1) |",
        "| --- | --- | --- | --- |",
    ])
    by_name = {r["model_name"]: r for r in results}
    for cls in class_names:
        row = [cls]
        for m in ["resnet18", "efficientnet_b0", "convnext_tiny"]:
            if m in by_name:
                pc = by_name[m]["per_class"][cls]
                row.append(f"{pc['precision']:.3f} / {pc['recall']:.3f} / **{pc['f1']:.3f}**")
            else:
                row.append("-")
        lines.append("| " + " | ".join(row) + " |")

    lines.extend(["", "## 3. 모델별 주요 오분류 쌍 (Top 5)", ""])
    for r in results:
        lines.append(f"### `{r['model_name']}`")
        lines.append("| 순위 | 실제 클래스 (True) | 예측 클래스 (Pred) | 오분류 건수 |")
        lines.append("| ---: | --- | --- | ---: |")
        for idx, item in enumerate(r["top5_misclassified"], 1):
            lines.append(f"| {idx} | `{item['true']}` | `{item['pred']}` | {item['count']} |")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="태양광 열화상 3모델 비교 실험")
    parser.add_argument("--data-dir", type=str, default="data/infrared_solar_by_class")
    parser.add_argument("--out-root", type=str, default="outputs/solar_ir")
    parser.add_argument("--models", nargs="+", default=["resnet18", "efficientnet_b0", "convnext_tiny"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    base_ds = datasets.ImageFolder(data_dir)
    class_names = base_ds.classes
    train_idx, val_idx = stratified_split_indices(base_ds.targets, args.val_ratio, args.seed)
    print(f"Classes ({len(class_names)}): {class_names}", flush=True)
    print(f"Total: {len(base_ds)} | Train: {len(train_idx)} | Val: {len(val_idx)}", flush=True)

    counts = [0] * len(class_names)
    for i in train_idx:
        counts[base_ds.targets[i]] += 1
    total_train = sum(counts)
    class_weights = torch.tensor(
        [total_train / (len(class_names) * max(1, c)) for c in counts],
        dtype=torch.float32,
    )

    results = []
    for m in args.models:
        res = train_one_model(
            model_name=m,
            data_dir=data_dir,
            out_root=out_root,
            train_idx=train_idx,
            val_idx=val_idx,
            class_names=class_names,
            class_weights=class_weights,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device=device,
        )
        results.append(res)

    md_path = out_root / "model_comparison.md"
    write_comparison_markdown(results, class_names, md_path)
    print(f"\nSaved comparison report to: {md_path}", flush=True)


if __name__ == "__main__":
    main()
