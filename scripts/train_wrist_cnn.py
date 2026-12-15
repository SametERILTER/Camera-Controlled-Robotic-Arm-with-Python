r"""
Bilek Bükülme Açısı (Yukarı / Düz / Aşağı) CNN Eğitim ve Değerlendirme Scripti
------------------------------------------------------------------------------
Çalıştırma:
    .\.venv\Scripts\python.exe scripts/train_wrist_cnn.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.mpii_dataset import IMAGENET_MEAN, IMAGENET_STD
from src.models.wrist_cnn import WRIST_CLASS_NAMES, WristAngleCNN


CLASS_FOLDERS = (("up", 0), ("straight", 1), ("down", 2))


class WristAngleDataset(Dataset):
    """96x96 hizalanmış bilek görsellerini yükler ve yönü bozmayan veri çoğaltma uygular."""

    def __init__(self, samples: List[Tuple[Path, int]], image_size: int = 96, augment: bool = False) -> None:
        self.samples = samples
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, label = self.samples[idx]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Gorsel okunamadi: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != self.image_size or rgb.shape[1] != self.image_size:
            rgb = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)

        if self.augment:
            # NOT: Dikey flip (yukari/asagi) yapmiyoruz cunku hedef etiket yukari vs asagi!
            angle = float(np.random.uniform(-10.0, 10.0))
            scale = float(np.random.uniform(0.88, 1.12))
            tx = float(np.random.uniform(-0.07, 0.07) * self.image_size)
            ty = float(np.random.uniform(-0.07, 0.07) * self.image_size)
            mat = cv2.getRotationMatrix2D((self.image_size * 0.5, self.image_size * 0.5), angle, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            rgb = cv2.warpAffine(rgb, mat, (self.image_size, self.image_size), borderMode=cv2.BORDER_REFLECT_101)
            alpha = float(np.random.uniform(0.78, 1.22))
            beta = float(np.random.uniform(-22.0, 22.0))
            rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)

        norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.transpose(norm, (2, 0, 1))
        return torch.from_numpy(chw), torch.tensor(label, dtype=torch.long)


def load_stratified_splits(data_dir: Path, val_ratio: float = 0.20, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_samples: List[Tuple[Path, int]] = []
    val_samples: List[Tuple[Path, int]] = []
    counts = {}

    for folder, cls_id in CLASS_FOLDERS:
        files = sorted((data_dir / folder).glob("*.jpg"))
        counts[folder] = len(files)
        if len(files) < 20:
            raise RuntimeError(
                f"Yeterli bilek verisi yok ({folder}: {len(files)}). "
                "Her siniftan en az 50 (onerilen 300+) kare toplayin: bilek_verisi_topla.bat"
            )
        idx = np.arange(len(files))
        rng.shuffle(idx)
        n_val = max(1, int(round(len(files) * val_ratio)))
        for i in idx[:n_val]:
            val_samples.append((files[int(i)], cls_id))
        for i in idx[n_val:]:
            train_samples.append((files[int(i)], cls_id))

    return train_samples, val_samples, counts


def save_wrist_eval_plot(history: dict, cm: np.ndarray, acc: float, macro_f1: float, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=150)

    ep = np.arange(1, len(history["train_loss"]) + 1)
    axes[0].plot(ep, history["val_acc"], color="#1B4965", linewidth=2.3, label="Dogrulama Accuracy (%)")
    axes[0].set_title(f"Bilek CNN Basarimi (Acc: %{acc:.1f} | Macro-F1: %{macro_f1:.1f})", fontsize=10.2, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].imshow(cm, cmap="Blues")
    axes[1].set_title("Karisiklik Matrisi (3 Sinif)", fontsize=10.2, fontweight="bold")
    axes[1].set_xticks([0, 1, 2], labels=list(WRIST_CLASS_NAMES))
    axes[1].set_yticks([0, 1, 2], labels=list(WRIST_CLASS_NAMES))
    axes[1].set_xlabel("Tahmin")
    axes[1].set_ylabel("Gercek")
    for r in range(3):
        for c in range(3):
            axes[1].text(c, r, str(int(cm[r, c])), ha="center", va="center", fontsize=12, fontweight="bold", color="black")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bilek Bukulme Acisi (Yukari/Duz/Asagi) CNN Egitimi")
    parser.add_argument("--data-dir", type=str, default="data/processed/wrist", help="Bilek veri klasoru")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Model cikti klasoru")
    parser.add_argument("--epochs", type=int, default=15, help="Epoch sayisi")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch boyutu")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_s, val_s, counts = load_stratified_splits(data_dir)
    print(
        f"[BILEK VERI SETI] Yukari:{counts['up']} | Duz:{counts['straight']} | Asagi:{counts['down']} "
        f"-> Train:{len(train_s)} | Val:{len(val_s)}"
    )

    train_loader = DataLoader(WristAngleDataset(train_s, augment=True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(WristAngleDataset(val_s, augment=False), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = WristAngleCNN(num_classes=3, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": 2.5e-4},
            {"params": model.classifier.parameters(), "lr": 1.0e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "val_acc": []}
    best_acc = -1.0
    best_cm = np.zeros((3, 3), dtype=np.int64)
    best_f1 = 0.0
    ckpt_path = output_dir / "best_wrist_cnn.pth"

    t_start = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for imgs, lbls in train_loader:
            imgs = imgs.to(device)
            lbls = lbls.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, lbls)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * imgs.size(0)
            seen += imgs.size(0)
        scheduler.step()

        model.eval()
        cm = np.zeros((3, 3), dtype=np.int64)
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs = imgs.to(device)
                logits = model(imgs)
                preds = logits.argmax(dim=-1).cpu().numpy()
                gt = lbls.numpy()
                for g, p in zip(gt, preds):
                    cm[int(g), int(p)] += 1

        acc = 100.0 * float(np.trace(cm)) / max(int(cm.sum()), 1)
        f1s = []
        for c in range(3):
            tp = float(cm[c, c])
            fp = float(cm[:, c].sum() - tp)
            fn = float(cm[c, :].sum() - tp)
            f1s.append((2.0 * tp) / max(2.0 * tp + fp + fn, 1e-6) * 100.0)
        macro_f1 = float(np.mean(f1s))

        train_loss = running_loss / max(seen, 1)
        history["train_loss"].append(train_loss)
        history["val_acc"].append(acc)
        print(f"  Epoch {ep:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} | Val Acc: %{acc:.2f} | Macro-F1: %{macro_f1:.2f}")

        if acc >= best_acc:
            best_acc = acc
            best_cm = cm.copy()
            best_f1 = macro_f1
            torch.save(
                {
                    "arch": "wrist_angle_mobilenetv2",
                    "image_size": 96,
                    "class_names": list(WRIST_CLASS_NAMES),
                    "val_acc": best_acc,
                    "val_macro_f1": best_f1,
                    "model_state_dict": model.state_dict(),
                },
                str(ckpt_path),
            )

    dt = time.perf_counter() - t_start
    save_wrist_eval_plot(history, best_cm, best_acc, best_f1, output_dir / "wrist_cnn_evaluation.png")
    with open(output_dir / "wrist_cnn_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "counts": counts,
                "best_val_acc": best_acc,
                "best_val_macro_f1": best_f1,
                "confusion_matrix": best_cm.tolist(),
                "elapsed_sec": dt,
            },
            f,
            indent=2,
        )
    print(f"\n[BILEK CNN TAMAMLANDI] Sure: {dt:.1f} sn | En Iyi Acc: %{best_acc:.2f} | Macro-F1: %{best_f1:.2f}")
    print(f"  Kaydedildi: {ckpt_path}")


if __name__ == "__main__":
    main()
