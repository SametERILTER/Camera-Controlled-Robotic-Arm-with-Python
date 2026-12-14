r"""
El Durumu (Açık El / Yumruk) CNN Eğitim ve Değerlendirme Scripti
-----------------------------------------------------------------
Çalıştırma:
    .\.venv\Scripts\python.exe scripts/train_hand_cnn.py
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
from src.models.hand_cnn import HandGripperCNN


class HandOpenClosedDataset(Dataset):
    """96x96 Açık El (1) ve Yumruk (0) görsellerini yükler ve ışık/döndürme çoğaltması uygular."""

    def __init__(self, samples: List[Tuple[Path, float]], image_size: int = 96, augment: bool = False) -> None:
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
            if np.random.rand() < 0.5:
                rgb = cv2.flip(rgb, 1)
            if np.random.rand() < 0.35:
                rgb = cv2.flip(rgb, 0)
            # Tam 360 derece döndürme: el ters, aşağı veya yana baksa bile tanısın
            angle = float(np.random.uniform(-180.0, 180.0))
            scale = float(np.random.uniform(0.84, 1.16))
            tx = float(np.random.uniform(-0.08, 0.08) * self.image_size)
            ty = float(np.random.uniform(-0.08, 0.08) * self.image_size)
            mat = cv2.getRotationMatrix2D((self.image_size * 0.5, self.image_size * 0.5), angle, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            rgb = cv2.warpAffine(rgb, mat, (self.image_size, self.image_size), borderMode=cv2.BORDER_REFLECT_101)
            alpha = float(np.random.uniform(0.75, 1.25))
            beta = float(np.random.uniform(-25.0, 25.0))
            ch_gain = np.random.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
            rgb = np.clip(rgb.astype(np.float32) * alpha * ch_gain + beta, 0.0, 255.0).astype(np.uint8)
            if np.random.rand() < 0.20:
                rgb = cv2.GaussianBlur(rgb, (3, 3), 0.7)

        norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.transpose(norm, (2, 0, 1))
        return torch.from_numpy(chw), torch.tensor(label, dtype=torch.float32)


def load_stratified_splits(data_dir: Path, val_ratio: float = 0.20, seed: int = 42):
    open_files = sorted((data_dir / "open").glob("*.jpg"))
    closed_files = sorted((data_dir / "closed").glob("*.jpg"))

    if len(open_files) < 20 or len(closed_files) < 20:
        raise RuntimeError(
            f"Yeterli veri yok (Acik: {len(open_files)}, Kapali: {len(closed_files)}). "
            "En az 50+50 (onerilen 300+300) kare toplayin: el_verisi_topla.bat"
        )

    rng = np.random.default_rng(seed)
    train_samples, val_samples = [], []
    for files, lbl in ((closed_files, 0.0), (open_files, 1.0)):
        idx = np.arange(len(files))
        rng.shuffle(idx)
        n_val = max(1, int(round(len(files) * val_ratio)))
        for i in idx[:n_val]:
            val_samples.append((files[int(i)], lbl))
        for i in idx[n_val:]:
            train_samples.append((files[int(i)], lbl))

    return train_samples, val_samples, len(open_files), len(closed_files)


def save_hand_eval_plot(history: dict, cm: np.ndarray, acc: float, f1: float, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)

    ep = np.arange(1, len(history["train_loss"]) + 1)
    axes[0].plot(ep, history["val_acc"], color="#27AE60", linewidth=2.3, label="Dogrulama Accuracy (%)")
    axes[0].set_title(f"El CNN Egitim Basarimi (Son Acc: %{acc:.1f} | F1: %{f1:.1f})", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].imshow(cm, cmap="Blues")
    axes[1].set_title("Karisiklik Matrisi (Confusion Matrix)", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks([0, 1], labels=["Tahmin: Yumruk", "Tahmin: Acik El"])
    axes[1].set_yticks([0, 1], labels=["Gercek: Yumruk", "Gercek: Acik El"])
    for r in range(2):
        for c in range(2):
            axes[1].text(c, r, str(int(cm[r, c])), ha="center", va="center", fontsize=13, fontweight="bold", color="black")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="El Durumu (Acik El / Yumruk) CNN Egitimi")
    parser.add_argument("--data-dir", type=str, default="data/processed/hand", help="El veri klasoru")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Model cikti klasoru")
    parser.add_argument("--epochs", type=int, default=12, help="Epoch sayisi")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch boyutu")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_s, val_s, n_open, n_closed = load_stratified_splits(data_dir)
    print(f"[EL VERI SETI] Acik El: {n_open} | Yumruk: {n_closed} -> Train: {len(train_s)} | Val: {len(val_s)}")

    train_loader = DataLoader(HandOpenClosedDataset(train_s, augment=True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(HandOpenClosedDataset(val_s, augment=False), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = HandGripperCNN(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=2e-5)

    best_acc = -1.0
    best_cm = np.zeros((2, 2), dtype=int)
    best_f1 = 0.0
    history = {"train_loss": [], "val_acc": []}
    ckpt_path = output_dir / "best_hand_cnn.pth"

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss = 0.0
        seen = 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(imgs), lbls)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * imgs.size(0)
            seen += imgs.size(0)
        scheduler.step()

        model.eval()
        preds_all, gts_all = [], []
        with torch.no_grad():
            for imgs, lbls in val_loader:
                probs = torch.sigmoid(model(imgs.to(device))).cpu().numpy()
                preds_all.append((probs >= 0.5).astype(int))
                gts_all.append(lbls.numpy().astype(int))

        p_np = np.concatenate(preds_all)
        g_np = np.concatenate(gts_all)
        acc = float(np.mean(p_np == g_np) * 100.0)
        tp = int(np.sum((p_np == 1) & (g_np == 1)))
        fp = int(np.sum((p_np == 1) & (g_np == 0)))
        fn = int(np.sum((p_np == 0) & (g_np == 1)))
        tn = int(np.sum((p_np == 0) & (g_np == 0)))
        f1 = (2.0 * tp / max(2 * tp + fp + fn, 1)) * 100.0

        history["train_loss"].append(tr_loss / max(seen, 1))
        history["val_acc"].append(acc)

        star = ""
        if acc >= best_acc:
            best_acc = acc
            best_f1 = f1
            best_cm = np.array([[tn, fp], [fn, tp]], dtype=int)
            torch.save(
                {"image_size": 96, "epoch": epoch, "val_acc": acc, "val_f1": f1, "model_state_dict": model.state_dict()},
                str(ckpt_path),
            )
            star = " *BEST*"

        print(f"  Epoch [{epoch:02d}/{args.epochs:02d}] ({time.perf_counter()-t0:.1f}s) | Loss: {history['train_loss'][-1]:.4f} | Val Acc: %{acc:5.2f} | F1: %{f1:5.2f}{star}")

    save_hand_eval_plot(history, best_cm, best_acc, best_f1, output_dir / "hand_cnn_evaluation.png")
    with open(output_dir / "hand_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"val_acc": best_acc, "val_f1": best_f1, "confusion_matrix": best_cm.tolist()}, f, indent=2)

    print(f"\n[TAMAMLANDI] En iyi El CNN -> Acc: %{best_acc:.2f} | F1: %{best_f1:.2f} | Kayit: {ckpt_path}")


if __name__ == "__main__":
    main()
