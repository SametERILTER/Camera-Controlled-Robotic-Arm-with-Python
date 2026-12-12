r"""
Derin Öğrenme Model Eğitimi ve Karşılaştırmalı Değerlendirme (train.py)
-----------------------------------------------------------------------
Model 1 (Baseline) : MobileNetV2 + FC Regresyon -> Doğrudan (x, y) Koordinatları (Smooth L1 Loss)
Model 2 (Önerilen) : ResNet18 Encoder + 3x Deconv Decoder -> 64x64 2D Gauss Heatmap (MSE Loss)

Çalıştırma:
    .\.venv\Scripts\python.exe train.py --epochs 30 --batch-size 48
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.mpii_dataset import IMAGENET_MEAN, IMAGENET_STD, MPIIArmDataset
from src.models.baseline_cnn import BaselineCoordCNN
from src.models.heatmap_cnn import EncoderDecoderHeatmapCNN, decode_heatmaps_soft_argmax
from src.models.metrics import compute_pose_metrics


def get_gpu_temp_c() -> int:
    """NVIDIA GPU anlık sıcaklığını (°C) okur; okunamazsa 0 döndürür."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            timeout=2,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return int(out.decode("utf-8").strip().splitlines()[0])
    except Exception:
        return 0


def build_dataloaders(
    processed_dir: Path,
    batch_size: int = 48,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Windows'ta num_workers > 0 her DataLoader için ayrı Python+CUDA süreci açarak
    pagefile.sys (sanal bellek) üzerinde 12-20 GB geçici disk alanı tüketir ve CPU'yu ısıtır.
    num_workers=0 ile ekstra disk tüketimi 0 MB olur.
    """
    train_ds = MPIIArmDataset(processed_dir, split="train", augment=True)
    val_ds = MPIIArmDataset(processed_dir, split="val", augment=False)
    test_ds = MPIIArmDataset(processed_dir, split="test", augment=False)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    arch: str,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    all_preds: List[np.ndarray] = []
    all_gts: List[np.ndarray] = []

    use_amp = device.type == "cuda"
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        gt_coords = batch["coords_norm"].to(device, non_blocking=True)
        gt_heatmaps = batch["heatmaps"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            if arch == "baseline":
                pred_coords = model(imgs)
                loss = criterion(pred_coords, gt_coords)
            else:
                pred_hm = model(imgs)
                loss = criterion(pred_hm, gt_heatmaps)
                pred_coords, _ = decode_heatmaps_soft_argmax(pred_hm.float())

        bsz = imgs.size(0)
        total_loss += float(loss.item()) * bsz
        total_count += bsz
        all_preds.append(pred_coords.float().cpu().numpy())
        all_gts.append(gt_coords.float().cpu().numpy())

    preds_np = np.concatenate(all_preds, axis=0)
    gts_np = np.concatenate(all_gts, axis=0)
    metrics = compute_pose_metrics(preds_np, gts_np, image_size=256)
    avg_loss = total_loss / max(total_count, 1)
    return avg_loss, metrics


def train_single_architecture(
    arch: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    output_dir: Path,
    max_gpu_temp: int = 79,
    batch_pause_ms: float = 14.0,
) -> Dict:
    """Tek bir mimariyi (baseline veya heatmap) laptop sıcaklık korumalı ve kaldığı yerden devam destekli eğitir."""
    print(f"\n{'=' * 76}")
    title = "MODEL 1: BASELINE KOORDINAT REGRESYON CNN (MobileNetV2 + FC)" if arch == "baseline" else "MODEL 2: ENCODER-DECODER HEATMAP CNN (ResNet18 + 3x Deconv)"
    print(f"  EGITIM BASLIYOR -> {title}")
    print(f"  Cihaz: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | Epoch: {epochs} | Sicaklik Limiti: {max_gpu_temp} C")
    print(f"{'=' * 76}")

    if arch == "baseline":
        model = BaselineCoordCNN(num_joints=3, pretrained=True).to(device)
        criterion = nn.SmoothL1Loss(beta=0.04)
        param_groups = [
            {"params": model.features.parameters(), "lr": lr * 0.35},
            {"params": model.spatial_reduce.parameters(), "lr": lr},
            {"params": model.regressor.parameters(), "lr": lr},
        ]
    else:
        model = EncoderDecoderHeatmapCNN(num_joints=3, pretrained=True).to(device)
        criterion = nn.MSELoss()
        param_groups = [
            {"params": model.encoder.parameters(), "lr": lr * 0.35},
            {"params": model.decoder.parameters(), "lr": lr},
            {"params": model.head.parameters(), "lr": lr},
        ]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.03)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_pck02": [],
        "val_pck05": [],
        "val_pixel_err": [],
    }

    best_pck02 = -1.0
    start_epoch = 1
    ckpt_path = output_dir / f"best_{arch}_cnn.pth"
    resume_path = output_dir / f"resume_{arch}_cnn.pth"

    if resume_path.exists():
        st = torch.load(str(resume_path), map_location=device, weights_only=False)
        model.load_state_dict(st["model_state_dict"])
        optimizer.load_state_dict(st["optimizer_state_dict"])
        scheduler.load_state_dict(st["scheduler_state_dict"])
        history = st["history"]
        best_pck02 = float(st["best_pck02"])
        start_epoch = int(st["epoch"]) + 1
        print(f"  [DEVAM] Kaldigi yerden devam ediliyor: Epoch {start_epoch}/{epochs} (En iyi PCK@0.2: %{best_pck02:.2f})")
    elif ckpt_path.exists():
        st = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        if int(st.get("epoch", 0)) < epochs:
            model.load_state_dict(st["model_state_dict"])
            start_epoch = int(st["epoch"]) + 1
            best_pck02 = float(st["val_metrics"]["pck_at_0.2"])
            for _ in range(start_epoch - 1):
                scheduler.step()
            print(f"  [DEVAM] Mevcut en iyi kayittan devam ediliyor: Epoch {start_epoch}/{epochs} (PCK@0.2: %{best_pck02:.2f})")

    pause_sec = max(0.0, batch_pause_ms / 1000.0)

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0

        for step_idx, batch in enumerate(train_loader):
            imgs = batch["image"].to(device, non_blocking=True)
            gt_coords = batch["coords_norm"].to(device, non_blocking=True)
            gt_heatmaps = batch["heatmaps"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                if arch == "baseline":
                    preds = model(imgs)
                    loss = criterion(preds, gt_coords)
                else:
                    pred_hm = model(imgs)
                    loss = criterion(pred_hm, gt_heatmaps)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bsz = imgs.size(0)
            running_loss += float(loss.item()) * bsz
            seen += bsz

            # Laptop GPU termal dengeleme (mikro mola + periyodik sıcaklık kontrolü)
            if use_amp and pause_sec > 0.0:
                time.sleep(pause_sec)
            if use_amp and max_gpu_temp > 0 and (step_idx + 1) % 75 == 0:
                temp_c = get_gpu_temp_c()
                if temp_c >= max_gpu_temp:
                    while temp_c > (max_gpu_temp - 3):
                        time.sleep(2.0)
                        temp_c = get_gpu_temp_c()

        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        val_loss, val_metrics = evaluate_model(model, arch, val_loader, criterion, device)
        dt = time.perf_counter() - t0
        gpu_temp = get_gpu_temp_c() if use_amp else 0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_pck02"].append(val_metrics["pck_at_0.2"])
        history["val_pck05"].append(val_metrics["pck_at_0.5"])
        history["val_pixel_err"].append(val_metrics["mean_pixel_error"])

        is_best = val_metrics["pck_at_0.2"] > best_pck02
        if is_best:
            best_pck02 = val_metrics["pck_at_0.2"]
            torch.save(
                {
                    "arch": arch,
                    "epoch": epoch,
                    "image_size": 256,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                },
                str(ckpt_path),
            )

        # Her epoch sonunda kaldığı yerden devam kaydını güncelle
        torch.save(
            {
                "arch": arch,
                "epoch": epoch,
                "best_pck02": best_pck02,
                "history": history,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            },
            str(resume_path),
        )

        star = " *BEST*" if is_best else ""
        temp_str = f" | GPU:{gpu_temp}C" if gpu_temp > 0 else ""
        print(
            f"  Epoch [{epoch:02d}/{epochs:02d}] ({dt:4.1f}s{temp_str}) | "
            f"Train:{train_loss:.5f} | Val:{val_loss:.5f} | "
            f"PCK@0.2: %{val_metrics['pck_at_0.2']:5.2f} | PCK@0.5: %{val_metrics['pck_at_0.5']:5.2f} | "
            f"MAE: {val_metrics['mean_pixel_error']:5.2f}px{star}"
        )

    # En iyi modeli yükleyip bağımsız Test seti üzerinde nihai skoru ölç
    best_ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_metrics = evaluate_model(model, arch, test_loader, criterion, device)

    print(f"\n  >>> [{arch.upper()}] TEST SETI NIHAI SONUCLARI:")
    print(
        f"      PCK@0.2: %{test_metrics['pck_at_0.2']:.2f}  |  "
        f"PCK@0.5: %{test_metrics['pck_at_0.5']:.2f}  |  "
        f"Ortalama Piksel Hatasi (MAE): {test_metrics['mean_pixel_error']:.2f} px"
    )

    return {
        "arch": arch,
        "checkpoint": str(ckpt_path),
        "history": history,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
    }


def save_comparison_plots(results: Dict[str, Dict], output_dir: Path) -> None:
    """Sunum Slayt 7-8 için Model 1 vs Model 2 eğitim eğrilerini ve metrik karşılaştırmasını çizer."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)

    colors = {"baseline": "#E67E22", "heatmap": "#2980B9"}
    labels = {
        "baseline": "Model 1: Baseline Regresyon CNN",
        "heatmap": "Model 2: Encoder-Decoder Heatmap CNN",
    }

    for arch, res in results.items():
        hist = res["history"]
        ep = np.arange(1, len(hist["train_loss"]) + 1)
        # 1. Doğrulama PCK@0.2 Başarım Eğrisi
        axes[0].plot(ep, hist["val_pck02"], label=labels[arch], color=colors[arch], linewidth=2.3)
        # 2. Ortalama Piksel Hatası (MAE) Eğrisi
        axes[1].plot(ep, hist["val_pixel_err"], label=labels[arch], color=colors[arch], linewidth=2.3)
        # 3. Normalize Eğitim Kaybı (Başlangıca göre oran, iki farklı loss fonksiyonunu aynı eksende görmek için)
        norm_loss = np.array(hist["train_loss"]) / max(hist["train_loss"][0], 1e-8)
        axes[2].plot(ep, norm_loss, label=f"{labels[arch]} (Train)", color=colors[arch], linewidth=2.2)

    axes[0].set_title("Dogrulama Basarimi — PCK@0.2 (%)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("PCK@0.2 (%) - Yuksek Daha Iyi")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Ortalama Piksel Hatasi — MAE (256x256)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Hata (Piksel) - Dusuk Daha Iyi")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    axes[2].set_title("Bagil Egitim Kaybi Dususu (Loss / Loss_0)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Bagil Kayip Orani")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(output_dir / "training_curves_comparison.png")
    plt.close(fig)


@torch.no_grad()
def save_qualitative_test_grid(
    processed_dir: Path,
    output_dir: Path,
    device: torch.device,
) -> None:
    """Test setinden gerçek fotoğraflar üzerinde Gerçek (Yeşil), Baseline (Turuncu) ve Heatmap CNN (Mavi) karşılaştırması."""
    base_ckpt = output_dir / "best_baseline_cnn.pth"
    hm_ckpt = output_dir / "best_heatmap_cnn.pth"
    if not hm_ckpt.exists():
        return

    hm_model = EncoderDecoderHeatmapCNN(num_joints=3, pretrained=False).to(device)
    hm_model.load_state_dict(torch.load(str(hm_ckpt), map_location=device, weights_only=False)["model_state_dict"])
    hm_model.eval()

    base_model = None
    if base_ckpt.exists():
        base_model = BaselineCoordCNN(num_joints=3, pretrained=False).to(device)
        base_model.load_state_dict(torch.load(str(base_ckpt), map_location=device, weights_only=False)["model_state_dict"])
        base_model.eval()

    test_ds = MPIIArmDataset(processed_dir, split="test", augment=False)
    n_show = min(6, len(test_ds))
    indices = np.linspace(0, len(test_ds) - 1, n_show, dtype=int)

    cards = []
    for idx in indices:
        item = test_ds[int(idx)]
        img_t = item["image"].unsqueeze(0).to(device)
        gt_px = item["coords_norm"].numpy() * 256.0

        pred_hm = hm_model(img_t)
        hm_coords_t, _ = decode_heatmaps_soft_argmax(pred_hm)
        hm_px = hm_coords_t[0].cpu().numpy() * 256.0

        img_np = np.transpose(item["image"].numpy(), (1, 2, 0))
        img_rgb = np.clip((img_np * IMAGENET_STD + IMAGENET_MEAN) * 255.0, 0, 255).astype(np.uint8)
        vis = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        def _draw_arm(canvas: np.ndarray, pts_arr: np.ndarray, color: Tuple[int, int, int], thickness: int) -> None:
            p0, p1, p2 = [tuple(np.round(p).astype(int)) for p in pts_arr]
            cv2.line(canvas, p0, p1, color, thickness, cv2.LINE_AA)
            cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)
            for p in (p0, p1, p2):
                cv2.circle(canvas, p, 4, color, -1, cv2.LINE_AA)

        # Yeşil: Ground Truth, Turuncu: Model 1 Baseline, Açık Mavi: Model 2 Heatmap
        _draw_arm(vis, gt_px, (60, 230, 80), 2)
        if base_model is not None:
            base_px = base_model(img_t)[0].cpu().numpy() * 256.0
            _draw_arm(vis, base_px, (30, 140, 255), 2)
        _draw_arm(vis, hm_px, (255, 220, 40), 2)

        # Sağ tarafa 3 eklemin birleşik 2D ısı haritasını ekle
        hm_combined = np.clip(pred_hm[0].cpu().numpy().max(axis=0), 0.0, 1.0)
        hm_u8 = cv2.resize((hm_combined * 255.0).astype(np.uint8), (256, 256), interpolation=cv2.INTER_CUBIC)
        hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
        hm_blend = cv2.addWeighted(vis, 0.45, hm_color, 0.55, 0)

        pair = np.vstack([vis, hm_blend])
        cards.append(pair)

    grid = np.hstack(cards)
    # Üst açıklama bandı
    banner = np.full((42, grid.shape[1], 3), (24, 28, 36), dtype=np.uint8)
    cv2.putText(
        banner,
        "TEST SETI KARSILASTIRMASI -> Yesil: Gercek Etiket (GT)  |  Turuncu: Model 1 (Baseline)  |  Sari-Mavi: Model 2 (Heatmap CNN)  |  Alt Satir: Tahmin Edilen 2D Isi Haritalari",
        (16, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 240, 250),
        1,
        cv2.LINE_AA,
    )
    final_img = np.vstack([banner, grid])
    cv2.imwrite(str(output_dir / "test_predictions_comparison.png"), final_img)


def main() -> None:
    parser = argparse.ArgumentParser(description="MPII Kol Eklemi Tespiti — CNN Model Egitimi")
    parser.add_argument("--data-dir", type=str, default="data/processed/mpii", help="Islenmis veri klasoru")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Model ve grafik cikti klasoru")
    parser.add_argument("--model", choices=["both", "baseline", "heatmap"], default="both", help="Egitilecek model")
    parser.add_argument("--epochs", type=int, default=20, help="Epoch sayisi (varsayilan: 20)")
    parser.add_argument("--batch-size", type=int, default=48, help="Batch boyutu (RTX 4050 icin 48 idealdir)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Baslangic ogrenme orani")
    parser.add_argument("--workers", type=int, default=0, help="Windows'ta pagefile sismesini onlemek icin 0 onerilir")
    parser.add_argument("--max-temp", type=int, default=79, help="Laptop GPU ust sicaklik korumasi (C)")
    parser.add_argument("--pause-ms", type=float, default=14.0, help="Batch arasi termal dinlenme suresi (ms)")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processed_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = build_dataloaders(
        processed_dir=processed_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
    )
    print(
        f"[VERI SETI] Train: {len(train_loader.dataset)} | "
        f"Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)} ornek yuklendi."
    )

    archs = ["baseline", "heatmap"] if args.model == "both" else [args.model]
    results: Dict[str, Dict] = {}

    for arch in archs:
        results[arch] = train_single_architecture(
            arch=arch,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
            output_dir=output_dir,
            max_gpu_temp=args.max_temp,
            batch_pause_ms=args.pause_ms,
        )

    summary_path = output_dir / "metrics_comparison.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    save_comparison_plots(results, output_dir)
    save_qualitative_test_grid(processed_dir, output_dir, device)

    print(f"\n{'=' * 72}")
    print("  EGITIM VE KARSILASTIRMA TAMAMLANDI!")
    for arch, res in results.items():
        tm = res["test_metrics"]
        print(
            f"  -> {arch.upper():<10} | PCK@0.2: %{tm['pck_at_0.2']:5.2f} | "
            f"PCK@0.5: %{tm['pck_at_0.5']:5.2f} | MAE: {tm['mean_pixel_error']:5.2f} px | "
            f"Kayit: {res['checkpoint']}"
        )
    print(f"  -> Grafikler : {output_dir / 'training_curves_comparison.png'}")
    print(f"  -> Gorseller : {output_dir / 'test_predictions_comparison.png'}")
    print(f"{'=' * 72}\n")


if __name__ == "__main__":
    main()
