"""
MPII 256x256 Üst Vücut Kol Eklemi PyTorch Dataset Sınıfı
--------------------------------------------------------
Hem Model 1 (Doğrudan (x, y) Regresyon CNN) hem de Model 2 (64x64 2D Gauss Heatmap CNN)
için aynı anda hedef tensörleri ve gerçekçi kamera veri çoğaltma (Data Augmentation) işlemlerini üretir.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List, Tuple
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

# Windows DataLoader çoklu işlem (multiprocessing) işçilerinde OpenCV iç iş parçacığı çakışmasını önler
cv2.setNumThreads(0)


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def generate_gaussian_heatmaps(
    coords_norm: np.ndarray,
    heatmap_size: int = 64,
    sigma: float = 2.0,
) -> np.ndarray:
    """
    [0, 1] aralığındaki (J, 2) normalize koordinatlardan (J, H, W) boyutunda 2B Gauss ısı haritası üretir.
    decode_heatmaps_soft_argmax ile sıfır alt-piksel kayması (zero-bias) olacak şekilde hizalanmıştır.
    """
    num_joints = coords_norm.shape[0]
    h = w = heatmap_size
    heatmaps = np.zeros((num_joints, h, w), dtype=np.float32)

    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)

    denom = 2.0 * (sigma**2)
    for j in range(num_joints):
        mu_x = float(coords_norm[j, 0]) * w - 0.5
        mu_y = float(coords_norm[j, 1]) * h - 0.5
        dist_sq = (grid_x - mu_x) ** 2 + (grid_y - mu_y) ** 2
        heatmaps[j] = np.exp(-dist_sq / denom)

    return heatmaps


class MPIIArmDataset(Dataset):
    """Kırpılmış 256x256 MPII üst gövde görsellerini ve 3 kol eklemi etiketini yükler."""

    def __init__(
        self,
        processed_dir: Path | str,
        split: str = "train",
        image_size: int = 256,
        heatmap_size: int = 64,
        sigma: float = 2.0,
        augment: bool = False,
    ) -> None:
        self.processed_dir = Path(processed_dir).resolve()
        self.images_dir = self.processed_dir / "images"
        self.split = split
        self.image_size = image_size
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.augment = augment

        ann_path = self.processed_dir / f"annotations_{split}.json"
        if not ann_path.exists():
            raise FileNotFoundError(f"Etiket dosyası bulunamadı: {ann_path}")

        with open(ann_path, "r", encoding="utf-8") as f:
            self.samples: List[Dict] = json.load(f)

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_augmentation(
        self,
        img_rgb: np.ndarray,
        joints_px: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Gerçek webcam koşullarına uyum için ölçek, döndürme, öteleme ve ışık çoğaltması."""
        h, w = img_rgb.shape[:2]

        # 1. Geometrik Affine Dönüşüm (Döndürme + Ölçek + Öteleme)
        angle = float(np.random.uniform(-22.0, 22.0))
        scale = float(np.random.uniform(0.85, 1.15))
        tx = float(np.random.uniform(-0.09, 0.09) * w)
        ty = float(np.random.uniform(-0.09, 0.09) * h)

        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty

        ones = np.ones((joints_px.shape[0], 1), dtype=np.float32)
        pts_h = np.hstack([joints_px, ones])  # (3, 3)
        new_joints = (mat @ pts_h.T).T.astype(np.float32)

        # Dönüşüm sonrası tüm eklemler güvenli çerçeve içindeyse uygula
        margin = 6.0
        if np.all(new_joints >= margin) and np.all(new_joints <= (w - margin)):
            img_rgb = cv2.warpAffine(
                img_rgb,
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            joints_px = new_joints

        # 2. Fotometrik (Işık / Kontrast / Hafif Bulanıklık) Çoğaltma
        img_f = img_rgb.astype(np.float32)
        alpha = float(np.random.uniform(0.80, 1.20))  # Kontrast
        beta = float(np.random.uniform(-22.0, 22.0))  # Parlaklık
        # Kanal bazlı hafif beyaz dengesi değişimi (farklı oda ışıkları için)
        ch_gain = np.random.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
        img_f = np.clip(img_f * alpha * ch_gain + beta, 0.0, 255.0)
        img_rgb = img_f.astype(np.uint8)

        if np.random.rand() < 0.15:
            img_rgb = cv2.GaussianBlur(img_rgb, (3, 3), 0.6)

        return img_rgb, joints_px

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.samples[idx]
        img_path = self.images_dir / rec["file"]
        img_rgb = None
        for _ in range(3):
            try:
                with Image.open(img_path) as pil_im:
                    img_rgb = np.asarray(pil_im.convert("RGB"), dtype=np.uint8).copy()
                break
            except OSError:
                time.sleep(0.01)
        if img_rgb is None:
            img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise RuntimeError(f"Görsel okunamadı: {img_path}")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if img_rgb.shape[0] != self.image_size or img_rgb.shape[1] != self.image_size:
            scale_x = self.image_size / img_rgb.shape[1]
            scale_y = self.image_size / img_rgb.shape[0]
            img_rgb = cv2.resize(img_rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        else:
            scale_x = scale_y = 1.0

        joints_px = np.array(rec["joints_px"], dtype=np.float32)
        joints_px[:, 0] *= scale_x
        joints_px[:, 1] *= scale_y

        if self.augment:
            img_rgb, joints_px = self._apply_augmentation(img_rgb, joints_px)

        coords_norm = np.clip(joints_px / float(self.image_size), 0.0, 1.0).astype(np.float32)
        heatmaps = generate_gaussian_heatmaps(coords_norm, heatmap_size=self.heatmap_size, sigma=self.sigma)

        img_norm = (img_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_chw = np.transpose(img_norm, (2, 0, 1))

        return {
            "image": torch.from_numpy(img_chw),
            "coords_norm": torch.from_numpy(coords_norm),
            "heatmaps": torch.from_numpy(heatmaps),
        }
