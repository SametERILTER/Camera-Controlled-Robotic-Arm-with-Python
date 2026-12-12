"""
2D Pose Estimation Akademik Değerlendirme Metrikleri
----------------------------------------------------
1. PCK (Percentage of Correct Keypoints):
   Tahmin edilen eklemin gerçek ekleme olan Öklid uzaklığının, referans uzunluğun
   (üst vücut kutu boyutu veya omuz-bilek ölçeği) belirli bir oranından (alpha) küçük olma yüzdesi.
   - PCK@0.05 (256px görüntüde ~12.8 px tolerans - hassas eşik)
   - PCK@0.10 (256px görüntüde ~25.6 px tolerans - orta eşik)
   - PCK@0.20 (standart üst gövde / torso ölçekli PCK@0.2 eşiği)

2. MAE / MPJPE (Mean Per-Joint Pixel Error):
   256x256 görüntü uzayında tahmin edilen ve gerçek eklemler arasındaki ortalama piksel hatası (Öklid mesafesi).
"""

from __future__ import annotations

from typing import Dict
import numpy as np


JOINT_NAMES = ("Omuz", "Dirsek", "Bilek")


def compute_pose_metrics(
    pred_norm: np.ndarray,
    gt_norm: np.ndarray,
    image_size: int = 256,
) -> Dict[str, float]:
    """
    pred_norm : (N, 3, 2) [0, 1] aralığında tahmin edilen (x, y) koordinatları
    gt_norm   : (N, 3, 2) [0, 1] aralığında gerçek (ground-truth) (x, y) koordinatları
    image_size: Piksel hatasının hesaplanacağı giriş boyutu (varsayılan: 256)
    """
    pred_px = pred_norm * float(image_size)
    gt_px = gt_norm * float(image_size)

    # Her örnek ve her eklem için Öklid piksel hatası: (N, 3)
    dists_px = np.linalg.norm(pred_px - gt_px, axis=-1)

    # Üst kol + ön kol referans uzunluğu (PCKh / Torso-benzeri dinamik ölçek, minimum 64 px)
    upper_len = np.linalg.norm(gt_px[:, 1] - gt_px[:, 0], axis=-1)
    fore_len = np.linalg.norm(gt_px[:, 2] - gt_px[:, 1], axis=-1)
    arm_ref = np.maximum((upper_len + fore_len) * 0.5, 50.0)[:, None]  # (N, 1)

    pck_arm_02 = float(np.mean(dists_px <= 0.20 * arm_ref) * 100.0)
    pck_arm_05 = float(np.mean(dists_px <= 0.50 * arm_ref) * 100.0)
    pck_15px = float(np.mean(dists_px <= 15.0) * 100.0)

    metrics: Dict[str, float] = {
        "mean_pixel_error": float(np.mean(dists_px)),
        "pck_at_0.2": pck_arm_02,
        "pck_at_0.5": pck_arm_05,
        "pck_15px": pck_15px,
    }

    for idx, name in enumerate(JOINT_NAMES):
        metrics[f"err_px_{name.lower()}"] = float(np.mean(dists_px[:, idx]))
        metrics[f"pck02_{name.lower()}"] = float(np.mean(dists_px[:, idx] <= 0.20 * arm_ref[:, 0]) * 100.0)

    return metrics
