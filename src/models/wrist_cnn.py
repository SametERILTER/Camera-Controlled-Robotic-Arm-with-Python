"""
Bilek Bükülme Açısı (Yukarı / Düz / Aşağı) CNN Modülü — Bilek -> El Kontrolü
----------------------------------------------------------------------------
Dirsek (P_d) -> Bilek (P_b) vektörü boyunca ön kolu yatay eksene hizalayarak
96x96 boyutunda normalize bir bilek-el görüntüsü (Aligned Wrist ROI) çıkarır.
Böylece kullanıcı kolunu hangi açıda veya hangi yönde (sağ/sol) tutarsa tutsun,
ön kol görüntüye her zaman soldan yatay girer ve bileğin yukarı / düz / aşağı
bükülmesi tek bir standartta yüksek doğrulukla tahmin edilir.
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
from typing import Deque, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from src.data.mpii_dataset import IMAGENET_MEAN, IMAGENET_STD


WRIST_CLASS_NAMES = ("YUKARI", "DUZ", "ASAGI")
WRIST_CLASS_ANGLES_DEG = np.array([-60.0, 0.0, 60.0], dtype=np.float64)


def extract_wrist_roi(
    bgr_frame: np.ndarray,
    elbow_xy: Tuple[float, float] | np.ndarray,
    wrist_xy: Tuple[float, float] | np.ndarray,
    out_size: int = 96,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Dirsek -> Bilek eksenini yatay (+x) hizaya döndürerek bilek + el bölgesini
    (out_size x out_size) BGR görsel olarak keser.
    Sol kol (v_x < 0) durumunda görüntüyü dikey aynalamadan önce sola bakan
    vektörü sağa çevirerek 'yukarı bükülme' yönünün her iki kolda da -y (üst)
    olmasını garanti eder.
    """
    h, w = bgr_frame.shape[:2]
    p_d = np.asarray(elbow_xy, dtype=np.float64)
    p_b = np.asarray(wrist_xy, dtype=np.float64)

    v = p_b - p_d
    forearm_len = float(np.linalg.norm(v))
    if forearm_len < 15.0:
        v = np.array([80.0, 0.0], dtype=np.float64)
        forearm_len = 80.0

    # Kırpma merkezi bileğin biraz ilerisinde (el + bilek birlikte kadrajda olsun)
    center = p_b + 0.25 * v
    side = max(forearm_len * 1.65, 190.0)
    scale = float(out_size) / side

    # Ön kol açısı: sol kol (v_x < 0) ise yatay aynalayarak standart sağa bakan forma getir
    is_left_facing = v[0] < 0.0
    ang_deg = math.degrees(math.atan2(v[1], v[0]))

    if is_left_facing:
        # Önce açıyı 180 derece çevirmeden: +x yönüne hizala, sonra dikey çevir ki 'yukarı' üstte kalsın
        rot_mat = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), ang_deg, scale)
        rot_mat[0, 2] += (out_size * 0.5) - float(center[0])
        rot_mat[1, 2] += (out_size * 0.5) - float(center[1])
        aligned = cv2.warpAffine(
            bgr_frame,
            rot_mat,
            (out_size, out_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # v_x < 0 iken ang_deg ~ ±180 olduğundan görüntü baş aşağı döner; dikey flip ile düzelt
        aligned = cv2.flip(aligned, 0)
    else:
        rot_mat = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), ang_deg, scale)
        rot_mat[0, 2] += (out_size * 0.5) - float(center[0])
        rot_mat[1, 2] += (out_size * 0.5) - float(center[1])
        aligned = cv2.warpAffine(
            bgr_frame,
            rot_mat,
            (out_size, out_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    half = int(round(side * 0.5))
    box = (
        max(0, int(round(center[0])) - half),
        max(0, int(round(center[1])) - half),
        min(w, int(round(center[0])) + half),
        min(h, int(round(center[1])) + half),
    )
    return aligned, box


def hand_point_from_wrist_angle(
    elbow_xy: Tuple[float, float] | np.ndarray,
    wrist_xy: Tuple[float, float] | np.ndarray,
    wrist_angle_deg: float,
) -> np.ndarray:
    """
    Tahmin edilen bilek açısından (-60° yukarı .. +60° aşağı) ekranda çizilecek
    4. iskelet noktası olan El konumunu (P_e) üretir.
    """
    p_d = np.asarray(elbow_xy, dtype=np.float64)
    p_b = np.asarray(wrist_xy, dtype=np.float64)
    v2 = p_b - p_d
    fore_len = float(np.linalg.norm(v2))
    hand_len = float(np.clip(fore_len * 0.45, 36.0, 78.0))
    base_ang = math.atan2(v2[1], v2[0])
    # Sağ kol (+x): +açı aşağı (+y) büker; Sol kol (-x): +açı yine aşağı (+y) bükmeli
    side_sign = 1.0 if v2[0] >= 0.0 else -1.0
    hand_ang = base_ang + side_sign * math.radians(wrist_angle_deg)
    return np.array(
        [p_b[0] + hand_len * math.cos(hand_ang), p_b[1] + hand_len * math.sin(hand_ang)],
        dtype=np.float64,
    )


class WristAngleCNN(nn.Module):
    """96x96 hizalanmış bilek görüntüsünden 3 sınıf (Yukarı / Düz / Aşağı) tahmin eden hafif CNN."""

    def __init__(self, num_classes: int = 3, pretrained: bool = True, dropout: float = 0.25) -> None:
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v2(weights=weights)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(1280, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.pool(self.features(x))
        return self.classifier(feat)  # (B, 3) logits


class WristAnglePredictor:
    """Canlı kamera için olasılık ağırlıklı sürekli açı + kayan ortalama destekli bilek tahmincisi."""

    def __init__(self, checkpoint_path: Path | str, device: Optional[str] = None) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Bilek CNN model dosyası bulunamadı: {self.checkpoint_path}")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(str(self.checkpoint_path), map_location=self.device, weights_only=False)
        self.image_size: int = int(ckpt.get("image_size", 96))

        self.model = WristAngleCNN(num_classes=3, pretrained=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self._angle_hist: Deque[float] = deque(maxlen=5)
        self.last_angle_deg: float = 0.0
        self.last_label: str = "DUZ"

    def reset(self) -> None:
        self._angle_hist.clear()
        self.last_angle_deg = 0.0
        self.last_label = "DUZ"

    @torch.inference_mode()
    def predict(self, aligned_wrist_bgr: np.ndarray) -> Tuple[float, str, np.ndarray]:
        """Hizalanmış 96x96 bilek görüntüsünden (yumusatilmis_aci_deg, sinif_adi, olasiliklar) döndürür."""
        rgb = cv2.cvtColor(aligned_wrist_bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != self.image_size or rgb.shape[1] != self.image_size:
            rgb = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)

        norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1))).unsqueeze(0).to(self.device)

        use_amp = self.device.type == "cuda"
        with torch.amp.autocast(device_type=self.device.type, enabled=use_amp):
            logits = self.model(tensor)[0]
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()

        # Beklenen değer (continuous expectation): keskin zıplama olmadan -60°..+60° arası akıcı açı
        raw_angle = float(np.dot(probs, WRIST_CLASS_ANGLES_DEG))
        self._angle_hist.append(raw_angle)
        smooth_angle = float(np.mean(self._angle_hist))
        best_cls = int(np.argmax(probs))

        self.last_angle_deg = smooth_angle
        self.last_label = WRIST_CLASS_NAMES[best_cls]
        return smooth_angle, self.last_label, probs
