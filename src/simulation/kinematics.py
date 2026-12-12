"""
2D Eklem Koordinatlarından 3D Robot Kol Açılarına Geçiş (Kinematik + EMA Filtresi)
---------------------------------------------------------------------------------
CNN modelinin (veya test arayüzünün) ürettiği 2D piksel noktaları:
  - P_o = (x_o, y_o) : Omuz (Shoulder)
  - P_d = (x_d, y_d) : Dirsek (Elbow)
  - P_b = (x_b, y_b) : Bilek (Wrist)

Hesaplanan Motor Açıları (Derece):
  1. Omuz Motoru Açısı (theta_omuz)   : Omuz->Dirsek vektörünün (v1 = P_d - P_o) yatay eksenle yaptığı açı (arctan2).
  2. Dirsek Motoru Açısı (theta_dirsek): v1 ile Dirsek->Bilek vektörü (v2 = P_b - P_d) arasındaki bükülme açısı (arccos / kosinüs teoremi).
  3. Taban Dönüş Açısı (theta_taban)  : Bileğin omuza ve ROI merkezine göre yatay uzanım oranının ölçeklenmesi.
  4. EMA Titreme Önleme Filtresi      : theta_yeni = alpha * theta_eski + (1 - alpha) * theta_tahmin (varsayılan 0.7 / 0.3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


@dataclass
class KinematicResult:
    """Ham ve filtrelenmiş kinematik açı çıktılarını bir arada tutar."""

    base_yaw: float          # Robot taban açısı (-90 .. +90 derece)
    shoulder_pitch: float    # Robot omuz açısı (-35 .. +105 derece)
    elbow_pitch: float       # Robot dirsek bükülme açısı (-20 .. +135 derece)
    servo_base_180: float    # Arduino uyumlu 0..180 derece taban karşılığı
    interior_elbow: float    # İnsan kolu iç dirsek açısı (180 - bükülme, derece)
    shoulder_elev: float     # İnsan üst kolunun yatayla yaptığı açı (derece)


class EMAJointFilter:
    """
    Üstel Hareketli Ortalama (Exponential Moving Average) Filtresi:
        theta_yeni = decay * theta_eski + (1 - decay) * theta_tahmin
    Varsayılan: decay = 0.70  ->  0.7 * eski + 0.3 * tahmin
    """

    def __init__(self, decay: float = 0.70) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError("decay (eski ağırlığı) [0.0, 1.0) aralığında olmalıdır.")
        self.decay = float(decay)
        self.enabled: bool = True
        self._state: Optional[Dict[str, float]] = None

    def reset(self) -> None:
        self._state = None

    def update(self, raw_angles: Dict[str, float]) -> Dict[str, float]:
        if not self.enabled or self._state is None:
            self._state = {k: float(v) for k, v in raw_angles.items()}
            return dict(self._state)

        alpha_old = self.decay
        alpha_new = 1.0 - self.decay
        for k, val in raw_angles.items():
            prev = self._state.get(k, float(val))
            self._state[k] = alpha_old * prev + alpha_new * float(val)
        return dict(self._state)


class ArmKinematicsMapper:
    """2D (Omuz, Dirsek, Bilek) piksel koordinatlarını 3D robot kol açılarına dönüştürür."""

    def __init__(self, ema_decay: float = 0.70) -> None:
        self.ema = EMAJointFilter(decay=ema_decay)

    def reset(self) -> None:
        self.ema.reset()

    def keypoints_to_angles(
        self,
        shoulder_xy: Tuple[float, float] | np.ndarray,
        elbow_xy: Tuple[float, float] | np.ndarray,
        wrist_xy: Tuple[float, float] | np.ndarray,
        roi_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[KinematicResult, KinematicResult]:
        """
        2D piksel koordinatlarından (ham_sonuc, ema_filtreli_sonuc) ikilisini döndürür.

        İnsan-Dostu 2B Ters Kinematik (Planar IK) Eşlemesi:
          - Bileğin X konumu (sağ/sol) -> Robot Taban Dönüşü (base_yaw: -85°..+85°)
          - Bileğin ROI içindeki Y yüksekliği -> Robot Kıskaç Yüksekliği (Z: masa üstü..yukarı)
          - Kolun açıklığı / dirsek düzlüğü -> Robot İleri Uzanım Mesafesi (R: 0.20m..0.38m)
        Böylece robot kol asla kendi içine/arkasına katlanmaz ve elinizi doğrudan takip eder.
        """
        p_o = np.asarray(shoulder_xy, dtype=np.float64)
        p_d = np.asarray(elbow_xy, dtype=np.float64)
        p_b = np.asarray(wrist_xy, dtype=np.float64)

        v1 = p_d - p_o
        v2 = p_b - p_d
        len_v1 = float(np.linalg.norm(v1))
        len_v2 = float(np.linalg.norm(v2))
        total_arm_len = max(len_v1 + len_v2, 50.0)

        # İnsan kolu dirsek bükülme açısı (telemetri & uzanım hesabı için)
        if len_v1 < 1e-4 or len_v2 < 1e-4:
            flexion_deg = 0.0
        else:
            cos_theta = float(np.clip(np.dot(v1, v2) / (len_v1 * len_v2), -1.0, 1.0))
            flexion_deg = float(np.rad2deg(np.arccos(cos_theta)))
        interior_elbow_deg = 180.0 - flexion_deg
        shoulder_elev_deg = float(np.rad2deg(np.arctan2(-(v1[1]), abs(v1[0]) + 1e-6)))

        # 1. Taban Dönüş Açısı (base_yaw): Bileğin yatay konumu (-85° .. +85°)
        if roi_box is not None:
            x1, y1, x2, y2 = roi_box
            roi_w = max(float(x2 - x1), 100.0)
            roi_h = max(float(y2 - y1), 100.0)
            roi_cx = 0.5 * (x1 + x2)
            rel_x = (p_b[0] - roi_cx) / (0.34 * roi_w)
            # Elin yüksekliği: üstte = 1.0 (yukarı), altta = 0.0 (masaya yakın)
            # Pratik kullanım aralığı: ROI'nin %20 üstünden %82 altına kadar
            height_norm = float(np.clip(1.0 - (p_b[1] - (y1 + 0.18 * roi_h)) / (0.64 * roi_h), 0.0, 1.0))
        else:
            rel_x = (p_b[0] - p_o[0]) / (0.65 * total_arm_len)
            height_norm = float(np.clip(0.5 + (p_o[1] - p_b[1]) / (0.90 * total_arm_len), 0.0, 1.0))

        raw_base_yaw = float(np.clip(rel_x * 85.0, -85.0, 85.0))

        # 2. İleri Uzanım (reach_m): Omuz-Bilek mesafe oranı (bükük kol -> 0.21m, açık kol -> 0.37m)
        reach_ratio = float(np.clip(np.linalg.norm(p_b - p_o) / total_arm_len, 0.25, 1.0))
        r_target = 0.20 + 0.17 * ((reach_ratio - 0.25) / 0.75)  # [0.20m .. 0.37m]
        # Hedef yükseklik (omuz mafsalı z=0.085m referansına göre): altta -0.02m (küp hizası), üstte +0.28m
        z_target = -0.01 + 0.28 * height_norm

        # 3. 2-Eklem Düzlemsel Ters Kinematik (L1=0.24m, L2=0.21m; 0°=dik yukarı, +90°=yatay ileri)
        l1, l2 = 0.24, 0.21
        d_sq = r_target**2 + z_target**2
        d = float(np.sqrt(d_sq))
        max_d = l1 + l2 - 0.015
        min_d = abs(l1 - l2) + 0.02
        if d > max_d:
            scale_d = max_d / d
            r_target *= scale_d
            z_target *= scale_d
            d = max_d
            d_sq = d * d
        elif d < min_d:
            scale_d = min_d / max(d, 1e-6)
            r_target *= scale_d
            z_target *= scale_d
            d = min_d
            d_sq = d * d

        # Dirsek bükülme açısı (kosinüs teoremi: 0° = düz, + = ileri/aşağı bükülme)
        cos_elbow = float(np.clip((d_sq - l1**2 - l2**2) / (2.0 * l1 * l2), -1.0, 1.0))
        raw_elbow_pitch = float(np.clip(np.rad2deg(np.arccos(cos_elbow)), 10.0, 125.0))

        # Omuz açısı (dikey +Z ekseninden ileri +X eksenine doğru açı)
        phi_target = float(np.arctan2(r_target, z_target))  # 0 = dik yukarı, pi/2 = yatay ileri
        cos_alpha = float(np.clip((l1**2 + d_sq - l2**2) / (2.0 * l1 * d), -1.0, 1.0))
        alpha_tri = float(np.arccos(cos_alpha))
        # Dirsek-yukarı (elbow-up) konfigürasyonu: omuz daha geride, dirsek masaya çarpmaz!
        raw_shoulder_pitch = float(np.clip(np.rad2deg(phi_target - alpha_tri), -28.0, 95.0))

        raw_dict = {
            "base_yaw": raw_base_yaw,
            "shoulder_pitch": raw_shoulder_pitch,
            "elbow_pitch": raw_elbow_pitch,
        }
        filt_dict = self.ema.update(raw_dict)

        raw_res = KinematicResult(
            base_yaw=raw_base_yaw,
            shoulder_pitch=raw_shoulder_pitch,
            elbow_pitch=raw_elbow_pitch,
            servo_base_180=float(np.clip(raw_base_yaw + 90.0, 0.0, 180.0)),
            interior_elbow=interior_elbow_deg,
            shoulder_elev=shoulder_elev_deg,
        )
        filt_res = KinematicResult(
            base_yaw=filt_dict["base_yaw"],
            shoulder_pitch=filt_dict["shoulder_pitch"],
            elbow_pitch=filt_dict["elbow_pitch"],
            servo_base_180=float(np.clip(filt_dict["base_yaw"] + 90.0, 0.0, 180.0)),
            interior_elbow=180.0 - filt_dict["elbow_pitch"],
            shoulder_elev=shoulder_elev_deg,
        )
        return raw_res, filt_res
