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
    shoulder_pitch: float    # Robot omuz açısı (-35 .. +110 derece)
    elbow_pitch: float       # Robot dirsek bükülme açısı (-20 .. +135 derece)
    wrist_pitch: float       # Robot bilek açısı (-100 .. +100 derece)
    servo_base_180: float    # Arduino uyumlu 0..180 derece taban karşılığı
    interior_elbow: float    # İnsan kolu iç dirsek açısı (180 - bükülme, derece)
    shoulder_elev: float     # İnsan üst kolunun yatayla yaptığı açı (derece)
    shoulder_roll: float = 0.0  # İnsansı omuz iç/dış dönüş açısı (derece)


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


class OneEuroJointFilter:
    """
    One-Euro Filtresi (Casiez et al.):
      - Yavaş/sabit harekette düşük kesim frekansı (min_cutoff) ile titremeyi yok eder.
      - Hızlı harekette hız katsayısı (beta) ile kesim frekansını yükseltip gecikmeyi önler.
    """

    def __init__(self, min_cutoff: float = 0.85, beta: float = 0.035, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[Dict[str, float]] = None
        self._dx_prev: Optional[Dict[str, float]] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * np.pi * max(cutoff, 1e-4))
        return float(1.0 / (1.0 + tau / max(dt, 1e-4)))

    def update(self, raw_angles: Dict[str, float], dt: float = 1.0 / 30.0) -> Dict[str, float]:
        if self._x_prev is None or self._dx_prev is None:
            self._x_prev = {k: float(v) for k, v in raw_angles.items()}
            self._dx_prev = {k: 0.0 for k in raw_angles}
            return dict(self._x_prev)

        dt = float(np.clip(dt, 1e-3, 0.25))
        a_d = self._alpha(self.d_cutoff, dt)
        out: Dict[str, float] = {}
        for k, val in raw_angles.items():
            x = float(val)
            x_prev = self._x_prev.get(k, x)
            dx_prev = self._dx_prev.get(k, 0.0)
            dx = (x - x_prev) / dt
            dx_hat = a_d * dx + (1.0 - a_d) * dx_prev
            cutoff = self.min_cutoff + self.beta * abs(dx_hat)
            a = self._alpha(cutoff, dt)
            x_hat = a * x + (1.0 - a) * x_prev
            self._x_prev[k] = x_hat
            self._dx_prev[k] = dx_hat
            out[k] = x_hat
        return out


class ArmKinematicsMapper:
    """
    2D eklem koordinatlarını 3D robot kol açılarına dönüştürür.
    """

    def __init__(self, ema_decay: float = 0.70, yaw_source: str = "WRIST") -> None:
        self.ema = EMAJointFilter(decay=ema_decay)
        self.one_euro = OneEuroJointFilter(min_cutoff=0.45, beta=0.008, d_cutoff=1.0)
        self.yaw_source: str = yaw_source.upper()  # "WRIST" (bilek X, varsayilan) veya "SHOULDER" (omuz X)
        self.calib_center_x: Optional[float] = None
        self.calib_center_y: Optional[float] = None
        self.calib_arm_len: Optional[float] = None

    def reset(self) -> None:
        self.ema.reset()
        self.one_euro.reset()
        self._target_state_reset()

    def calibrate_center(
        self,
        wrist_xy: Tuple[float, float] | np.ndarray,
        shoulder_xy: Optional[Tuple[float, float] | np.ndarray] = None,
        elbow_xy: Optional[Tuple[float, float] | np.ndarray] = None,
    ) -> None:
        """Mevcut omuz/bilek konumunu 0° merkez ve (varsa) kol uzunluğunu ölçek referansı olarak kaydeder."""
        p_b = np.asarray(wrist_xy, dtype=np.float64)
        if self.yaw_source == "SHOULDER" and shoulder_xy is not None:
            p_o_ref = np.asarray(shoulder_xy, dtype=np.float64)
            self.calib_center_x = float(p_o_ref[0])
        else:
            self.calib_center_x = float(p_b[0])
        self.calib_center_y = float(p_b[1])
        if shoulder_xy is not None and elbow_xy is not None:
            p_o = np.asarray(shoulder_xy, dtype=np.float64)
            p_d = np.asarray(elbow_xy, dtype=np.float64)
            arm_len = float(np.linalg.norm(p_d - p_o) + np.linalg.norm(p_b - p_d))
            if arm_len >= 60.0:
                self.calib_arm_len = arm_len

    def clear_calibration(self) -> None:
        self.calib_center_x = None
        self.calib_center_y = None
        self.calib_arm_len = None

    @staticmethod
    def compute_hand_point(
        elbow_xy: Tuple[float, float] | np.ndarray,
        wrist_xy: Tuple[float, float] | np.ndarray,
    ) -> np.ndarray:
        """Dirsek -> Bilek doğrultusunda bilekten hafifçe ileri uzanan El merkezini hesaplar."""
        p_d = np.asarray(elbow_xy, dtype=np.float64)
        p_b = np.asarray(wrist_xy, dtype=np.float64)
        v2 = p_b - p_d
        return p_b + 0.22 * v2

    def forearm_to_angles(
        self,
        elbow_xy: Tuple[float, float] | np.ndarray,
        wrist_xy: Tuple[float, float] | np.ndarray,
        roi_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[KinematicResult, KinematicResult]:
        """
        Omuzu devreden çıkarıp sadece (Dirsek, Bilek, El) üzerinden robot kolu kontrol eder:
          - Taban Dönüşü (base_yaw): Ön kolun sağa/sola yatay eğimi + bileğin kalibre merkeze göre X konumu
          - Yükseklik (Z -> shoulder_pitch): Ön kolun yukarı-aşağı açısı + elin Y konumu (omuz oynamadan!)
          - İleri Uzanım (R -> elbow_pitch): Ön kol açısına göre akıcı 2-link Ters Kinematik
        """
        p_d = np.asarray(elbow_xy, dtype=np.float64)
        p_b = np.asarray(wrist_xy, dtype=np.float64)
        p_hand = self.compute_hand_point(p_d, p_b)

        v_fore = p_hand - p_d
        len_fore = max(float(np.linalg.norm(v_fore)), 45.0)

        # Ön kolun dikey yükselme açısı (+90° = el tam yukarıda, 0° = yatay, -90° = aşağıda)
        fore_elev_deg = float(np.rad2deg(np.arctan2(-v_fore[1], abs(v_fore[0]) + 1e-6)))
        # Ön kolun sağa-sola yatay eğim oranı (-1 .. +1)
        fore_tilt_x = float(np.clip(v_fore[0] / len_fore, -1.0, 1.0))

        if roi_box is not None:
            x1, y1, x2, y2 = roi_box
            roi_w = max(float(x2 - x1), 100.0)
            roi_h = max(float(y2 - y1), 100.0)
            ref_cx = self.calib_center_x if self.calib_center_x is not None else 0.5 * (x1 + x2)
            rel_x = (p_hand[0] - ref_cx) / (0.28 * roi_w)
            # Elin dikey konumu (üstte = 1.0, altta = 0.0)
            height_roi = float(np.clip(1.0 - (p_hand[1] - (y1 + 0.14 * roi_h)) / (0.68 * roi_h), 0.0, 1.0))
        else:
            rel_x = fore_tilt_x
            height_roi = float(np.clip((fore_elev_deg + 45.0) / 135.0, 0.0, 1.0))

        # 1. Taban Dönüşü (TPS kamera uyumlu: el sağa gidince -Y sağa, el sola gidince +Y sola döner)
        horiz_combined = 0.65 * float(np.clip(rel_x, -1.2, 1.2)) + 0.35 * fore_tilt_x
        raw_base_yaw = float(np.clip(-horiz_combined * 88.0, -85.0, 85.0))

        # 2. Yükseklik: En altta (-0.11m) kıskaç küpün tam ortasına iner, en üstte (+0.21m) masadan yükselir
        height_angle = float(np.clip((fore_elev_deg + 35.0) / 115.0, 0.0, 1.0))
        height_norm = 0.60 * height_roi + 0.40 * height_angle
        z_target = -0.11 + 0.32 * height_norm

        # 3. İleri Uzanım: Küplerin olduğu tatlı nokta (0.24m .. 0.34m)
        horiz_reach = float(np.clip(abs(v_fore[0]) / len_fore, 0.0, 1.0))
        r_target = 0.24 + 0.10 * (0.55 * horiz_reach + 0.45 * (1.0 - height_norm))

        # 4. 2-Eklem Düzlemsel Ters Kinematik (L1=0.26m, L2=0.24m)
        l1, l2 = 0.26, 0.24
        d_sq = r_target**2 + z_target**2
        d = float(np.sqrt(d_sq))
        max_d = l1 + l2 - 0.015
        min_d = abs(l1 - l2) + 0.02
        if d > max_d:
            sc = max_d / d
            r_target *= sc
            z_target *= sc
            d = max_d
            d_sq = d * d
        elif d < min_d:
            sc = min_d / max(d, 1e-6)
            r_target *= sc
            z_target *= sc
            d = min_d
            d_sq = d * d

        cos_elbow = float(np.clip((d_sq - l1**2 - l2**2) / (2.0 * l1 * l2), -1.0, 1.0))
        raw_elbow_pitch = float(np.clip(np.rad2deg(np.arccos(cos_elbow)), 12.0, 125.0))

        phi_target = float(np.arctan2(r_target, z_target))
        cos_alpha = float(np.clip((l1**2 + d_sq - l2**2) / (2.0 * l1 * d), -1.0, 1.0))
        alpha_tri = float(np.arccos(cos_alpha))
        raw_shoulder_pitch = float(np.clip(np.rad2deg(phi_target - alpha_tri), -28.0, 90.0))

        # 4. Bilek Açısı (Kilitli değil! Ön kolun D->B eğimine göre kıskacı öne veya aşağı yönlendirir)
        fore_pitch_deg = float(np.rad2deg(np.arctan2(-v2[1], abs(v2[0]) + 1e-6)))  # +90=yukarı, 0=yatay, -90=aşağı
        desired_world_pitch = float(np.clip(130.0 - 0.55 * fore_pitch_deg, 85.0, 180.0))
        raw_wrist_pitch = float(np.clip(desired_world_pitch - (raw_shoulder_pitch + raw_elbow_pitch), -100.0, 100.0))

        raw_dict = {
            "base_yaw": raw_base_yaw,
            "shoulder_pitch": raw_shoulder_pitch,
            "elbow_pitch": raw_elbow_pitch,
            "wrist_pitch": raw_wrist_pitch,
        }
        filt_dict = self.ema.update(raw_dict)

        raw_res = KinematicResult(
            base_yaw=raw_base_yaw,
            shoulder_pitch=raw_shoulder_pitch,
            elbow_pitch=raw_elbow_pitch,
            wrist_pitch=raw_wrist_pitch,
            servo_base_180=float(np.clip(raw_base_yaw + 90.0, 0.0, 180.0)),
            interior_elbow=180.0 - raw_elbow_pitch,
            shoulder_elev=fore_elev_deg,
        )
        filt_res = KinematicResult(
            base_yaw=filt_dict["base_yaw"],
            shoulder_pitch=filt_dict["shoulder_pitch"],
            elbow_pitch=filt_dict["elbow_pitch"],
            wrist_pitch=filt_dict["wrist_pitch"],
            servo_base_180=float(np.clip(filt_dict["base_yaw"] + 90.0, 0.0, 180.0)),
            interior_elbow=180.0 - filt_dict["elbow_pitch"],
            shoulder_elev=fore_elev_deg,
        )
        return raw_res, filt_res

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

        # 1. Taban Dönüş Açısı (base_yaw): Omuz (veya Bilek) yatay konumu (-85° .. +85°)
        if roi_box is not None:
            x1, y1, x2, y2 = roi_box
            roi_w = max(float(x2 - x1), 100.0)
            roi_h = max(float(y2 - y1), 100.0)
            ref_cx = self.calib_center_x if self.calib_center_x is not None else 0.5 * (x1 + x2)
            if self.yaw_source == "SHOULDER":
                rel_x = (p_o[0] - ref_cx) / (0.24 * roi_w)
            else:
                rel_x = (p_b[0] - ref_cx) / (0.32 * roi_w)
            # Elin yüksekliği: üstte = 1.0 (yukarı), altta = 0.0 (masaya yakın)
            height_norm = float(np.clip(1.0 - (p_b[1] - (y1 + 0.16 * roi_h)) / (0.66 * roi_h), 0.0, 1.0))
        else:
            rel_x = (p_b[0] - p_o[0]) / (0.65 * total_arm_len)
            height_norm = float(np.clip(0.5 + (p_o[1] - p_b[1]) / (0.90 * total_arm_len), 0.0, 1.0))

        raw_base_yaw = float(np.clip(-rel_x * 85.0, -85.0, 85.0))

        # 2. İleri Uzanım (reach_m): Dirseğinizi açıp kapamanıza göre geniş aralık (0.14m .. 0.46m)
        # Böylece üstteki turuncu dirsek eklemi kolunuzu açıp büktükçe 25°..125° arasında belirgin hareket eder
        reach_ratio = float(np.clip(np.linalg.norm(p_b - p_o) / total_arm_len, 0.20, 1.0))
        straightness = float(np.clip(1.0 - flexion_deg / 135.0, 0.0, 1.0))
        extend = 0.55 * ((reach_ratio - 0.20) / 0.80) + 0.45 * straightness
        r_target = 0.14 + 0.32 * extend  # [0.14m .. 0.46m]
        z_target = -0.11 + 0.32 * height_norm

        # 3. 2-Eklem Düzlemsel Ters Kinematik (L1=0.26m, L2=0.24m; 0°=dik yukarı, +90°=yatay ileri)
        l1, l2 = 0.26, 0.24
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

        # 4. Bilek Açısı (Kilitli değil! Ön kolun D->B eğimine göre kıskacı öne veya aşağı yönlendirir)
        fore_pitch_deg = float(np.rad2deg(np.arctan2(-v2[1], abs(v2[0]) + 1e-6)))  # +90=yukarı, 0=yatay, -90=aşağı
        desired_world_pitch = float(np.clip(130.0 - 0.55 * fore_pitch_deg, 85.0, 180.0))
        raw_wrist_pitch = float(np.clip(desired_world_pitch - (raw_shoulder_pitch + raw_elbow_pitch), -100.0, 100.0))

        raw_dict = {
            "base_yaw": raw_base_yaw,
            "shoulder_pitch": raw_shoulder_pitch,
            "elbow_pitch": raw_elbow_pitch,
            "wrist_pitch": raw_wrist_pitch,
        }
        filt_dict = self.ema.update(raw_dict)

        raw_res = KinematicResult(
            base_yaw=raw_base_yaw,
            shoulder_pitch=raw_shoulder_pitch,
            elbow_pitch=raw_elbow_pitch,
            wrist_pitch=raw_wrist_pitch,
            servo_base_180=float(np.clip(raw_base_yaw + 90.0, 0.0, 180.0)),
            interior_elbow=interior_elbow_deg,
            shoulder_elev=shoulder_elev_deg,
        )
        filt_res = KinematicResult(
            base_yaw=filt_dict["base_yaw"],
            shoulder_pitch=filt_dict["shoulder_pitch"],
            elbow_pitch=filt_dict["elbow_pitch"],
            wrist_pitch=filt_dict["wrist_pitch"],
            servo_base_180=float(np.clip(filt_dict["base_yaw"] + 90.0, 0.0, 180.0)),
            interior_elbow=180.0 - filt_dict["elbow_pitch"],
            shoulder_elev=shoulder_elev_deg,
        )
        return raw_res, filt_res

    def humanoid_to_angles(
        self,
        shoulder_xy: Tuple[float, float] | np.ndarray,
        elbow_xy: Tuple[float, float] | np.ndarray,
        wrist_xy: Tuple[float, float] | np.ndarray,
        roi_box: Optional[Tuple[int, int, int, int]] = None,
        valid: bool = True,
        dt: float = 1.0 / 30.0,
    ) -> Tuple[KinematicResult, KinematicResult]:
        """
        1'e 1 Doğrudan İnsan Kolu Açı Eşlemesi (Turuncu + Yeşil İskelet Birebir Kopyalanır):
          - Omuz (shoulder_pitch): Omuz->Dirsek (turuncu) çizgisinin aşağı eksene göre gerçek açısı
            (0° = düz aşağı, +45° = aşağı-ileri, +90° = yatay ileri, +135° = yukarı-ileri).
          - Dirsek (elbow_pitch): Dirsek->Bilek (yeşil) çizgisinin üst kola göre işaretli açısı
            (+ = yukarı/öne bükük, 0° = dümdüz, - = aşağı doğru bükük).
          - Bilek (wrist_pitch): Ön kolun doğal devamı (0°), eliniz nereye bakıyorsa kıskaç oraya bakar.
          - Taban (base_yaw): Bileğin ekrandaki sağ/sol konumuna göre gövdeyi yumuşakça sağa/sola döndürür.
          - Kararlılık: Ölü bölge (1.0°), uyarlamalı EMA, kare başı hız limiti ve kayıp karede konum kilidi.
        """
        p_o = np.asarray(shoulder_xy, dtype=np.float64)
        p_d = np.asarray(elbow_xy, dtype=np.float64)
        p_b = np.asarray(wrist_xy, dtype=np.float64)

        v1 = p_d - p_o
        v2 = p_b - p_d
        len_v1 = float(np.linalg.norm(v1))
        len_v2 = float(np.linalg.norm(v2))

        # 1. Üst Kol (Omuz -> Dirsek) ve Ön Kol (Dirsek -> Bilek) gerçek düzlem açıları
        # Sağ veya sol kol fark etmeksizin ileri uzanım yönünü (+1) olarak hizala
        fwd_sign = 1.0 if v1[0] >= 0.0 else -1.0
        u1_x, u1_y = fwd_sign * v1[0], v1[1]  # +u_x = ileri, +u_y = aşağı
        u2_x, u2_y = fwd_sign * v2[0], v2[1]

        # 0° = aşağı sarkık, +90° = yatay ileri, +135° = yukarı kalkık
        a1_deg = float(np.rad2deg(np.arctan2(u1_x, u1_y))) if len_v1 > 1e-4 else 45.0
        a2_deg = float(np.rad2deg(np.arctan2(u2_x, u2_y))) if len_v2 > 1e-4 else 90.0

        raw_shoulder_pitch = float(np.clip(a1_deg, -10.0, 145.0))

        # İşaretli dirsek açısı: yeşil çizgi turuncudan yukarı kıvrılıyorsa (+), aşağı kıvrılıyorsa (-)
        diff_deg = (a2_deg - a1_deg + 180.0) % 360.0 - 180.0
        raw_elbow_pitch = float(np.clip(diff_deg, -130.0, 130.0))

        # 2. Taban Sağa/Sola Dönüşü (base_yaw): Bilek (varsayılan) veya Omuz yatay konumu
        if roi_box is not None:
            x1, _, x2, _ = roi_box
            roi_w = max(float(x2 - x1), 100.0)
            cx = self.calib_center_x if self.calib_center_x is not None else (0.5 * (x1 + x2))
            if self.yaw_source == "SHOULDER":
                span = 0.24 * roi_w
                norm_x = float(np.clip((p_o[0] - cx) / max(span, 70.0), -1.0, 1.0))
            else:
                span = (0.75 * self.calib_arm_len) if self.calib_arm_len is not None else (0.34 * roi_w)
                norm_x = float(np.clip((p_b[0] - cx) / max(span, 90.0), -1.0, 1.0))
        else:
            norm_x = 0.0
        # Aynalanmış ekranda bilek sola (-x) gidince taret sola (+yaw), sağa (+x) gidince sağa (-yaw) döner
        raw_base_yaw = float(np.clip(-65.0 * norm_x, -68.0, 68.0))

        # 3. Otomatik Bilek Hizalama: Kol hangi açıda olursa olsun parmaklar küplere üstten/hafif öne (~20°) yaklaşır
        desired_total_pitch = 20.0
        raw_wrist_pitch = float(np.clip(desired_total_pitch - (raw_shoulder_pitch + raw_elbow_pitch), -120.0, 120.0))
        raw_shoulder_roll = 0.0

        shoulder_elev_deg = float(a1_deg - 90.0)
        raw_dict = {
            "base_yaw": raw_base_yaw,
            "shoulder_pitch": raw_shoulder_pitch,
            "elbow_pitch": raw_elbow_pitch,
            "wrist_pitch": raw_wrist_pitch,
            "shoulder_roll": raw_shoulder_roll,
        }

        # Kayıp/düşük güvenli karelerde son kararlı açıyı koru; geçerli karelerde One-Euro + ölü bölge uygula
        if not valid and self.one_euro._x_prev is not None:
            filt_dict = dict(self.one_euro._x_prev)
        elif not self.ema.enabled:
            filt_dict = dict(raw_dict)
            self.one_euro.reset()
        else:
            prev_state = dict(self.one_euro._x_prev) if self.one_euro._x_prev is not None else None
            cand = self.one_euro.update(raw_dict, dt=dt)
            if prev_state is None:
                filt_dict = cand
            else:
                filt_dict = {}
                for k, val in cand.items():
                    prev = prev_state.get(k, val)
                    delta = val - prev
                    if abs(delta) < 0.8:
                        nxt = prev  # Sabit elde titremeyi sıfırlar
                    else:
                        nxt = prev + float(np.clip(delta, -10.0, 10.0))
                    self.one_euro._x_prev[k] = nxt
                    filt_dict[k] = nxt

        raw_res = KinematicResult(
            base_yaw=raw_base_yaw,
            shoulder_pitch=raw_shoulder_pitch,
            elbow_pitch=raw_elbow_pitch,
            wrist_pitch=raw_wrist_pitch,
            servo_base_180=float(np.clip(raw_base_yaw + 90.0, 0.0, 180.0)),
            interior_elbow=180.0 - abs(raw_elbow_pitch),
            shoulder_elev=shoulder_elev_deg,
            shoulder_roll=raw_shoulder_roll,
        )
        filt_res = KinematicResult(
            base_yaw=filt_dict["base_yaw"],
            shoulder_pitch=filt_dict["shoulder_pitch"],
            elbow_pitch=filt_dict["elbow_pitch"],
            wrist_pitch=filt_dict["wrist_pitch"],
            servo_base_180=float(np.clip(filt_dict["base_yaw"] + 90.0, 0.0, 180.0)),
            interior_elbow=180.0 - abs(filt_dict["elbow_pitch"]),
            shoulder_elev=shoulder_elev_deg,
            shoulder_roll=filt_dict["shoulder_roll"],
        )
        return raw_res, filt_res

    # ------------------------------------------------------------------
    # AYNA (MIRROR) KONTROLU: Bilek nereye giderse kiskac oraya gider
    # ------------------------------------------------------------------
    # Robot calisma alani (dunya koordinati, metre). Kamera aynalanmis oldugu icin
    # ekranin sagi = robotun sagi (-Y), ekranin ustu = yukari (+Z).
    WS_Y_LEFT: float = 0.14     # Bilek kutunun solunda  -> kiskac tepsi tarafinda
    WS_Y_RIGHT: float = -0.28   # Bilek kutunun saginda  -> kiskac kuplerin otesinde
    WS_Z_TOP: float = 0.88      # Bilek kutunun ustunde  -> kiskac yukarida
    WS_Z_BOTTOM: float = 0.675  # Bilek kutunun altinda  -> kiskac kup yuksekliginde (platforma carpmaz)
    WS_X_NEAR: float = 0.16     # Dirsek tam bukuk       -> kiskac robota yakin
    WS_X_FAR: float = 0.32      # Kol dumduz uzanmis     -> kiskac ileride

    def _target_state_reset(self) -> None:
        self._tgt_state: Optional[np.ndarray] = None
        self._flex_state: Optional[float] = None

    def hand_to_target(
        self,
        shoulder_xy: Tuple[float, float] | np.ndarray,
        elbow_xy: Tuple[float, float] | np.ndarray,
        wrist_xy: Tuple[float, float] | np.ndarray,
        roi_box: Tuple[int, int, int, int],
        valid: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Kameradaki bilek konumunu robot kiskacinin 3D hedef noktasina cevirir.
          - Bilegin kutu icindeki yatay konumu  -> kiskacin sag/sol konumu (Y)
          - Bilegin kutu icindeki dikey konumu  -> kiskacin yuksekligi (Z)
          - Dirsek bukulme acisi (arccos)       -> kiskacin ileri/geri uzanimi (X)
        Hedef noktaya giden eklem acilari robot tarafinda ters kinematikle (IK) bulunur.
        Donus: (ham_hedef, filtreli_hedef, dirsek_bukulme_derece)
        """
        if not hasattr(self, "_tgt_state"):
            self._target_state_reset()

        p_o = np.asarray(shoulder_xy, dtype=np.float64)
        p_d = np.asarray(elbow_xy, dtype=np.float64)
        p_b = np.asarray(wrist_xy, dtype=np.float64)

        x1, y1, x2, y2 = roi_box
        w = max(float(x2 - x1), 100.0)
        h = max(float(y2 - y1), 100.0)

        # Kutunun ic bolgesi kullanilir; elinizi kutu kenarina/asagiya kadar goturmeniz gerekmez
        u = (p_b[0] - x1) / w
        v = (p_b[1] - y1) / h
        if self.calib_center_x is not None and self.calib_center_y is not None:
            u += 0.5 - (self.calib_center_x - x1) / w
            v += 0.5 - (self.calib_center_y - y1) / h
        u = float(np.clip((u - 0.10) / 0.80, 0.0, 1.0))
        v = float(np.clip((v - 0.08) / 0.70, 0.0, 1.0))

        # Dirsek bukulmesi (kosinus teoremi)
        v1 = p_d - p_o
        v2 = p_b - p_d
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 > 1e-4 and n2 > 1e-4:
            flex = float(np.rad2deg(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))
        else:
            flex = 60.0
        if self._flex_state is not None and self.ema.enabled:
            flex = 0.85 * self._flex_state + 0.15 * flex  # Uzanim ekseni daha yavas/sakin
        if valid:
            self._flex_state = flex
        reach = float(np.clip((115.0 - flex) / 100.0, 0.0, 1.0))

        raw = np.array([
            self.WS_X_NEAR + reach * (self.WS_X_FAR - self.WS_X_NEAR),
            self.WS_Y_LEFT + u * (self.WS_Y_RIGHT - self.WS_Y_LEFT),
            self.WS_Z_TOP + v * (self.WS_Z_BOTTOM - self.WS_Z_TOP),
        ])

        if self._tgt_state is None:
            self._tgt_state = raw.copy()
            return raw, raw.copy(), flex
        if not valid:
            # Kol bulunamadiginda veya guven dusukken robot oldugu yerde bekler
            return raw, self._tgt_state.copy(), flex
        if not self.ema.enabled:
            self._tgt_state = raw.copy()
            return raw, raw.copy(), flex

        prev = self._tgt_state
        delta = raw - prev
        dist = float(np.linalg.norm(delta))
        if dist < 0.004:
            return raw, prev.copy(), flex  # Olu bolge: durgun eldeki 1-2 piksellik titreme yok sayilir
        # Uyarlamali EMA: yavas harekette 0.7/0.3 (sakin), hizli harekette daha cevik
        alpha_new = float(np.clip(0.30 + 3.0 * (dist - 0.004), 0.30, 0.60))
        step = alpha_new * delta
        step_n = float(np.linalg.norm(step))
        if step_n > 0.05:
            step *= 0.05 / step_n  # Kare basina en fazla 5 cm: ani sicramalar robotu savurmaz
        self._tgt_state = prev + step
        return raw, self._tgt_state.copy(), flex
