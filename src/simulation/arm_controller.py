"""
3D Robot Kol Kontrolcüsü (Sim-to-Real Mimarisi)
-----------------------------------------------
MODE = "SIM"     -> Açıları MuJoCo 3D fizik motoruna (Franka Emika Panda veya Özel Kol) gönderir.
MODE = "ARDUINO" -> Aynı açıları USB Seri Port (pyserial) üzerinden gerçek robot kola gönderir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Literal, Optional
import numpy as np
import mujoco


ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
CUSTOM_SCENE_PATH = ASSETS_DIR / "robot_arm_scene.xml"
DEFAULT_SCENE_PATH = CUSTOM_SCENE_PATH


class RobotArmController:
    """Hem MuJoCo 3D simülasyonu (Franka Panda / Özel Kol) hem de Arduino seri haberleşmesini yöneten ortak sınıf."""

    JOINT_LIMITS_DEG = {
        "base_yaw": (-90.0, 90.0),
        "shoulder_pitch": (-35.0, 105.0),
        "elbow_pitch": (-20.0, 135.0),
        "wrist_pitch": (-95.0, 95.0),
    }

    HOME_ANGLES_DEG = {
        "base_yaw": 0.0,
        "shoulder_pitch": 25.0,
        "elbow_pitch": 55.0,
        "wrist_pitch": 10.0,
    }

    def __init__(
        self,
        mode: Literal["SIM", "ARDUINO"] = "SIM",
        scene_path: Optional[Path | str] = None,
        serial_port: str = "COM3",
        baud_rate: int = 115200,
    ) -> None:
        self.mode = mode.upper()
        self.scene_path = Path(scene_path) if scene_path else DEFAULT_SCENE_PATH

        if not self.scene_path.exists():
            raise FileNotFoundError(f"3D sahne dosyası bulunamadı: {self.scene_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)

        # Sahnenin Franka Emika Panda mı yoksa özel 4-eksen kol mu olduğunu otomatik algıla
        self.is_panda = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint1") != -1

        if self.is_panda:
            self._joint_qpos_adr = {
                "base_yaw": self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint1")],
                "shoulder_pitch": self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint2")],
                "elbow_pitch": self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint4")],
                "wrist_pitch": self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint6")],
            }
            self._panda_j3_adr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint3")]
            self._panda_j5_adr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint5")]
            self._panda_j7_adr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint7")]
            self._panda_f1_adr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1")]
            self._panda_f2_adr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2")]
            self._ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        else:
            self._joint_qpos_adr = {
                name: self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
                for name in ("base_yaw", "shoulder_pitch", "elbow_pitch", "wrist_pitch")
            }
            self._ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")

        self._red_cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube_red")

        self.target_angles_deg: Dict[str, float] = dict(self.HOME_ANGLES_DEG)
        self.gripper_open: bool = True

        self._serial = None
        if self.mode == "ARDUINO":
            import serial

            self._serial = serial.Serial(port=serial_port, baudrate=baud_rate, timeout=0.05)

        self.reset_scene()

    def _to_panda_rad(self) -> tuple[float, float, float, float]:
        """İnsan-uyumlu (Taban, Omuz, Dirsek, Bilek) açılarını Franka Panda eksenlerine dönüştürür."""
        j1 = np.deg2rad(self.target_angles_deg["base_yaw"])
        j2 = np.deg2rad(np.clip(self.target_angles_deg["shoulder_pitch"], -95.0, 95.0))
        # Panda joint4 negatif yönde bükülür: [-176°, -4°]
        j4_deg = -np.clip(self.target_angles_deg["elbow_pitch"] + 35.0, 10.0, 170.0)
        j4 = np.deg2rad(j4_deg)
        # Panda joint6 bileği masaya doğru dengeler
        j6_deg = np.clip(95.0 - (self.target_angles_deg["shoulder_pitch"] + j4_deg) * 0.85, 10.0, 205.0)
        j6 = np.deg2rad(j6_deg)
        return float(j1), float(j2), float(j4), float(j6)

    def reset_scene(self) -> None:
        """Robot kolu başlangıç pozisyonuna ve masadaki küpleri ilk yerlerine sıfırlar."""
        mujoco.mj_resetData(self.model, self.data)
        self.target_angles_deg = dict(self.HOME_ANGLES_DEG)
        self.gripper_open = True

        if self.is_panda:
            j1, j2, j4, j6 = self._to_panda_rad()
            self.data.qpos[self._joint_qpos_adr["base_yaw"]] = j1
            self.data.qpos[self._joint_qpos_adr["shoulder_pitch"]] = j2
            self.data.qpos[self._panda_j3_adr] = 0.0
            self.data.qpos[self._joint_qpos_adr["elbow_pitch"]] = j4
            self.data.qpos[self._panda_j5_adr] = 0.0
            self.data.qpos[self._joint_qpos_adr["wrist_pitch"]] = j6
            self.data.qpos[self._panda_j7_adr] = -0.7853
            self.data.qpos[self._panda_f1_adr] = 0.04
            self.data.qpos[self._panda_f2_adr] = 0.04
        else:
            for name, deg in self.HOME_ANGLES_DEG.items():
                self.data.qpos[self._joint_qpos_adr[name]] = np.deg2rad(deg)

        self._apply_controls()
        mujoco.mj_forward(self.model, self.data)

    def set_joint_angles_deg(
        self,
        base_yaw: float,
        shoulder_pitch: float,
        elbow_pitch: float,
        wrist_pitch: Optional[float] = None,
        gripper_open: Optional[bool] = None,
    ) -> None:
        """Robot kolun hedef eklem açılarını (derece cinsinden) günceller."""
        b = float(np.clip(base_yaw, *self.JOINT_LIMITS_DEG["base_yaw"]))
        s = float(np.clip(shoulder_pitch, *self.JOINT_LIMITS_DEG["shoulder_pitch"]))
        e = float(np.clip(elbow_pitch, *self.JOINT_LIMITS_DEG["elbow_pitch"]))

        if wrist_pitch is None:
            wrist_pitch = 95.0 - (s + e) * 0.65
        w = float(np.clip(wrist_pitch, *self.JOINT_LIMITS_DEG["wrist_pitch"]))

        self.target_angles_deg["base_yaw"] = b
        self.target_angles_deg["shoulder_pitch"] = s
        self.target_angles_deg["elbow_pitch"] = e
        self.target_angles_deg["wrist_pitch"] = w

        if gripper_open is not None:
            self.gripper_open = bool(gripper_open)

        self._apply_controls()

        if self.mode == "ARDUINO" and self._serial is not None:
            self._send_to_arduino()

    def _apply_controls(self) -> None:
        if self.is_panda:
            j1, j2, j4, j6 = self._to_panda_rad()
            self.data.ctrl[0] = j1
            self.data.ctrl[1] = j2
            self.data.ctrl[2] = 0.0
            self.data.ctrl[3] = j4
            self.data.ctrl[4] = 0.0
            self.data.ctrl[5] = j6
            self.data.ctrl[6] = -0.7853
            self.data.ctrl[7] = 255.0 if self.gripper_open else 0.0
        else:
            self.data.ctrl[0] = np.deg2rad(self.target_angles_deg["base_yaw"])
            self.data.ctrl[1] = np.deg2rad(self.target_angles_deg["shoulder_pitch"])
            self.data.ctrl[2] = np.deg2rad(self.target_angles_deg["elbow_pitch"])
            self.data.ctrl[3] = np.deg2rad(self.target_angles_deg["wrist_pitch"])
            self.data.ctrl[4] = 0.028 if self.gripper_open else -0.020

    def _send_to_arduino(self) -> None:
        """Açıları 0-180 derece servo aralığına ölçekleyip seri porttan gönderir."""
        servo_base = int(np.clip(self.target_angles_deg["base_yaw"] + 90.0, 0, 180))
        servo_shoulder = int(np.clip(self.target_angles_deg["shoulder_pitch"] + 45.0, 0, 180))
        servo_elbow = int(np.clip(self.target_angles_deg["elbow_pitch"] + 20.0, 0, 180))
        servo_wrist = int(np.clip(self.target_angles_deg["wrist_pitch"] + 90.0, 0, 180))
        servo_grip = 30 if self.gripper_open else 110
        packet = f"{servo_base},{servo_shoulder},{servo_elbow},{servo_wrist},{servo_grip}\n"
        self._serial.write(packet.encode("ascii"))

    def step_physics(self, substeps: int = 8) -> None:
        for _ in range(substeps):
            mujoco.mj_step(self.model, self.data)

    def get_actual_angles_deg(self) -> Dict[str, float]:
        if self.is_panda:
            return {
                "base_yaw": float(np.rad2deg(self.data.qpos[self._joint_qpos_adr["base_yaw"]])),
                "shoulder_pitch": float(np.rad2deg(self.data.qpos[self._joint_qpos_adr["shoulder_pitch"]])),
                "elbow_pitch": float(-np.rad2deg(self.data.qpos[self._joint_qpos_adr["elbow_pitch"]]) - 35.0),
                "wrist_pitch": float(np.rad2deg(self.data.qpos[self._joint_qpos_adr["wrist_pitch"]])),
            }
        return {
            name: float(np.rad2deg(self.data.qpos[adr]))
            for name, adr in self._joint_qpos_adr.items()
        }

    def get_end_effector_pos(self) -> np.ndarray:
        if self.is_panda:
            return self.data.xpos[self._ee_body_id].copy()
        return self.data.site_xpos[self._ee_site_id].copy()

    def get_red_cube_pos(self) -> np.ndarray:
        return self.data.xpos[self._red_cube_body_id].copy()

    def close(self) -> None:
        if self._serial is not None and self._serial.is_open:
            self._serial.close()
