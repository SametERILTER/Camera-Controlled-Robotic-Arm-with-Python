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
HUMANOID_SCENE_PATH = ASSETS_DIR / "humanoid_arm_scene.xml"
DEFAULT_SCENE_PATH = HUMANOID_SCENE_PATH if HUMANOID_SCENE_PATH.exists() else CUSTOM_SCENE_PATH


class RobotArmController:
    """Hem MuJoCo 3D simülasyonu (İnsansı Kol / Masaüstü Kol) hem de Arduino seri haberleşmesini yöneten ortak sınıf."""

    JOINT_LIMITS_DEG = {
        "base_yaw": (-90.0, 90.0),
        "shoulder_pitch": (-35.0, 140.0),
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

        # Sahnenin tipini otomatik algıla: humanoid_torso varsa insansı sağ kol, değilse klasik masaüstü kol
        self.is_humanoid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "humanoid_torso") != -1
        self.is_panda = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint1") != -1
        if self.is_humanoid:
            self.JOINT_LIMITS_DEG = {
                "base_yaw": (-90.0, 90.0),
                "shoulder_pitch": (-15.0, 150.0),
                "elbow_pitch": (-135.0, 135.0),
                "wrist_pitch": (-130.0, 130.0),
            }
            self.HOME_ANGLES_DEG = {
                "base_yaw": 0.0,
                "shoulder_pitch": 105.0,
                "elbow_pitch": 25.0,
                "wrist_pitch": -30.0,
            }
            self._humanoid_roll_adr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_roll")]
            self.shoulder_roll_deg: float = 0.0
            self._init_ik()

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

        # Paylaşımlı Kavrama Desteği (Edge-Triggered Grasp Assist):
        # Sadece el Açık -> Kapalı geçişi yaptığında yakın küpü (7.5 cm tolerans) yakalar.
        self.grasp_assist_enabled: bool = True
        self.grasp_radius_m: float = 0.075
        self._grasped_cube: Optional[str] = None
        self._prev_gripper_open: bool = True
        self._cube_handles: Dict[str, tuple[int, int, int]] = {}
        for cname in ("cube_red", "cube_blue", "cube_yellow"):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, cname)
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{cname}_joint")
            if bid != -1 and jid != -1:
                self._cube_handles[cname] = (
                    bid,
                    int(self.model.jnt_qposadr[jid]),
                    int(self.model.jnt_dofadr[jid]),
                )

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
        self._grasped_cube = None
        self._prev_gripper_open = True

        if self.is_humanoid:
            self.shoulder_roll_deg = 0.0
            self.data.qpos[self._humanoid_roll_adr] = 0.0
            for name, deg in self.HOME_ANGLES_DEG.items():
                self.data.qpos[self._joint_qpos_adr[name]] = np.deg2rad(deg)
            self._apply_controls()
            mujoco.mj_forward(self.model, self.data)
            return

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
        shoulder_roll: float = 0.0,
    ) -> None:
        """Robot kolun hedef eklem açılarını (derece cinsinden) günceller."""
        b = float(np.clip(base_yaw, *self.JOINT_LIMITS_DEG["base_yaw"]))
        s = float(np.clip(shoulder_pitch, *self.JOINT_LIMITS_DEG["shoulder_pitch"]))
        e = float(np.clip(elbow_pitch, *self.JOINT_LIMITS_DEG["elbow_pitch"]))

        if wrist_pitch is None:
            # Kıskacı küpleri kolayca kavrayacak şekilde aşağı/ileri (toplam ~160°) yönlendir
            wrist_pitch = 160.0 - (s + e)
        w = float(np.clip(wrist_pitch, *self.JOINT_LIMITS_DEG["wrist_pitch"]))

        self.target_angles_deg["base_yaw"] = b
        self.target_angles_deg["shoulder_pitch"] = s
        self.target_angles_deg["elbow_pitch"] = e
        self.target_angles_deg["wrist_pitch"] = w
        if self.is_humanoid:
            self.shoulder_roll_deg = float(np.clip(shoulder_roll, -95.0, 95.0))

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
            if self.is_humanoid:
                self.data.ctrl[5] = np.deg2rad(self.shoulder_roll_deg)

    # ------------------------------------------------------------------
    # TERS KINEMATIK (IK): Kiskac ucunu istenen 3D noktaya goturen eklem acilari
    # ------------------------------------------------------------------
    IK_JOINTS = ("base_yaw", "shoulder_pitch", "shoulder_roll", "elbow_pitch", "wrist_pitch")
    TOOL_LEN = 0.072  # Bilek ekseni -> kiskac ucu (ee_tip) mesafesi
    IK_HOME_TARGET = np.array([0.16, -0.10, 0.80])  # Baslangic: kiskac platformun ustunde, ortada

    def _init_ik(self) -> None:
        ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.IK_JOINTS]
        self._ik_qadr = np.array([self.model.jnt_qposadr[i] for i in ids])
        self._ik_dadr = np.array([self.model.jnt_dofadr[i] for i in ids])
        # Dum-E dirsek-yukari (elbow-up) dogal aci sinirlari (roll sifira yakin tutulur)
        lo = np.deg2rad([-90.0, 25.0, -10.0, -140.0, -130.0])
        hi = np.deg2rad([90.0, 150.0, 10.0, -10.0, 130.0])
        self._ik_lo, self._ik_hi = lo, hi
        self._ik_rest = np.deg2rad([10.0, 125.0, 0.0, -85.0, -40.0])  # Dum-E dik, dirsek yukarida durus
        self._ik_home = np.deg2rad([
            self.HOME_ANGLES_DEG["base_yaw"], self.HOME_ANGLES_DEG["shoulder_pitch"], 0.0,
            self.HOME_ANGLES_DEG["elbow_pitch"], self.HOME_ANGLES_DEG["wrist_pitch"],
        ])
        self._ik_q = self._ik_home.copy()
        self._ik_data = mujoco.MjData(self.model)
        self._ik_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        self._ik_jacp = np.zeros((3, self.model.nv))
        self._ik_jacr = np.zeros((3, self.model.nv))
        sh_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "shoulder_abduct_body")
        mujoco.mj_kinematics(self.model, self._ik_data)
        self._ik_shoulder = self._ik_data.xpos[sh_id].copy()

    def clamp_reach(self, target: np.ndarray) -> np.ndarray:
        """Ulasilamayan hedefleri omuz merkezli erisim kuresinin icine ceker (kol savrulmaz)."""
        wrist = np.asarray(target, dtype=np.float64) + np.array([0.0, 0.0, self.TOOL_LEN])
        v = wrist - self._ik_shoulder
        n = float(np.linalg.norm(v))
        n_c = float(np.clip(n, 0.14, 0.47))
        if n > 1e-6 and n_c != n:
            wrist = self._ik_shoulder + v * (n_c / n)
        return wrist - np.array([0.0, 0.0, self.TOOL_LEN])

    def solve_ik(self, target: np.ndarray, iters: int = 24) -> np.ndarray:
        """
        Sonumlu en kucuk kareler (Damped Least Squares) IK:
          (J^T J + (lambda^2 + w_r^2) I) dq = J^T e + w_r^2 (q_rest - q)
        e = [konum hatasi ; kiskacin asagi bakma yonelim hatasi]
        """
        d = self._ik_data
        q = self._ik_q.copy()
        # Kup yuksekliginde kiskac tam asagi bakar; kol yukari kalktikca (insan eli gibi) one dogru egilir
        lift = float(np.clip((target[2] - 0.72) / 0.20, 0.0, 1.0))
        down = np.array([1.1 * lift, 0.0, -1.0])
        down /= np.linalg.norm(down)
        w_o, lam, w_r = 0.12, 0.018, 0.025
        eye = np.eye(len(q))
        for _ in range(iters):
            d.qpos[self._ik_qadr] = q
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            p = d.site_xpos[self._ik_site]
            tool = -d.site_xmat[self._ik_site].reshape(3, 3)[:, 2]
            e_p = target - p
            e_o = np.cross(tool, down)
            if np.linalg.norm(e_p) < 1e-3 and np.linalg.norm(e_o) < 0.02:
                break
            mujoco.mj_jacSite(self.model, d, self._ik_jacp, self._ik_jacr, self._ik_site)
            J = np.vstack([self._ik_jacp[:, self._ik_dadr], w_o * self._ik_jacr[:, self._ik_dadr]])
            e = np.concatenate([e_p, w_o * e_o])
            A = J.T @ J + (lam ** 2 + w_r ** 2) * eye
            b = J.T @ e + (w_r ** 2) * (self._ik_rest - q)
            dq = np.linalg.solve(A, b)
            dq_n = float(np.linalg.norm(dq))
            if dq_n > 0.25:
                dq *= 0.25 / dq_n
            q = np.clip(q + dq, self._ik_lo, self._ik_hi)
        self._ik_q = q
        return q

    def set_tool_target(self, target: np.ndarray, gripper_open: Optional[bool] = None) -> Dict[str, float]:
        """Kiskac ucunu 3D hedefe goturur; hesaplanan eklem acilarini (derece) dondurur."""
        tgt = self.clamp_reach(np.asarray(target, dtype=np.float64))
        q_deg = np.rad2deg(self.solve_ik(tgt))
        angles = dict(zip(self.IK_JOINTS, (float(a) for a in q_deg)))
        self.set_joint_angles_deg(
            base_yaw=angles["base_yaw"],
            shoulder_pitch=angles["shoulder_pitch"],
            elbow_pitch=angles["elbow_pitch"],
            wrist_pitch=angles["wrist_pitch"],
            gripper_open=gripper_open,
            shoulder_roll=angles["shoulder_roll"],
        )
        return angles

    def _send_to_arduino(self) -> None:
        """Açıları 0-180 derece servo aralığına ölçekleyip seri porttan gönderir."""
        servo_base = int(np.clip(self.target_angles_deg["base_yaw"] + 90.0, 0, 180))
        servo_shoulder = int(np.clip(self.target_angles_deg["shoulder_pitch"] + 45.0, 0, 180))
        servo_elbow = int(np.clip(self.target_angles_deg["elbow_pitch"] + 20.0, 0, 180))
        servo_wrist = int(np.clip(self.target_angles_deg["wrist_pitch"] + 90.0, 0, 180))
        servo_grip = 30 if self.gripper_open else 110
        packet = f"{servo_base},{servo_shoulder},{servo_elbow},{servo_wrist},{servo_grip}\n"
        self._serial.write(packet.encode("ascii"))

    def _update_grasp_assist(self) -> None:
        """
        Yalnızca el Açık -> Kapalı geçişi yaptığında 7.5 cm tolerans içindeki en yakın küpü yakalar.
        El zaten kapalıyken küplerin yanından geçmek mıknatıs gibi yakalamaz; açılınca bırakır.
        """
        if not self.grasp_assist_enabled or not self._cube_handles:
            self._grasped_cube = None
            self._prev_gripper_open = self.gripper_open
            return

        just_closed = self._prev_gripper_open and (not self.gripper_open)
        self._prev_gripper_open = self.gripper_open

        if self.gripper_open:
            if self._grasped_cube is not None:
                _, _, vadr = self._cube_handles[self._grasped_cube]
                self.data.qvel[vadr : vadr + 6] = 0.0
                self._grasped_cube = None
            return

        ee_pos = self.get_end_effector_pos()
        if just_closed and self._grasped_cube is None:
            best_name: Optional[str] = None
            best_dist = self.grasp_radius_m
            for cname, (bid, _, _) in self._cube_handles.items():
                d = float(np.linalg.norm(self.data.xpos[bid] - ee_pos))
                if d <= best_dist:
                    best_dist = d
                    best_name = cname
            self._grasped_cube = best_name

        if self._grasped_cube is not None:
            _, qadr, vadr = self._cube_handles[self._grasped_cube]
            self.data.qpos[qadr : qadr + 3] = ee_pos
            self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[vadr : vadr + 6] = 0.0

    def step_physics(self, substeps: int = 8) -> None:
        for _ in range(substeps):
            self._update_grasp_assist()
            mujoco.mj_step(self.model, self.data)
        self._update_grasp_assist()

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
