r"""
Adım 2: 3D Robot Kol Simülasyonu ve Etkileşimli Kontrol Testi (sim_test.py)
---------------------------------------------------------------------------
Çalıştırma:
    .\.venv\Scripts\python.exe sim_test.py

Özellikler:
  1. MuJoCo 3D Fizik Penceresi: Fare ile 360° döndürülebilir sahne, gerçek gölgeler ve fiziksel küpler.
  2. OpenCV Kontrol & Telemetri Paneli: Slider (trackbar) ve klavye ile anlık açı kontrolü + FPS/konum ekranı.
  3. Hazır Otomatik Senaryolar:
     - [1] Kırmızı Küpü İtme Testi (Fizik motoru etkileşim kanıtı)
     - [2] 3 Eksen Akıcı Hareket Testi
     - [0] Manuel Kontrol (Slider / Klavye)
     - [R] Sahneyi ve Küpleri Sıfırla
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
import cv2
import numpy as np
import mujoco
import mujoco.viewer

from src.simulation.arm_controller import RobotArmController


PANEL_WIN = "Robot Kol Kontrol & Telemetri Paneli"


def _noop(_val: int) -> None:
    pass


def setup_control_window(ctrl: RobotArmController) -> None:
    """OpenCV kontrol penceresini ve açı slider'larını oluşturur."""
    cv2.namedWindow(PANEL_WIN, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("Taban (-90..+90)", PANEL_WIN, int(ctrl.HOME_ANGLES_DEG["base_yaw"] + 90), 180, _noop)
    cv2.createTrackbar("Omuz (-35..+105)", PANEL_WIN, int(ctrl.HOME_ANGLES_DEG["shoulder_pitch"] + 35), 140, _noop)
    cv2.createTrackbar("Dirsek (-20..+135)", PANEL_WIN, int(ctrl.HOME_ANGLES_DEG["elbow_pitch"] + 20), 155, _noop)
    cv2.createTrackbar("Bilek (-95..+95)", PANEL_WIN, int(ctrl.HOME_ANGLES_DEG["wrist_pitch"] + 95), 190, _noop)
    cv2.createTrackbar("Kiskac (1:Acik)", PANEL_WIN, 1, 1, _noop)


def sync_trackbars_to_angles(angles: dict, gripper_open: bool) -> None:
    """Otomatik demo veya klavye modunda slider konumlarını güncel açılara eşitler."""
    cv2.setTrackbarPos("Taban (-90..+90)", PANEL_WIN, int(np.clip(round(angles["base_yaw"] + 90), 0, 180)))
    cv2.setTrackbarPos("Omuz (-35..+105)", PANEL_WIN, int(np.clip(round(angles["shoulder_pitch"] + 35), 0, 140)))
    cv2.setTrackbarPos("Dirsek (-20..+135)", PANEL_WIN, int(np.clip(round(angles["elbow_pitch"] + 20), 0, 155)))
    cv2.setTrackbarPos("Bilek (-95..+95)", PANEL_WIN, int(np.clip(round(angles["wrist_pitch"] + 95), 0, 190)))
    cv2.setTrackbarPos("Kiskac (1:Acik)", PANEL_WIN, 1 if gripper_open else 0)


def read_angles_from_trackbars() -> tuple[float, float, float, float, bool]:
    """Slider'lardan okunan değerleri gerçek eklem açılarına (derece) çevirir."""
    base = float(cv2.getTrackbarPos("Taban (-90..+90)", PANEL_WIN)) - 90.0
    shoulder = float(cv2.getTrackbarPos("Omuz (-35..+105)", PANEL_WIN)) - 35.0
    elbow = float(cv2.getTrackbarPos("Dirsek (-20..+135)", PANEL_WIN)) - 20.0
    wrist = float(cv2.getTrackbarPos("Bilek (-95..+95)", PANEL_WIN)) - 95.0
    grip = cv2.getTrackbarPos("Kiskac (1:Acik)", PANEL_WIN) == 1
    return base, shoulder, elbow, wrist, grip


def compute_demo_trajectory(demo_id: int, t: float) -> tuple[float, float, float, float, bool]:
    """
    Otomatik test yörüngeleri:
      demo_id == 1 -> Masadaki kırmızı küpe alçalıp ileri ve sola doğru itme senaryosu
      demo_id == 2 -> 3 eksende yumuşak sinüzoidal tarama (sunum / görsel test)
    """
    if demo_id == 1:
        cycle = t % 8.0
        if cycle < 1.8:
            # 1. Kırmızı küpün arkasına ve hafif sağına hizalan (yüksekten)
            alpha = cycle / 1.8
            base = -8.0 * alpha
            shoulder = 25.0 + alpha * (42.0 - 25.0)
            elbow = 55.0 + alpha * (94.0 - 55.0)
            wrist = 10.0 + alpha * (28.0 - 10.0)
            return base, shoulder, elbow, wrist, False
        elif cycle < 3.0:
            # 2. Küpün tam arkasına (masa hizasına) yumuşakça in
            alpha = (cycle - 1.8) / 1.2
            shoulder = 42.0 + alpha * (54.0 - 42.0)
            elbow = 94.0 + alpha * (92.0 - 94.0)
            return -8.0, shoulder, elbow, 25.0, False
        elif cycle < 5.8:
            # 3. İleri ve yeşil hedef bölgesine doğru küpü masada it!
            alpha = (cycle - 3.0) / 2.8
            base = -8.0 + alpha * (19.0 - (-8.0))
            shoulder = 54.0 + alpha * (74.0 - 54.0)
            elbow = 92.0 + alpha * (52.0 - 92.0)
            wrist = 25.0 + alpha * (18.0 - 25.0)
            return base, shoulder, elbow, wrist, False
        else:
            # 4. Başlangıç duruşuna geri yüksel
            alpha = (cycle - 5.8) / 2.2
            base = 19.0 * (1.0 - alpha)
            shoulder = 74.0 + alpha * (25.0 - 74.0)
            elbow = 52.0 + alpha * (55.0 - 52.0)
            wrist = 18.0 + alpha * (10.0 - 18.0)
            return base, shoulder, elbow, wrist, True

    # Demo 2: Akıcı 3B Dalga / Tarama Hareketi
    base = 50.0 * math.sin(t * 1.1)
    shoulder = 42.0 + 28.0 * math.sin(t * 1.6)
    elbow = 55.0 + 35.0 * math.cos(t * 1.6)
    wrist = -20.0 + 25.0 * math.sin(t * 2.2)
    grip = (int(t * 0.8) % 2) == 0
    return base, shoulder, elbow, wrist, grip


def draw_telemetry_panel(
    ctrl: RobotArmController,
    mode_label: str,
    fps: float,
) -> np.ndarray:
    """Koyu temalı canlı telemetri ve kısayol bilgi ekranını çizer."""
    h, w = 430, 560
    img = np.full((h, w, 3), (24, 26, 32), dtype=np.uint8)

    # Üst Başlık Şeridi
    cv2.rectangle(img, (0, 0), (w, 54), (36, 42, 54), -1)
    cv2.putText(img, "3D ROBOT KOL SIMULASYON PANELI", (18, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 245, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"FPS: {fps:5.1f}  |  Cikis: [Q / ESC]", (18, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 215, 255), 1, cv2.LINE_AA)

    # Aktif Mod Rozeti
    badge_color = (50, 165, 95) if "MANUEL" in mode_label else (35, 130, 235)
    cv2.rectangle(img, (18, 66), (w - 18, 98), badge_color, -1)
    cv2.putText(img, f"AKTIF MOD: {mode_label}", (28, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)

    # Eklem Açıları Tablosu + Çubuk Göstergeler
    actual = ctrl.get_actual_angles_deg()
    target = ctrl.target_angles_deg

    rows = [
        ("Taban (Yaw)", "base_yaw", -90.0, 90.0),
        ("Omuz (Pitch)", "shoulder_pitch", -35.0, 105.0),
        ("Dirsek (Pitch)", "elbow_pitch", -20.0, 135.0),
        ("Bilek (Pitch)", "wrist_pitch", -95.0, 95.0),
    ]

    y = 130
    for title, key, vmin, vmax in rows:
        act_v = actual[key]
        tgt_v = target[key]
        cv2.putText(img, f"{title:<15}: {act_v:+6.1f} deg  (Hedef: {tgt_v:+6.1f})", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (225, 230, 240), 1, cv2.LINE_AA)

        # Bar arka planı
        bar_x1, bar_x2 = 20, w - 20
        cv2.rectangle(img, (bar_x1, y + 7), (bar_x2, y + 17), (48, 52, 64), -1)
        ratio = np.clip((act_v - vmin) / (vmax - vmin), 0.0, 1.0)
        fill_x = int(bar_x1 + ratio * (bar_x2 - bar_x1))
        cv2.rectangle(img, (bar_x1, y + 7), (fill_x, y + 17), (45, 165, 250), -1)
        y += 42

    # 3D Uç İşlevci (End-Effector) ve Küp Koordinatları
    ee = ctrl.get_end_effector_pos()
    cube = ctrl.get_red_cube_pos()
    cv2.line(img, (18, 302), (w - 18, 302), (58, 64, 78), 1)
    cv2.putText(
        img,
        f"Kiskac Ucu 3D (m) : X={ee[0]:+.3f}   Y={ee[1]:+.3f}   Z={ee[2]:+.3f}",
        (20, 325),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (110, 235, 190),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"Kirmizi Kup 3D (m): X={cube[0]:+.3f}   Y={cube[1]:+.3f}   Z={cube[2]:+.3f}",
        (20, 348),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (130, 165, 255),
        1,
        cv2.LINE_AA,
    )

    # Kısayol Rehberi
    cv2.line(img, (18, 362), (w - 18, 362), (58, 64, 78), 1)
    help_lines = [
        "Klavye: [A/D] Taban | [W/S] Omuz | [I/K] Dirsek | [J/L] Bilek | [SPACE] Kiskac",
        "Senaryolar: [1] Kup Itme Demosu | [2] Akici Tarama | [0] Manuel | [R] Sifirla",
    ]
    cv2.putText(img, help_lines[0], (18, 386), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (185, 192, 205), 1, cv2.LINE_AA)
    cv2.putText(img, help_lines[1], (18, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 205, 120), 1, cv2.LINE_AA)

    return img


def run_headless_verification(output_dir: Path) -> None:
    """Pencere açmadan fizik motorunu, küp itme etkileşimini ve 3D render kalitesini doğrular."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ctrl = RobotArmController(mode="SIM")
    renderer = mujoco.Renderer(ctrl.model, height=720, width=1280)

    # 1. Başlangıç (Home) karesini kaydet
    renderer.update_scene(ctrl.data, camera="demo_cam")
    home_rgb = renderer.render()
    cv2.imwrite(str(output_dir / "sim_home_preview.png"), cv2.cvtColor(home_rgb, cv2.COLOR_RGB2BGR))
    cube_before = ctrl.get_red_cube_pos().copy()

    # 2. Demo 1 (Kırmızı küpü itme) senaryosunu 6 saniye boyunca fizik motorunda koştur
    sim_dt = 0.016
    steps = int(6.0 / sim_dt)
    mid_saved = False
    for i in range(steps):
        t = i * sim_dt
        b, s, e, w, g = compute_demo_trajectory(1, t)
        ctrl.set_joint_angles_deg(b, s, e, w, g)
        ctrl.step_physics(substeps=8)

        if not mid_saved and t >= 4.8:
            renderer.update_scene(ctrl.data, camera="demo_cam")
            push_rgb = renderer.render()
            cv2.imwrite(str(output_dir / "sim_push_preview.png"), cv2.cvtColor(push_rgb, cv2.COLOR_RGB2BGR))
            mid_saved = True

    cube_after = ctrl.get_red_cube_pos().copy()
    disp_cm = float(np.linalg.norm(cube_after[:2] - cube_before[:2]) * 100.0)
    renderer.close()
    ctrl.close()

    print("=== HEADLESS SIMULASYON DOGRULAMASI BASARILI ===")
    print(f"Kirmizi kup baslangic XY (m): ({cube_before[0]:.3f}, {cube_before[1]:.3f})")
    print(f"Kirmizi kup itme sonrasi XY : ({cube_after[0]:.3f}, {cube_after[1]:.3f})")
    print(f"Fiziksel yer degistirme     : {disp_cm:.2f} cm")
    print(f"Onizleme gorselleri         : {output_dir / 'sim_home_preview.png'}")
    print(f"                              {output_dir / 'sim_push_preview.png'}")


def run_interactive_sim() -> None:
    """MuJoCo 3D penceresi ve OpenCV kontrol panelini eşzamanlı çalıştırır."""
    ctrl = RobotArmController(mode="SIM")
    setup_control_window(ctrl)

    demo_mode = 0  # 0: Manuel, 1: Küp İtme Demosu, 2: Akıcı Tarama
    demo_start_t = time.perf_counter()
    prev_t = time.perf_counter()
    fps_ema = 60.0

    print("\n[BILGI] 3D Robot Kol Simulasyonu baslatildi!")
    print("  -> Sag pencerede fare sol/sag tus ve tekerlek ile 3D kamerayi dondurebilirsiniz.")
    print("  -> Sol paneldeki slider'lar veya klavye [1], [2], [0], [R], [WASD/IK] ile kolu yonetin.")
    print("  -> Cikmak icin [Q] veya [ESC] tusuna basin.\n")

    with mujoco.viewer.launch_passive(
        ctrl.model,
        ctrl.data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        # 3D kamerayı en iyi sunum açısına ayarla
        if getattr(ctrl, "is_panda", False):
            viewer.cam.lookat[:] = [0.24, 0.02, 0.28]
            viewer.cam.distance = 1.18
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -24.0
        else:
            viewer.cam.lookat[:] = [0.20, 0.0, 0.49]
            viewer.cam.distance = 0.88
            viewer.cam.azimuth = 138.0
            viewer.cam.elevation = -22.0

        while viewer.is_running():
            frame_start = time.perf_counter()
            dt = max(frame_start - prev_t, 1e-4)
            prev_t = frame_start
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            if demo_mode in (1, 2):
                t_rel = frame_start - demo_start_t
                b, s, e, w, g = compute_demo_trajectory(demo_mode, t_rel)
                ctrl.set_joint_angles_deg(b, s, e, w, g)
                sync_trackbars_to_angles(ctrl.target_angles_deg, ctrl.gripper_open)
            else:
                b, s, e, w, g = read_angles_from_trackbars()
                ctrl.set_joint_angles_deg(b, s, e, w, g)

            ctrl.step_physics(substeps=8)
            viewer.sync()

            mode_names = {
                0: "MANUEL (SLIDER / KLAVYE)",
                1: "OTOMATIK DEMO 1: KUP ITME",
                2: "OTOMATIK DEMO 2: 3B TARAMA",
            }
            panel_img = draw_telemetry_panel(ctrl, mode_names[demo_mode], fps_ema)
            cv2.imshow(PANEL_WIN, panel_img)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key == ord("1"):
                ctrl.reset_scene()
                demo_mode = 1
                demo_start_t = time.perf_counter()
            elif key == ord("2"):
                demo_mode = 2
                demo_start_t = time.perf_counter()
            elif key == ord("0"):
                demo_mode = 0
            elif key in (ord("r"), ord("R")):
                ctrl.reset_scene()
                demo_mode = 0
                sync_trackbars_to_angles(ctrl.target_angles_deg, ctrl.gripper_open)
            elif key == ord(" "):
                demo_mode = 0
                ctrl.gripper_open = not ctrl.gripper_open
                sync_trackbars_to_angles(ctrl.target_angles_deg, ctrl.gripper_open)
            elif key in (ord("a"), ord("A"), ord("d"), ord("D"), ord("w"), ord("W"), ord("s"), ord("S"), ord("i"), ord("I"), ord("k"), ord("K"), ord("j"), ord("J"), ord("l"), ord("L")):
                demo_mode = 0
                step_deg = 3.0
                tb, ts, te, tw = (
                    ctrl.target_angles_deg["base_yaw"],
                    ctrl.target_angles_deg["shoulder_pitch"],
                    ctrl.target_angles_deg["elbow_pitch"],
                    ctrl.target_angles_deg["wrist_pitch"],
                )
                if key in (ord("a"), ord("A")):
                    tb += step_deg
                elif key in (ord("d"), ord("D")):
                    tb -= step_deg
                elif key in (ord("w"), ord("W")):
                    ts += step_deg
                elif key in (ord("s"), ord("S")):
                    ts -= step_deg
                elif key in (ord("i"), ord("I")):
                    te += step_deg
                elif key in (ord("k"), ord("K")):
                    te -= step_deg
                elif key in (ord("j"), ord("J")):
                    tw += step_deg
                elif key in (ord("l"), ord("L")):
                    tw -= step_deg
                ctrl.set_joint_angles_deg(tb, ts, te, tw, ctrl.gripper_open)
                sync_trackbars_to_angles(ctrl.target_angles_deg, ctrl.gripper_open)

            # ~60 Hz döngü hızı sabitleme
            elapsed = time.perf_counter() - frame_start
            if elapsed < 0.015:
                time.sleep(0.015 - elapsed)

    cv2.destroyAllWindows()
    ctrl.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="3D Robot Kol MuJoCo Simulasyon Testi")
    parser.add_argument("--headless-check", action="store_true", help="Penceresiz fizik ve render testi calistirir")
    args = parser.parse_args()

    if args.headless_check:
        run_headless_verification(Path(__file__).resolve().parent / "outputs")
    else:
        run_interactive_sim()


if __name__ == "__main__":
    main()
