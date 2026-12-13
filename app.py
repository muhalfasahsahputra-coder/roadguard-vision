import textwrap
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import yaml

from copilot_worker import CopilotWorker
from vision_engine import STATUS_BGR, VisionEngine

WINDOW_TITLE = "RoadGuard Vision — 3D ADAS & Smart Glasses Co-Pilot"


class CameraStream:
    def __init__(self, source, width: int = 640, height: int = 480):
        self.source = source
        self.width = width
        self.height = height
        self.is_live = isinstance(source, int) or str(source).lower().startswith(("http://", "rtsp://"))
        self.mirror = False
        self.rotation_deg = 0

        self._cap = self._open(source)
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._running = True
        self._thread: threading.Thread | None = None

        if self.is_live:
            self._thread = threading.Thread(target=self._drain_loop, daemon=True)
            self._thread.start()

    def _open(self, src) -> cv2.VideoCapture:
        if isinstance(src, int):
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(src)
            if not cap.isOpened() and src != 0:
                self.source = 0
                cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap

        cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _drain_loop(self) -> None:
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                time.sleep(0.05)
                continue
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._latest = frame
            else:
                time.sleep(0.01)

    def switch_camera(self) -> int:
        next_idx = (self.source + 1) % 3 if isinstance(self.source, int) else 0
        self.source = next_idx
        self.is_live = True
        old_cap = self._cap
        self._cap = self._open(next_idx)
        with self._lock:
            self._latest = None
        if old_cap is not None:
            old_cap.release()
        if self._thread is None:
            self._thread = threading.Thread(target=self._drain_loop, daemon=True)
            self._thread.start()
        return int(self.source) if isinstance(self.source, int) else 0

    def read(self) -> np.ndarray | None:
        if self.is_live:
            with self._lock:
                frame = None if self._latest is None else self._latest.copy()
        else:
            ok, frame = self._cap.read()
            if not ok:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if not ok:
                frame = None

        if frame is None:
            return None
        if self.rotation_deg == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotation_deg == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif self.rotation_deg == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if self.mirror:
            frame = cv2.flip(frame, 1)
        return frame

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()


def _fit_panel(img: np.ndarray, target_w: int = 640, target_h: int = 480) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = max(int(w * scale), 1), max(int(h * scale), 1)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), (14, 17, 23), dtype=np.uint8)
    x0, y0 = (target_w - nw) // 2, (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def compose_hud(
    result,
    fps: float,
    engine: VisionEngine,
    copilot: CopilotWorker,
    cam_label: str,
    paused: bool,
    rec_gif_progress: str = "",
) -> np.ndarray:
    canvas = np.full((720, 1280, 3), (14, 17, 23), dtype=np.uint8)
    canvas[0:480, 0:640] = _fit_panel(result.rgb_vis, 640, 480)
    canvas[0:480, 640:1280] = _fit_panel(result.lidar_vis, 640, 480)
    cv2.line(canvas, (640, 0), (640, 480), (45, 55, 72), 2)
    cv2.line(canvas, (0, 480), (1280, 480), (45, 55, 72), 2)

    # Bottom Telemetry Bar (1280x240)
    cv2.rectangle(canvas, (0, 482), (1280, 720), (18, 22, 30), -1)

    # Left Block: System Telemetry + Status Badge
    z_bgr = STATUS_BGR[result.zone_status]
    cv2.rectangle(canvas, (20, 498), (390, 560), (26, 32, 44), -1)
    cv2.rectangle(canvas, (20, 498), (390, 560), z_bgr, 2)
    cv2.putText(canvas, f"STATUS: {result.zone_status}", (34, 538), cv2.FONT_HERSHEY_SIMPLEX, 0.95, z_bgr, 2, cv2.LINE_AA)
    if rec_gif_progress:
        cv2.putText(canvas, rec_gif_progress, (262, 536), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (68, 30, 255), 2, cv2.LINE_AA)
    elif paused:
        cv2.putText(canvas, "[PAUSED]", (278, 536), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 210, 60), 2, cv2.LINE_AA)

    audio_txt = "MUTED" if copilot.muted else "ON"
    info_lines = [
        f"FPS: {fps:.1f}   |   Device: {engine.device_label}",
        f"AI: {copilot.ai_mode_label}   |   Audio: {audio_txt}",
        f"Cam: {cam_label}   |   3D View: {engine.view_3d_mode}   |   Min: {result.nearest_m:.1f}m",
    ]
    for i, line in enumerate(info_lines):
        cv2.putText(canvas, line, (22, 590 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (205, 215, 230), 1, cv2.LINE_AA)

    # Middle Block: 3-Column 3D Corridor Clearance Bars (in meters; green = far/open, red = <= 1.2m)
    cv2.putText(canvas, "KORIDOR 3D (METER)", (420, 518), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (140, 200, 255), 1, cv2.LINE_AA)
    for idx, name in enumerate(("kiri", "tengah", "kanan")):
        dist_m = result.corridor_meters.get(name, 4.0)
        y = 542 + idx * 40
        bar_bgr = (68, 30, 255) if dist_m <= 1.20 else ((0, 196, 255) if dist_m <= 2.00 else (118, 230, 0))
        cv2.putText(canvas, name.upper(), (420, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (215, 222, 235), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (500, y + 4), (700, y + 22), (35, 42, 56), -1)
        fill_w = int(min(max(dist_m / 4.0, 0.05), 1.0) * 200)
        cv2.rectangle(canvas, (500, y + 4), (500 + fill_w, y + 22), bar_bgr, -1)
        cv2.putText(canvas, f"{dist_m:.1f}m", (710, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 195, 210), 1, cv2.LINE_AA)

    # Right Block: AI Co-Pilot Indonesian Voice Guidance Panel
    cv2.rectangle(canvas, (780, 498), (1260, 672), (24, 30, 42), -1)
    cv2.rectangle(canvas, (780, 498), (1260, 672), (60, 85, 120), 1)
    header = f"AI CO-PILOT ({copilot.last_source})  •  {copilot.last_time_str}"
    cv2.putText(canvas, header, (798, 526), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 230, 255), 1, cv2.LINE_AA)
    for row, line in enumerate(textwrap.wrap(copilot.last_message, width=42)[:4]):
        cv2.putText(canvas, line, (798, 564 + row * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 248, 252), 1, cv2.LINE_AA)

    # Bottom Keyboard Shortcut Strip
    cv2.putText(
        canvas,
        "[SPACE] Suara  |  [V] Mode 3D  |  [S] Foto  |  [G] GIF  |  [M] Mute  |  [P] Pause  |  [C] Kamera  |  [R] Putar  |  [F] Mirror  |  [Q] Keluar",
        (22, 704),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (135, 150, 175),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main() -> int:
    cfg_path = Path(__file__).resolve().parent / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    engine = VisionEngine(cfg)
    copilot = CopilotWorker(cfg)
    cam = CameraStream(
        cfg.get("source", 0),
        width=int(cfg.get("camera_width", 640)),
        height=int(cfg.get("camera_height", 480)),
    )
    cam.mirror = bool(cfg.get("mirror", False))
    cam.rotation_deg = int(cfg.get("rotation_deg", 0))

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, 1280, 720)

    assets_dir = Path(__file__).resolve().parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    fps_ema = 20.0
    prev_t = time.perf_counter()
    paused = False
    last_frame: np.ndarray | None = None
    last_result = None
    gif_frames: list[Image.Image] = []
    gif_recording = False
    gif_last_sample_t = 0.0
    gif_target_frames = 32

    def _save_gif_async(frames_to_save: list[Image.Image], out_path: Path) -> None:
        if not frames_to_save:
            return
        frames_to_save[0].save(
            out_path,
            save_all=True,
            append_images=frames_to_save[1:],
            duration=100,
            loop=0,
            optimize=True,
        )

    try:
        while True:
            if not paused or last_frame is None:
                frame = cam.read()
                if frame is None:
                    time.sleep(0.01)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
                    continue
                last_frame = frame
                now = time.perf_counter()
                dt = max(now - prev_t, 1e-4)
                prev_t = now
                fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / dt)
                last_result = engine.process_frame(last_frame)

                if last_result.zone_status == "BAHAYA":
                    copilot.trigger(
                        last_frame,
                        {
                            "zone_status": last_result.zone_status,
                            "hazards": last_result.hazards,
                            "best_dir": last_result.best_dir,
                        },
                        force=False,
                    )

            rec_label = f"[REC GIF {len(gif_frames)}/{gif_target_frames}]" if gif_recording else ""
            hud = compose_hud(
                last_result,
                fps_ema,
                engine,
                copilot,
                f"Index {cam.source}" if isinstance(cam.source, int) else "Stream",
                paused,
                rec_gif_progress=rec_label,
            )
            if gif_recording and (time.perf_counter() - gif_last_sample_t) >= 0.10:
                gif_last_sample_t = time.perf_counter()
                small_rgb = cv2.cvtColor(cv2.resize(hud, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                gif_frames.append(Image.fromarray(small_rgb))
                if len(gif_frames) >= gif_target_frames:
                    gif_recording = False
                    threading.Thread(
                        target=_save_gif_async,
                        args=(gif_frames[:], assets_dir / "demo_preview.gif"),
                        daemon=True,
                    ).start()
                    gif_frames.clear()
                    copilot.last_message = "GIF demo tersimpan ke assets/demo_preview.gif"
                    copilot.last_source = "Capture"
            cv2.imshow(WINDOW_TITLE, hud)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key == ord(" ") and last_frame is not None and last_result is not None:
                copilot.trigger(
                    last_frame,
                    {
                        "zone_status": last_result.zone_status,
                        "hazards": last_result.hazards,
                        "best_dir": last_result.best_dir,
                    },
                    force=True,
                )
            elif key in (ord("v"), ord("V")):
                engine.toggle_3d_view()
            elif key in (ord("s"), ord("S")):
                out_png = assets_dir / f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(out_png), hud)
                copilot.last_message = f"Screenshot tersimpan: {out_png.name}"
                copilot.last_source = "Capture"
            elif key in (ord("g"), ord("G")) and not gif_recording:
                gif_frames.clear()
                gif_recording = True
                gif_last_sample_t = 0.0
            elif key in (ord("m"), ord("M")):
                copilot.toggle_mute()
            elif key in (ord("p"), ord("P")):
                paused = not paused
            elif key in (ord("c"), ord("C")):
                cam.switch_camera()
            elif key in (ord("r"), ord("R")):
                cam.rotation_deg = (cam.rotation_deg + 90) % 360
            elif key in (ord("f"), ord("F")):
                cam.mirror = not cam.mirror
    finally:
        cam.close()
        copilot.stop()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
