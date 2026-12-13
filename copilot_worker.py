import asyncio
import io
import os
from pathlib import Path
import threading
import time

import cv2
from dotenv import load_dotenv
import edge_tts
from google import genai
from google.genai import types
import numpy as np
import pygame


async def _synthesize_mp3_bytes(text: str, voice: str) -> bytes:
    buf = bytearray()
    comm = edge_tts.Communicate(text, voice)
    async for chunk in comm.stream():
        if chunk.get("type") == "audio":
            buf.extend(chunk["data"])
    return bytes(buf)


def _make_radar_chime() -> pygame.mixer.Sound | None:
    try:
        sr = 24000
        dur1, dur2 = 0.08, 0.10
        t1 = np.linspace(0, dur1, int(sr * dur1), False)
        t2 = np.linspace(0, dur2, int(sr * dur2), False)
        s1 = np.sin(2 * np.pi * 880 * t1) * np.linspace(1.0, 0.25, t1.size)
        s2 = np.sin(2 * np.pi * 1175 * t2) * np.linspace(1.0, 0.05, t2.size)
        mono = (np.concatenate([s1, s2]) * 14000).astype(np.int16)
        stereo = np.column_stack([mono, mono])
        return pygame.sndarray.make_sound(stereo)
    except Exception:
        return None


class CopilotWorker:
    def __init__(self, cfg: dict):
        load_dotenv(Path(__file__).resolve().parent / ".env")
        self.cooldown_sec = float(cfg.get("copilot_cooldown_sec", 3.5))
        self.gemini_model = cfg.get("gemini_model", "gemini-3.5-flash")
        self.tts_voice = cfg.get("tts_voice", "id-ID-ArdiNeural")
        self.use_gemini = bool(cfg.get("use_gemini", False))

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if self.use_gemini and api_key and api_key != "your_gemini_api_key_here":
            self._client = genai.Client(api_key=api_key)
            self.ai_mode_label = f"Gemini ({self.gemini_model})"
        else:
            self._client = None
            self.ai_mode_label = "3D Spatial Local (0ms)"

        self.muted = False
        self._running = True
        self._last_trigger_t = 0.0
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._pending: tuple[np.ndarray, dict] | None = None
        self._tts_cache: dict[str, bytes] = {}

        self.last_message = "Sistem siap. Sensor 3D LiDAR aktif tanpa jeda."
        self.last_source = "3D Spatial Local"
        self.last_time_str = "--:--:--"

        self._audio_ok = False
        self._chime_sound = None
        try:
            pygame.mixer.init(frequency=24000, size=-16, channels=2)
            self._chime_sound = _make_radar_chime()
            self._audio_ok = True
        except Exception:
            self._audio_ok = False

        self._prewarm_thread = threading.Thread(target=self._prewarm_common_tts, daemon=True)
        self._prewarm_thread.start()

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _prewarm_common_tts(self) -> None:
        phrases = (
            "Jalur di depan aman dan lapang, silakan lanjut melangkah.",
            "Awas dinding dekat di depan tengah, geser ke kiri.",
            "Awas dinding dekat di depan tengah, geser ke kanan.",
            "Awas rintangan dekat di depan tengah, geser ke kiri.",
            "Awas rintangan dekat di depan tengah, geser ke kanan.",
        )
        for phrase in phrases:
            if not self._running:
                break
            if phrase in self._tts_cache:
                continue
            try:
                mp3 = asyncio.run(_synthesize_mp3_bytes(phrase, self.tts_voice))
                if mp3:
                    self._tts_cache[phrase] = mp3
            except Exception:
                break

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted and self._audio_ok:
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass
        return self.muted

    def trigger(self, frame_bgr: np.ndarray, summary: dict, force: bool = False) -> bool:
        now = time.perf_counter()
        if not force and (now - self._last_trigger_t) < self.cooldown_sec:
            return False

        self._last_trigger_t = now
        if summary.get("zone_status") == "BAHAYA" and not self.muted and self._chime_sound is not None:
            try:
                self._chime_sound.play()
            except Exception:
                pass

        with self._lock:
            self._pending = (frame_bgr.copy(), summary)
            if self._client is not None:
                self.last_message = "AI Co-Pilot menganalisis kondisi depan..."
                self.last_source = "Menganalisis"
        self._event.set()
        return True

    @staticmethod
    def build_rule_based_alert(summary: dict) -> str:
        hazards = summary.get("hazards", [])
        best_dir = summary.get("best_dir", "lurus")
        escape_txt = (
            "geser ke kiri."
            if best_dir == "kiri"
            else ("geser ke kanan." if best_dir == "kanan" else "berhenti sejenak.")
        )
        if not hazards:
            return "Jalur di depan aman dan lapang, silakan lanjut melangkah."
        top = hazards[0]
        raw_lbl = str(top["label"]).lower()
        spoken_lbl = (
            "dinding"
            if "dinding" in raw_lbl
            else ("rintangan" if "rintangan 3d" in raw_lbl else raw_lbl)
        )
        pos = top["pos"]
        if top["status"] == "BAHAYA":
            return f"Awas {spoken_lbl} dekat di {pos}, {escape_txt}"
        return f"Hati-hati ada {spoken_lbl} di {pos}, jalur {best_dir} lebih aman."

    def _ask_gemini(self, frame_bgr: np.ndarray, summary: dict) -> str | None:
        if self._client is None:
            return None
        small = cv2.resize(frame_bgr, (480, 270), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return None

        hazards = summary.get("hazards", [])
        hazard_desc = (
            ", ".join(f"{h['label']} di {h['pos']} ({h['status']})" for h in hazards[:3])
            if hazards
            else "tidak ada objek bahaya"
        )
        best_dir = summary.get("best_dir", "lurus")
        prompt = (
            "Kamu adalah Asisten Suara Kacamata Pintar Pemandu Jalan di Indonesia. "
            f"Sensor mendeteksi: {hazard_desc}. Koridor Virtual LiDAR terlapang: {best_dir}. "
            "Beri 1 kalimat peringatan atau arahan jalan dalam Bahasa Indonesia yang jelas, ramah, "
            "maksimal 16 kata, tanpa tanda bintang atau markdown."
        )
        try:
            resp = self._client.models.generate_content(
                model=self.gemini_model,
                contents=[
                    types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"),
                    prompt,
                ],
            )
            txt = (resp.text or "").strip().replace("*", "").replace("\n", " ")
            return txt if txt else None
        except Exception:
            return None

    def _speak(self, text: str) -> None:
        if self.muted or not self._audio_ok or not text:
            return
        try:
            mp3_bytes = self._tts_cache.get(text)
            if mp3_bytes is None:
                mp3_bytes = asyncio.run(_synthesize_mp3_bytes(text, self.tts_voice))
                if mp3_bytes:
                    self._tts_cache[text] = mp3_bytes
            if not mp3_bytes or self.muted or not self._running:
                return
            pygame.mixer.music.load(io.BytesIO(mp3_bytes), "mp3")
            pygame.mixer.music.play()
            while self._running and not self.muted and pygame.mixer.music.get_busy():
                time.sleep(0.05)
        except Exception:
            pass

    def _loop(self) -> None:
        while self._running:
            self._event.wait(timeout=0.2)
            if not self._running:
                break
            self._event.clear()

            with self._lock:
                job = self._pending
                self._pending = None
            if job is None:
                continue

            frame_bgr, summary = job
            ai_text = self._ask_gemini(frame_bgr, summary)
            if ai_text:
                msg, src = ai_text, self.gemini_model
            else:
                msg = self.build_rule_based_alert(summary)
                src = "3D Spatial Local"

            with self._lock:
                self.last_message = msg
                self.last_source = src
                self.last_time_str = time.strftime("%H:%M:%S")

            self._speak(msg)

    def stop(self) -> None:
        self._running = False
        self._event.set()
        if self._audio_ok:
            try:
                pygame.mixer.music.stop()
                pygame.mixer.quit()
            except Exception:
                pass
        self._thread.join(timeout=2.0)
