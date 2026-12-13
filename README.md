# RoadGuard Vision — Single-Camera 3D ADAS & Smart Glasses Co-Pilot

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Status: Research Prototype](https://img.shields.io/badge/Status-Experimental%20Prototype-orange.svg)](#known-limitations--safe-use-disclaimer)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![PyTorch CUDA / CPU](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C.svg)](requirements.txt)
[![Depth Anything V2 Metric](https://img.shields.io/badge/3D%20Depth-Depth%20Anything%20V2%20Metric-00B4D8.svg)](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf)

**RoadGuard Vision** is an **experimental portfolio and research prototype** (not production-ready) for real-time monocular 3D obstacle perception and spatial guidance, adapted for wearable **Smart Navigation Glasses** or a landscape smartphone camera streamed to a laptop/projector. It fuses **YOLOv11** multi-object tracking with **Depth Anything V2 Metric** 3D point-cloud reconstruction to estimate nearby obstacles and unlabelled physical barriers (walls, closed doors, pillars, table edges) before impact.

> [!CAUTION]
> **Not Production-Ready & Not for Real-Road Reliance:** RoadGuard Vision is a prototype built for controlled indoor demonstrations and technical evaluation. Its monocular 3D distance estimates and end-to-end latency are **not physically ground-truth validated** and **not zero-latency**. **Never rely on this software as a sole or primary safety navigation tool on real roads, sidewalks, or in traffic.**

> **Language Note:** The codebase and documentation are in English, while the on-screen HUD navigation pills and spoken voice alerts are localized in **Bahasa Indonesia** (`id-ID-ArdiNeural`) for live local demonstration.

<p align="center">
  <img src="assets/demo_preview.gif" alt="RoadGuard Vision 3D Split-Screen Demo" width="760"/>
</p>

---

## Interface Overview

The split-screen `1280×720` HUD displays real-time object tracking and corridor clearance on the left, live 3D metric depth / point-cloud visualization on the right, and telemetry + voice co-pilot status along the bottom bar. Press **`[V]`** at any time to switch between the two 3D rendering modes:

| Hybrid Mode (Metric Depth + 3D BEV Radar) | Full 3D Chase-Cam Point Cloud Mode |
| :---: | :---: |
| ![Hybrid 3D HUD](assets/hud_hybrid_3d.png) | ![Point Cloud 3D HUD](assets/hud_pointcloud_3d.png) |

---

## Dual-Pathway Architecture (System 1 & System 2)

To prevent network I/O or audio playback from stalling real-time video perception, RoadGuard Vision separates fast frame processing (**System 1**) from asynchronous decision delivery and voice synthesis (**System 2**):

```mermaid
flowchart LR
    CAM["Camera Stream (Webcam / DroidCam / Iriun / IP Cam)"] --> S1["System 1: VisionEngine (Main Thread)"]
    S1 --> YOLO["YOLOv11n + ByteTrack (80 COCO Classes)"]
    S1 --> DEPTH["Depth-Anything-V2 Metric (Cached every N frames)"]
    DEPTH --> PC["3D Pinhole Unprojection (X, Y, Z in meters)"]
    YOLO --> FUSION["9-Anchor + >=12% Partial-Overlap & 3D Wall Clustering"]
    PC --> FUSION
    FUSION --> HUD["Split-Screen 3D HUD (RGB + LiDAR / Point-Cloud + BEV Radar)"]
    FUSION -->|"BAHAYA or [SPACE]"| S2["System 2: CopilotWorker (Background Thread)"]
    S2 --> RULE["Local 3D Spatial Rule (~1 us) / Optional Gemini"]
    S2 --> CHIME["Synthesized Radar Chime (pygame)"]
    RULE --> TTS["Async Edge-TTS (In-Memory Cache + Streaming MP3)"]
```

---

## Technical Pipeline & 3D Collision Formulation

1. **Uncalibrated Monocular 3D Point-Cloud Reconstruction (`vision_engine.py`)**:
   - Uses `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` by default (`scene_mode: "indoor"`, max 20 m) or `Depth-Anything-V2-Metric-Outdoor-Small-hf` (`scene_mode: "outdoor"`, Virtual KITTI 2, max 80 m) to estimate per-pixel relative-to-scale depth $Z(u, v)$ without per-frame min-max normalization collapse on flat walls.
   - Subsampled pinhole back-projection on a `160×120` grid using **assumed uncalibrated intrinsics** ($f \approx 0.82\,W$) maps each pixel to estimated 3D coordinates $(X, Y, Z)$:
     $$X = \frac{u - c_x}{f} Z, \quad Y = \frac{v - c_y}{f} Z$$
   - Vertical rays outside body clearance ($Y \notin [-0.45\text{ m},\; +0.48\text{ m}]$) are filtered out so floors and ceilings do not trigger false obstacle alerts. These meter values are **model estimates only** and have **not been ground-truth validated** against physical LiDAR or rangefinders.
2. **Partial-Overlap Ego-POV Collision Detection**:
   - Solves single-anchor (`BOTTOM_CENTER`) blind spots in close ego-POV scenes by configuring `sv.PolygonZone` with **all 9 bounding-box anchors** combined with a $\ge 12\%$ 2D polygon / 3D physical shoulder-tunnel ($|X| \le 0.50\text{ m}$) intersection rule (`min_corridor_overlap: 0.12`).
   - Obstacles entering the walking corridor are scored using the 25th-percentile surface distance inside the inset bounding box: `BAHAYA` ($\le 1.20\text{ m}$), `WASPADA` ($\le 2.00\text{ m}$), or `AMAN`.
3. **Unlabelled 3D Wall & Barrier Clustering**:
   - Body-height 3D points inside $|X| \le 0.50\text{ m}$ and $Z \le 2.00\text{ m}$ outside tracked YOLO boxes are clustered via OpenCV contours (`cv2.findContours`), labeling wide close surfaces as `[3D] Dinding/Penghalang` and protruding edges as `[3D] Rintangan 3D`.
4. **Low-Latency Local Spatial Decision with Asynchronous Voice Feedback (`copilot_worker.py`)**:
   - By default (`use_gemini: false`), System 2 makes deterministic Indonesian steering decisions locally in **microseconds** based on 3-sector (`kiri`, `tengah`, `kanan`) 3D corridor clearance and plays a pre-synthesized dual-tone radar chime via `pygame` on `BAHAYA`.
   - Spoken voice (`id-ID-ArdiNeural`) is handled asynchronously via `edge-tts` into in-memory `BytesIO` buffers with startup pre-warming and an in-memory phrase cache—avoiding video stalls while allowing network TTS synthesis for uncached phrases. This is **not zero-latency**; true camera-to-ear hardware latency (webcam/Wi-Fi stream + inference + OS audio buffer) has **not been formally benchmarked or validated**. *(Optional `gemini-3.5-flash` vision narration can be enabled in `config.yaml`.)*

---

## Performance Benchmarks & Verification

### Measured End-to-End Pipeline Benchmarks (`benchmark.py`)
Measured on `640×480` input frames + `1280×720` full HUD composition (including `torch.cuda.synchronize()` on GPU) using **AMD Ryzen 7 170 (8 cores / 16 threads)** and **NVIDIA GeForce RTX 3050 6GB Laptop GPU**:

| Device | Precision | `depth_every_n_frames` | Avg FPS | Mean Latency (ms) | P95 Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| NVIDIA RTX 3050 6GB (CUDA) | FP16 (AMP) | `3` *(default)* | **9.6** | 104.0 | 177.1 |
| NVIDIA RTX 3050 6GB (CUDA) | FP16 (AMP) | `1` *(every frame)* | **6.6** | 152.5 | 212.6 |
| AMD Ryzen 7 170 (CPU) | FP32 | `3` *(default)* | **2.0** | 497.6 | 1240.3 |
| AMD Ryzen 7 170 (CPU) | FP32 | `1` *(every frame)* | **0.8** | 1247.7 | 1390.8 |

* **System 1 headless smoke benchmark (`smoke_test.py`):** `14.2 FPS` on RTX 3050 CUDA / `2.3 FPS` on CPU fallback.
* **System 2 Local Spatial Decision (`100-run avg`):** `1.0 µs` (`< 0.1 ms`) for rule evaluation only—**not end-to-end audio/zero-latency**, as it excludes camera capture lag, OS audio buffering, and asynchronous `edge-tts` network synthesis on uncached phrases.
* **Validation Scope:** `benchmark.py` and `smoke_test.py` measure **software execution timing and synthetic logic checks only**; physical 3D metric accuracy and real-world end-to-end latency have **not been validated**.
* **Pre-trained Model Baselines:** Uses unmodified official weights (`yolo11n.pt` pre-trained on COCO; `Depth-Anything-V2-Metric-Indoor-Small-hf` / `Outdoor-Small-hf` pre-trained on Hypersim / Virtual KITTI 2). Reproduce software timing numbers locally with `python benchmark.py`.

### Automated Functional Verification (`smoke_test.py`)
Both `python smoke_test.py` (CUDA) and `python smoke_test.py --cpu` (forced CPU fallback) pass and verify:
- Dual 3D HUD rendering (`HYBRID` & `POINTCLOUD` modes) and metric depth configuration.
- Close uniform flat-wall detection ($Z = 0.75\text{ m}$ with zero YOLO boxes) triggering `BAHAYA` (`Dinding/Penghalang`).
- Partial side-corridor intrusion ($Z = 0.85\text{ m}$ on left tunnel edge only) triggering `BAHAYA` with escape steering to `kanan`.
- Local Indonesian alert generation and `edge-tts` audio stream synthesis.

---

## Installation & Usage

### 1. Clone & Install Dependencies

**Portable CPU / Cross-Platform Setup:**
```powershell
git clone https://github.com/muhalfasahsahputra-coder/roadguard-vision.git
cd roadguard-vision
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**NVIDIA GPU (CUDA 12.6) Setup:**
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt
```

*(Optional) To enable Gemini multimodal narration, copy `.env.example` to `.env`, set `GEMINI_API_KEY`, and set `use_gemini: true` in `config.yaml`.*

### 2. Smartphone Camera Setup (Landscape)
1. Install **Iriun Webcam** or **DroidCam** on both your smartphone and laptop, mount/hold the phone in **Landscape**, and connect via USB or the same Wi-Fi/hotspot.
2. Run the app and press **`[C]`** to switch from the laptop webcam (`Index 0`) to the phone camera (`Index 1` / `2`), or set an **IP Webcam** stream URL (e.g., `"http://192.168.43.1:8080/video"`) directly in `config.yaml`.

### 3. Run Application, Smoke Tests & Benchmarks
```powershell
.\.venv\Scripts\python.exe app.py            # Launch live Split-Screen 3D HUD
.\.venv\Scripts\python.exe smoke_test.py     # Functional verification (auto CUDA/CPU)
.\.venv\Scripts\python.exe smoke_test.py --cpu
.\.venv\Scripts\python.exe benchmark.py      # Hardware FPS & latency benchmark
```

### 4. Scene Presets (`config.yaml`)
- `scene_mode: "indoor"` *(default)* — Uses `Depth-Anything-V2-Metric-Indoor-Small-hf` (0.2–20 m).
- `scene_mode: "outdoor"` — Switches to `Depth-Anything-V2-Metric-Outdoor-Small-hf` (Virtual KITTI 2, 0.2–80 m).
- `detector_model` — Defaults to `"yolo11n.pt"` (all 80 COCO classes); supports `"yolov8s-worldv2.pt"` open-vocabulary detection by populating `target_classes`.

### 5. Keyboard Controls
| Key | Action | Key | Action |
| :---: | :--- | :---: | :--- |
| `[SPACE]` | Force immediate voice guidance | `[P]` | Pause / Resume video |
| `[V]` | Toggle 3D mode (`Hybrid` ↔ `Point-Cloud`) | `[C]` | Cycle camera index (`0 → 1 → 2`) |
| `[S]` | Save HUD screenshot (`assets/*.png`) | `[R]` | Rotate camera (`0°/90°/180°/270°`) |
| `[G]` | Record ~3.2s HUD demo GIF (`assets/demo_preview.gif`) | `[F]` | Flip / Mirror horizontally |
| `[M]` | Mute / Unmute radar chime & voice | `[Q]` | Quit cleanly |

---

## Known Limitations & Safe-Use Disclaimer

* **Not Production-Ready:** This codebase is an **experimental research and portfolio prototype**. It lacks hardware-in-the-loop certification, fault-tolerant watchdogs, and real-world clinical or automotive validation.
* **Unvalidated & Uncalibrated 3D Estimates:** 3D back-projection assumes a generic horizontal focal length ($f = 0.82\,W$) and relies on monocular depth estimation without ground-truth rangefinder calibration. Ultra-wide (`0.5×`) smartphone lenses will skew estimated meter distances and require tuning `danger_m` / `tunnel_half_width_m` in `config.yaml`.
* **Optical Edge Cases:** Transparent glass doors, mirrors, uniform specular glare, and severe low-light motion blur degrade monocular depth accuracy.
* **Asynchronous Audio & Unvalidated End-to-End Latency:** The system is **not zero-latency**. Camera streaming (USB/Wi-Fi), GPU/CPU inference, OS audio buffers, and uncached `edge-tts` network requests all add delay. If offline, the radar chime and on-screen HUD text still operate, while uncached voice synthesis is skipped.
* **Real-Road Safety Warning:** **Never use or rely on RoadGuard Vision as a sole or primary safety navigation tool on real roads, sidewalks, or in live traffic.** It is not a certified medical mobility aid or automotive ADAS system.

---

## License & Third-Party Notices

This project's source code is licensed under the **[MIT License](LICENSE)** (`Copyright (c) 2026 Muh. Alfasah`).

Pre-trained model weights and third-party libraries remain governed by their respective upstream licenses:

| Component | Upstream Project | License |
| :--- | :--- | :--- |
| Object Detection | [`ultralytics/ultralytics`](https://github.com/ultralytics/ultralytics) (`yolo11n.pt`) | AGPL-3.0 (or Ultralytics Enterprise) |
| Metric Monocular Depth | [`DepthAnything/Depth-Anything-V2`](https://github.com/DepthAnything/Depth-Anything-V2) (`Small`) | Apache-2.0 |
| Tracking & Zones | [`roboflow/supervision`](https://github.com/roboflow/supervision) | MIT |
| Depth Inference Runtime | [`huggingface/transformers`](https://github.com/huggingface/transformers) | Apache-2.0 |
| Neural TTS | [`rany2/edge-tts`](https://github.com/rany2/edge-tts) | LGPL-3.0 |
| Optional VLM Co-Pilot | [`googleapis/python-genai`](https://github.com/googleapis/python-genai) | Apache-2.0 |
