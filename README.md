# RoadGuard Vision — Single-Camera 3D ADAS & Smart Glasses Co-Pilot

Demo *Computer Vision* berarsitektur dua jalur asinkron (**System 1** Real-Time 3D Perception + **System 2** Instant Spatial Voice Co-Pilot) bergaya Tesla Vision untuk konsep **Kacamata Pintar Pemandu Jalan** (kamera HP *Landscape* atau webcam laptop ke proyektor 16:9).

## Fitur Utama
- **System 1 (Real-Time 3D Metric Vision di GPU CUDA / CPU):**
  - Deteksi 80 kelas COCO `ultralytics` (`yolo11n.pt` atau open-vocabulary `yolov8s-worldv2.pt` via `config.yaml`).
  - Pelacakan multi-objek & zona koridor parsial (`sv.ByteTrack`, `sv.PolygonZone` 9-anchor + deteksi tumpang-tindih parsial >=12% tepi objek).
  - **Virtual LiDAR 3D Metrik** (`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`) yang memproyeksikan piksel menjadi *3D Point Cloud* $(X, Y, Z)$ dalam **meter**:
    - Mendeteksi **dinding polos, pintu tertutup, tiang, maupun ujung meja** yang masuk koridor bahu (`±0.50 m`) tanpa bergantung pada label YOLO.
    - Dua tampilan 3D via tombol **`[V]`**: **Metric Depth + Top-Down 3D BEV Radar** atau **Full 3D Chase-Cam Point Cloud**.
- **System 2 (Zero-Latency Spatial Voice):**
  - Mode default `use_gemini: false` (`3D Spatial Local (0ms)`) langsung memberi arahan menghindar dalam Bahasa Indonesia berdasarkan jarak & celah 3D terlapang, lengkap dengan *radar chime* ala Tesla dan cache suara `edge-tts` (`id-ID-ArdiNeural`).

## Instalasi (Clone dari GitHub)
1. Clone repositori dan masuk ke folder proyek:
   ```powershell
   git clone https://github.com/muhalfasahsahputra-coder/roadguard-vision.git
   cd roadguard-vision
   ```
2. Pastikan **Python 3.12** terpasang, lalu buat virtual environment dan install dependensi:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip install -r requirements.txt
   ```
   *(Jika memakai `uv`: `uv pip install --index-strategy unsafe-best-match -r requirements.txt`. Untuk PC tanpa GPU NVIDIA CUDA, ganti baris `torch==...+cu126` & `torchvision==...+cu126` di `requirements.txt` ke versi `torch` & `torchvision` standar).*
3. *(Opsional)* Jika ingin memakai Gemini API (`use_gemini: true` di `config.yaml`), salin `.env.example` menjadi `.env` dan isi `GEMINI_API_KEY`.

## Persiapan Kamera HP (Landscape)
1. Pasang **Iriun Webcam** / **DroidCam** di HP & laptop (posisi HP **Landscape**), jalankan aplikasi, lalu tekan **`[C]`** untuk pindah ke kamera HP (`Index 1/2`), atau pakai URL **IP Webcam** di `config.yaml`.

## Menjalankan Aplikasi
```powershell
.\.venv\Scripts\python.exe app.py
```

## Kontrol Keyboard Saat Demo
- `[SPACE]` : Paksa pemandu suara menganalisis kondisi depan sekarang
- `[V]` : Ganti mode visual 3D (`Metric LiDAR + BEV Radar` ↔ `Full 3D Point-Cloud`)
- `[M]` : Mute / Unmute suara & radar chime
- `[P]` : Pause / Resume video
- `[C]` : Ganti indeks kamera (`0` → `1` → `2`)
- `[R]` : Putar orientasi kamera (`0° / 90° / 180° / 270°`)
- `[F]` : Flip / Mirror horizontal
- `[Q]` : Keluar dengan bersih

## Open-Source Credits
- [`ultralytics/ultralytics`](https://github.com/ultralytics/ultralytics) — Object Detection (`yolo11n.pt` / `yolov8s-worldv2.pt`)
- [`roboflow/supervision`](https://github.com/roboflow/supervision) — `ByteTrack`, `PolygonZone`, & Annotators
- [`DepthAnything/Depth-Anything-V2`](https://github.com/DepthAnything/Depth-Anything-V2) — Metric Indoor Monocular 3D Depth
- [`rany2/edge-tts`](https://github.com/rany2/edge-tts) — Indonesian Neural TTS (`id-ID-ArdiNeural`)
- [`googleapis/python-genai`](https://github.com/googleapis/python-genai) — Optional Gemini Vision Co-Pilot
