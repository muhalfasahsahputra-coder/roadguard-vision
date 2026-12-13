from pathlib import Path
import platform
import time

import cv2
import numpy as np
import torch
import ultralytics
import yaml

from app import compose_hud
from copilot_worker import CopilotWorker
from vision_engine import VisionEngine


def _hardware_summary() -> str:
    cpu = platform.processor() or platform.machine()
    try:
        import subprocess
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
            timeout=5,
        ).strip()
        if out:
            cpu = out
    except Exception:
        pass
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU-only)"
    return f"CPU: {cpu} ({torch.get_num_threads()} torch threads) | GPU: {gpu}"


def _run_device_bench(cfg: dict, device: str, depth_every_n: int, copilot: CopilotWorker, frame: np.ndarray) -> dict:
    run_cfg = dict(cfg)
    run_cfg["depth_every_n_frames"] = depth_every_n
    engine = VisionEngine(run_cfg, device_override=device)

    warmup = 3 if device == "cuda" else 2
    iters = 18 if device == "cuda" else 6

    for _ in range(warmup):
        res = engine.process_frame(frame)
        compose_hud(res, 15.0, engine, copilot, "Bench", paused=False)
    if device == "cuda":
        torch.cuda.synchronize()

    latencies_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        res = engine.process_frame(frame)
        compose_hud(res, 15.0, engine, copilot, "Bench", paused=False)
        if device == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "device": engine.device_label,
        "depth_n": depth_every_n,
        "iters": iters,
        "fps": 1000.0 / max(mean_ms, 1e-6),
        "mean_ms": mean_ms,
        "p95_ms": float(np.percentile(arr, 95)),
    }


def main() -> int:
    cfg = yaml.safe_load((Path(__file__).resolve().parent / "config.yaml").read_text(encoding="utf-8"))
    sample_path = Path(ultralytics.__file__).resolve().parent / "assets" / "zidane.jpg"
    if sample_path.exists():
        img = cv2.resize(cv2.imread(str(sample_path)), (640, 480), interpolation=cv2.INTER_AREA)
    else:
        img = np.full((480, 640, 3), 110, dtype=np.uint8)

    copilot = CopilotWorker(cfg)
    try:
        # Measure local System 2 spatial decision latency
        summary = {
            "zone_status": "BAHAYA",
            "hazards": [{"label": "Kursi", "pos": "depan tengah", "status": "BAHAYA"}],
            "best_dir": "kanan",
        }
        t0 = time.perf_counter()
        for _ in range(100):
            copilot.build_rule_based_alert(summary)
        s2_us = ((time.perf_counter() - t0) / 100.0) * 1e6

        devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
        rows = []
        for dev in devices:
            for depth_n in (3, 1):
                rows.append(_run_device_bench(cfg, dev, depth_n, copilot, img))

        print("=== RoadGuard Vision Hardware Benchmark ===")
        print(_hardware_summary())
        print(f"System 2 Local Spatial Decision (100-run avg): {s2_us:.1f} us (< 0.1 ms)\n")
        print("| Device | Precision | `depth_every_n_frames` | Avg FPS | Mean Latency (ms) | P95 Latency (ms) |")
        print("| :--- | :--- | :---: | :---: | :---: | :---: |")
        for r in rows:
            prec = "FP16 (AMP)" if "CUDA" in r["device"] else "FP32"
            print(
                f"| {r['device']} | {prec} | {r['depth_n']} | {r['fps']:.1f} | {r['mean_ms']:.1f} | {r['p95_ms']:.1f} |"
            )
        return 0
    finally:
        copilot.stop()


if __name__ == "__main__":
    raise SystemExit(main())
