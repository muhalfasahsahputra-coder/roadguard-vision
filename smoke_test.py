import argparse
import asyncio
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from app import compose_hud
from copilot_worker import CopilotWorker, _synthesize_mp3_bytes
from vision_engine import DEPTH_PRESETS, VisionEngine


def main() -> int:
    parser = argparse.ArgumentParser(description="RoadGuard Vision device-agnostic functional smoke test")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution to verify non-GPU fallback")
    args = parser.parse_args()

    cuda_ok = torch.cuda.is_available() and not args.cpu
    if cuda_ok:
        print(f"Running on CUDA ({torch.cuda.get_device_name(0)})")
    else:
        print("Running on CPU" + (" (forced via --cpu)" if args.cpu else " (CUDA unavailable, using fallback)"))

    cfg = yaml.safe_load((Path(__file__).resolve().parent / "config.yaml").read_text(encoding="utf-8"))
    assert DEPTH_PRESETS["outdoor"] == "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"

    engine = VisionEngine(cfg, device_override="cpu" if args.cpu else None)
    assert engine.is_metric_depth, "Expected Depth-Anything-V2-Metric-Indoor-Small-hf to report metric depth!"
    copilot = CopilotWorker(cfg)
    assert copilot.ai_mode_label == "Local 3D Rule (Async TTS)", copilot.ai_mode_label

    try:
        dummy = np.full((480, 640, 3), 90, dtype=np.uint8)
        engine.process_frame(dummy)  # warmup
        t0 = time.perf_counter()
        n_frames = 3 if engine.device == "cpu" else 6
        res = None
        for _ in range(n_frames):
            res = engine.process_frame(dummy)
        fps = n_frames / max(time.perf_counter() - t0, 1e-6)
        assert res is not None and res.rgb_vis.shape == (480, 640, 3) and res.lidar_vis.shape == (480, 640, 3)

        assert engine.toggle_3d_view() == "POINTCLOUD"
        res_pc = engine.process_frame(dummy)
        assert res_pc.lidar_vis.shape == (480, 640, 3)
        assert engine.toggle_3d_view() == "HYBRID"

        # Verify flat-wall sensitivity (uniform Z=0.75m across frame -> MUST trigger BAHAYA Dinding/Penghalang!)
        orig_est = engine._estimate_depth
        engine._estimate_depth = lambda _f: np.full((480, 640), 0.75, dtype=np.float32)
        engine._cached_z_meters = None
        wall_res = engine.process_frame(dummy)
        assert wall_res.zone_status == "BAHAYA", f"Flat wall missed: {wall_res.zone_status}"
        assert any("Dinding" in h["label"] for h in wall_res.hazards), wall_res.hazards

        # Verify partial side-intrusion (obstacle only on left corridor edge x: 0.25..0.38, y: 0.25..0.75 at Z=0.85m)
        def _side_intrusion(_f):
            z = np.full((480, 640), 3.6, dtype=np.float32)
            z[120:360, 160:245] = 0.85
            return z

        engine._estimate_depth = _side_intrusion
        engine._cached_z_meters = None
        side_res = engine.process_frame(dummy)
        assert side_res.zone_status == "BAHAYA", f"Partial intrusion missed: {side_res.zone_status}"
        assert side_res.best_dir == "kanan", f"Expected escape kanan, got {side_res.best_dir}"
        engine._estimate_depth = orig_est

        hud = compose_hud(side_res, fps, engine, copilot, "SmokeTest", paused=False)
        assert hud.shape == (720, 1280, 3), f"Unexpected HUD shape: {hud.shape}"

        alert = copilot.build_rule_based_alert(
            {"zone_status": "BAHAYA", "hazards": side_res.hazards, "best_dir": side_res.best_dir}
        )
        assert "kanan" in alert

        try:
            mp3_bytes = asyncio.run(_synthesize_mp3_bytes("Tes sistem pemandu tiga dimensi siap.", cfg["tts_voice"]))
            print(f"edge-tts synthesized {len(mp3_bytes)} bytes")
            assert len(mp3_bytes) > 100
        except Exception as exc:
            print(f"edge-tts skipped (offline/network error): {exc}")

        print(f"SMOKE TEST PASSED | Device: {engine.device_label} | Metric3D: {engine.is_metric_depth} | FPS: {fps:.1f}")
        return 0
    finally:
        copilot.stop()


if __name__ == "__main__":
    raise SystemExit(main())
