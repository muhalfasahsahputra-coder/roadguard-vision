from dataclasses import dataclass, field
import math
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2
import numpy as np
import supervision as sv
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLO

ID_LABELS = {
    "person": "Orang",
    "chair": "Kursi",
    "couch": "Sofa",
    "dining table": "Meja",
    "bench": "Bangku",
    "backpack": "Tas",
    "handbag": "Tas",
    "suitcase": "Koper",
    "bottle": "Botol",
    "cup": "Gelas",
    "cell phone": "HP",
    "laptop": "Laptop",
    "tv": "Layar/TV",
    "keyboard": "Keyboard",
    "mouse": "Mouse",
    "book": "Buku",
    "refrigerator": "Kulkas",
    "bed": "Kasur",
    "door": "Pintu",
    "potted plant": "Tanaman",
    "umbrella": "Payung",
    "vase": "Vas",
    "bicycle": "Sepeda",
    "motorcycle": "Motor",
    "car": "Mobil",
    "bus": "Bus",
    "truck": "Truk",
    "dog": "Anjing",
    "cat": "Kucing",
}

STATUS_BGR = {
    "AMAN": (118, 230, 0),
    "WASPADA": (0, 196, 255),
    "BAHAYA": (68, 30, 255),
}

ANCHOR_POSITIONS = [
    sv.Position.TOP_LEFT,
    sv.Position.TOP_CENTER,
    sv.Position.TOP_RIGHT,
    sv.Position.CENTER_LEFT,
    sv.Position.CENTER,
    sv.Position.CENTER_RIGHT,
    sv.Position.BOTTOM_LEFT,
    sv.Position.BOTTOM_CENTER,
    sv.Position.BOTTOM_RIGHT,
]


@dataclass
class FrameResult:
    rgb_vis: np.ndarray
    lidar_vis: np.ndarray
    zone_status: str
    hazards: list[dict] = field(default_factory=list)
    corridor_meters: dict[str, float] = field(default_factory=dict)
    best_dir: str = "lurus"
    nearest_m: float = 4.0


DEPTH_PRESETS = {
    "indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
}


class VisionEngine:
    GRID_STEP = 4

    def __init__(self, cfg: dict, device_override: str | None = None):
        self.cfg = cfg
        if device_override in ("cuda", "cpu"):
            self.device = device_override
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            short = gpu_name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
            self.device_label = f"CUDA ({short})"
        else:
            self.device_label = "CPU"

        model_name = cfg.get("detector_model", "yolo11n.pt")
        self.conf_threshold = float(cfg.get("conf_threshold", 0.28))
        target_classes = cfg.get("target_classes") or []

        self.detector = YOLO(model_name)
        if "world" in model_name.lower() and target_classes:
            self.detector.set_classes(target_classes)
            self.allowed_class_ids = None
        elif target_classes:
            wanted = {c.lower() for c in target_classes}
            ids = [cid for cid, cname in self.detector.names.items() if cname.lower() in wanted]
            self.allowed_class_ids = ids if ids else None
        else:
            self.allowed_class_ids = None

        self.tracker = sv.ByteTrack()
        self._zone_shape: tuple[int, int] | None = None
        self.polygon_px: np.ndarray | None = None
        self.zone: sv.PolygonZone | None = None
        self._zone_mask: np.ndarray | None = None
        self._ray_x: np.ndarray | None = None
        self._ray_y: np.ndarray | None = None

        palette = {
            "AMAN": sv.Color(0, 230, 118),
            "WASPADA": sv.Color(255, 196, 0),
            "BAHAYA": sv.Color(255, 30, 68),
        }
        self._box_ann = {k: sv.BoxAnnotator(color=c, thickness=2) for k, c in palette.items()}
        self._lbl_ann = {
            k: sv.LabelAnnotator(
                color=c,
                text_color=sv.Color(15, 18, 24) if k != "BAHAYA" else sv.Color(255, 255, 255),
                text_scale=0.48,
                text_thickness=1,
                text_padding=4,
            )
            for k, c in palette.items()
        }
        self._trace_ann = sv.TraceAnnotator(thickness=2, trace_length=24)

        self.scene_mode = str(cfg.get("scene_mode", "indoor")).lower()
        depth_model_id = (cfg.get("depth_model") or "").strip() or DEPTH_PRESETS.get(
            self.scene_mode, DEPTH_PRESETS["indoor"]
        )
        self.depth_every_n = max(int(cfg.get("depth_every_n_frames", 3)), 1)
        cmap_name = str(cfg.get("depth_colormap", "TURBO")).upper()
        self.colormap = cv2.COLORMAP_INFERNO if cmap_name == "INFERNO" else cv2.COLORMAP_TURBO

        self.depth_processor = AutoImageProcessor.from_pretrained(depth_model_id)
        self.depth_model = AutoModelForDepthEstimation.from_pretrained(depth_model_id).to(self.device).eval()
        self.is_metric_depth = getattr(self.depth_model.config, "depth_estimation_type", "") == "metric"
        self.max_depth_m = float(
            getattr(self.depth_model.config, "max_depth", 80.0 if self.scene_mode == "outdoor" else 20.0)
        )

        self.view_3d_mode = "HYBRID"  # "HYBRID" (Metric Depth + BEV Radar) | "POINTCLOUD" (Full 3D)
        self._frame_idx = 0
        self._cached_z_meters: np.ndarray | None = None

    def toggle_3d_view(self) -> str:
        self.view_3d_mode = "POINTCLOUD" if self.view_3d_mode == "HYBRID" else "HYBRID"
        return self.view_3d_mode

    def _ensure_zone(self, h: int, w: int) -> None:
        if self._zone_shape == (h, w) and self.zone is not None:
            return
        poly_norm = self.cfg.get(
            "danger_zone_polygon",
            [[0.18, 0.12], [0.82, 0.12], [0.95, 0.98], [0.05, 0.98]],
        )
        self.polygon_px = np.array([[int(px * w), int(py * h)] for px, py in poly_norm], dtype=np.int32)
        self.zone = sv.PolygonZone(polygon=self.polygon_px, triggering_anchors=ANCHOR_POSITIONS)

        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask_u8, [self.polygon_px], 1)
        self._zone_mask = mask_u8.astype(bool)

        # Precompute pinhole back-projection ray multipliers on subsampled 3D grid
        step = self.GRID_STEP
        u = np.arange(0, w, step, dtype=np.float32)
        v = np.arange(0, h, step, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        f = 0.82 * float(w)
        self._ray_x = (uu - 0.5 * float(w)) / f
        self._ray_y = (vv - 0.5 * float(h)) / f

        self._zone_shape = (h, w)
        self._cached_z_meters = None

    def _estimate_depth(self, bgr_frame: np.ndarray) -> np.ndarray:
        h, w = bgr_frame.shape[:2]
        pil_img = Image.fromarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
        inputs = self.depth_processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            if self.device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.depth_model(**inputs)
            else:
                outputs = self.depth_model(**inputs)

            pred = outputs.predicted_depth.unsqueeze(1).float()
            interp = torch.nn.functional.interpolate(pred, size=(h, w), mode="bicubic", align_corners=False)
            pred_np = interp.squeeze().detach().cpu().numpy()

        if self.is_metric_depth:
            return np.clip(pred_np, 0.20, self.max_depth_m).astype(np.float32)
        # Fallback conversion if a relative disparity model is configured
        return np.clip(3.5 / np.maximum(pred_np, 0.25), 0.20, 12.0).astype(np.float32)

    @staticmethod
    def _render_bev_radar(
        x_3d: np.ndarray,
        y_3d: np.ndarray,
        z_sub: np.ndarray,
        tunnel_hw: float,
        danger_m: float,
        caution_m: float,
        best_dir: str,
        size: tuple[int, int] = (210, 220),
    ) -> np.ndarray:
        rw, rh = size
        radar = np.full((rh, rw, 3), (12, 16, 24), dtype=np.uint8)
        cx, cy = rw // 2, rh - 14
        max_z, max_x = 4.0, 2.0
        scale_z = (rh - 26) / max_z
        scale_x = (rw * 0.5 - 10) / max_x

        # Range arcs (1m, 2m, 3m)
        for rm in (1.0, 2.0, 3.0):
            r_px = int(rm * scale_z)
            cv2.circle(radar, (cx, cy), r_px, (38, 48, 66), 1, cv2.LINE_AA)
            cv2.putText(radar, f"{int(rm)}m", (cx + 4, cy - r_px + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (105, 120, 145), 1)

        # Physical body-width tunnel lines (+-tunnel_hw meters)
        tx_l = int(cx - tunnel_hw * scale_x)
        tx_r = int(cx + tunnel_hw * scale_x)
        cv2.line(radar, (tx_l, 8), (tx_l, cy), (70, 95, 130), 1, cv2.LINE_AA)
        cv2.line(radar, (tx_r, 8), (tx_r, cy), (70, 95, 130), 1, cv2.LINE_AA)

        # Project body-height 3D points into top-down X-Z occupancy grid
        valid = (y_3d >= -0.45) & (y_3d <= 0.48) & (z_sub <= max_z) & (np.abs(x_3d) <= max_x)
        vx, vz = x_3d[valid], z_sub[valid]
        px = np.clip((cx + vx * scale_x).astype(np.int32), 0, rw - 1)
        pz = np.clip((cy - vz * scale_z).astype(np.int32), 0, rh - 1)

        in_tunnel = np.abs(vx) <= tunnel_hw
        red = in_tunnel & (vz <= danger_m)
        amber = (~red) & (vz <= caution_m)
        cyan = ~(red | amber)

        radar[pz[cyan], px[cyan]] = (210, 175, 45)
        radar[pz[amber], px[amber]] = (0, 196, 255)
        radar[pz[red], px[red]] = (68, 30, 255)

        # Ego smart-glasses marker & steering guidance vector
        tri = np.array([[cx, cy - 8], [cx - 7, cy + 5], [cx + 7, cy + 5]], dtype=np.int32)
        cv2.fillPoly(radar, [tri], (240, 245, 255))
        dx = -28 if best_dir == "kiri" else (28 if best_dir == "kanan" else 0)
        cv2.arrowedLine(radar, (cx, cy - 10), (cx + dx, cy - 42), (118, 230, 0), 2, cv2.LINE_AA, tipLength=0.32)

        cv2.rectangle(radar, (0, 0), (rw - 1, rh - 1), (60, 80, 110), 1)
        cv2.putText(radar, "3D BEV RADAR", (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 220, 255), 1, cv2.LINE_AA)
        return radar

    @staticmethod
    def _render_perspective_pointcloud(
        x_3d: np.ndarray,
        y_3d: np.ndarray,
        z_sub: np.ndarray,
        tunnel_hw: float,
        danger_m: float,
        caution_m: float,
        size: tuple[int, int] = (640, 480),
    ) -> np.ndarray:
        vw, vh = size
        canvas = np.full((vh, vw, 3), (10, 13, 20), dtype=np.uint8)

        # Chase camera: 0.70m behind & 0.65m above glasses, pitched 22 deg down
        pitch = math.radians(22.0)
        cp, sp = math.cos(pitch), math.sin(pitch)
        f = 520.0

        def _proj(px: np.ndarray, py: np.ndarray, pz: np.ndarray):
            dx = px
            dy = py + 0.65
            dz = pz + 0.70
            rx = dx
            ry = dy * cp - dz * sp
            rz = dy * sp + dz * cp
            ok = rz > 0.25
            rz_safe = np.maximum(rz, 0.25)
            u = (0.5 * vw + f * (rx / rz_safe)).astype(np.int32)
            v = (0.48 * vh + f * (ry / rz_safe)).astype(np.int32)
            ok &= (u >= 0) & (u < vw) & (v >= 0) & (v < vh)
            return u, v, ok

        mask = z_sub <= 4.8
        u, v, ok = _proj(x_3d[mask], y_3d[mask], z_sub[mask])
        zv = z_sub[mask][ok]
        xv = x_3d[mask][ok]
        yv = y_3d[mask][ok]
        u, v = u[ok], v[ok]

        # Colorize 3D points by physical danger/body/floor geometry
        colors = np.zeros((zv.size, 3), dtype=np.uint8)
        is_floor = yv > 0.48
        is_danger = (~is_floor) & (np.abs(xv) <= tunnel_hw) & (zv <= danger_m)
        is_warn = (~is_floor) & (~is_danger) & (zv <= caution_m)
        is_safe = ~(is_floor | is_danger | is_warn)

        colors[is_floor] = (48, 56, 70)
        colors[is_safe] = (205, 165, 45)
        colors[is_warn] = (0, 196, 255)
        colors[is_danger] = (68, 30, 255)

        # Draw far-to-near painter's order so close obstacles cleanly occlude background
        order = np.argsort(-zv)
        u, v, colors = u[order], v[order], colors[order]
        canvas[v, u] = colors
        canvas[np.minimum(v + 1, vh - 1), u] = colors
        canvas[v, np.minimum(u + 1, vw - 1)] = colors

        # 3D wireframe of the user's physical walking tunnel (X: +-tunnel_hw, Y: -0.45..0.48, Z: 0.3..2.5m)
        corners = np.array(
            [
                [-tunnel_hw, -0.45, 0.3], [tunnel_hw, -0.45, 0.3],
                [tunnel_hw, 0.48, 0.3], [-tunnel_hw, 0.48, 0.3],
                [-tunnel_hw, -0.45, 2.5], [tunnel_hw, -0.45, 2.5],
                [tunnel_hw, 0.48, 2.5], [-tunnel_hw, 0.48, 2.5],
            ],
            dtype=np.float32,
        )
        cu, cv, _ = _proj(corners[:, 0], corners[:, 1], corners[:, 2])
        pts = [(int(cu[i]), int(cv[i])) for i in range(8)]
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
            cv2.line(canvas, pts[a], pts[b], (110, 230, 170), 1, cv2.LINE_AA)
        return canvas

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        h, w = frame.shape[:2]
        self._ensure_zone(h, w)

        if self._cached_z_meters is None or (self._frame_idx % self.depth_every_n == 0):
            self._cached_z_meters = self._estimate_depth(frame)
        self._frame_idx += 1

        z_meters = self._cached_z_meters
        step = self.GRID_STEP
        z_sub = z_meters[::step, ::step]
        gh, gw = z_sub.shape
        x_3d = self._ray_x[:gh, :gw] * z_sub
        y_3d = self._ray_y[:gh, :gw] * z_sub

        thresh_cfg = self.cfg.get("depth_thresholds", {})
        caution_m = float(thresh_cfg.get("caution_m", 2.00))
        danger_m = float(thresh_cfg.get("danger_m", 1.20))
        tunnel_hw = float(thresh_cfg.get("tunnel_half_width_m", 0.50))
        min_overlap = float(thresh_cfg.get("min_corridor_overlap", 0.12))

        # 1. 3D Corridor Clearance in real meters (rejecting floor & ceiling)
        body_band = (y_3d >= -0.45) & (y_3d <= 0.48)

        def _sector_m(mask: np.ndarray) -> float:
            vals = z_sub[mask]
            return float(np.percentile(vals, 20)) if vals.size >= 15 else 4.0

        corridor_meters = {
            "kiri": _sector_m(body_band & (x_3d < -0.10)),
            "tengah": _sector_m(body_band & (np.abs(x_3d) <= 0.45)),
            "kanan": _sector_m(body_band & (x_3d > 0.10)),
        }
        if corridor_meters["tengah"] > caution_m:
            best_dir = "lurus"
        else:
            best_dir = "kiri" if corridor_meters["kiri"] >= corridor_meters["kanan"] else "kanan"

        # 2. YOLO + ByteTrack + Partial-Overlap Ego-POV Collision Fusion
        res = self.detector(
            frame,
            conf=self.conf_threshold,
            classes=self.allowed_class_ids,
            device=self.device,
            verbose=False,
        )[0]
        dets = sv.Detections.from_ultralytics(res)
        dets = self.tracker.update_with_detections(dets)
        in_zone_mask = self.zone.trigger(detections=dets) if len(dets) > 0 else np.zeros(0, dtype=bool)

        statuses: list[str] = []
        labels: list[str] = []
        hazards: list[dict] = []
        yolo_covered = np.zeros((gh, gw), dtype=bool)

        for i in range(len(dets)):
            x1, y1, x2, y2 = dets.xyxy[i]
            bw, bh = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
            ix1 = max(int(x1 + 0.08 * bw), 0)
            iy1 = max(int(y1 + 0.08 * bh), 0)
            ix2 = min(max(int(x2 - 0.08 * bw), ix1 + 4), w)
            iy2 = min(max(int(y2 - 0.08 * bh), iy1 + 4), h)

            dist_m = float(np.percentile(z_meters[iy1:iy2, ix1:ix2], 25))
            poly_overlap = float(np.mean(self._zone_mask[iy1:iy2, ix1:ix2]))

            gx1, gy1 = max(ix1 // step, 0), max(iy1 // step, 0)
            gx2, gy2 = min(max(ix2 // step, gx1 + 1), gw), min(max(iy2 // step, gy1 + 1), gh)
            box_x3d = x_3d[gy1:gy2, gx1:gx2]
            box_y3d = y_3d[gy1:gy2, gx1:gx2]
            tunnel_3d_frac = float(np.mean((np.abs(box_x3d) <= tunnel_hw) & (box_y3d >= -0.48) & (box_y3d <= 0.55)))

            in_collision_path = bool(in_zone_mask[i]) or (poly_overlap >= min_overlap) or (tunnel_3d_frac >= min_overlap)
            cx = 0.5 * (x1 + x2)
            pos = "kiri" if cx < 0.38 * w else ("kanan" if cx > 0.62 * w else "depan tengah")

            cid = int(dets.class_id[i]) if dets.class_id is not None else -1
            raw_cls = str(self.detector.names.get(cid, "objek"))
            id_cls = ID_LABELS.get(raw_cls.lower(), raw_cls)
            tid = int(dets.tracker_id[i]) if dets.tracker_id is not None else i

            if in_collision_path and dist_m <= danger_m:
                st = "BAHAYA"
            elif (in_collision_path and dist_m <= caution_m) or (dist_m <= danger_m * 0.85):
                st = "WASPADA"
            else:
                st = "AMAN"

            statuses.append(st)
            labels.append(f"#{tid} {id_cls} {dist_m:.1f}m {st}")
            if st in ("BAHAYA", "WASPADA"):
                yolo_covered[gy1:gy2, gx1:gx2] = True
                hazards.append({"label": id_cls, "pos": pos, "dist_m": dist_m, "status": st})

        # 3. 3D Point-Cloud Unlabelled Obstacle & Wall Clustering (walls, doors, pillars, partial edges)
        intrusion = (~yolo_covered) & (np.abs(x_3d) <= tunnel_hw) & body_band & (z_sub <= caution_m)
        contours, _ = cv2.findContours(intrusion.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_cells = max(int(0.018 * gh * gw), 18)
        blobs_3d: list[tuple[int, int, int, int, str, float, str]] = []

        for cnt in contours:
            if cv2.contourArea(cnt) < min_cells:
                continue
            gx, gy, gw_b, gh_b = cv2.boundingRect(cnt)
            blob_dist_m = float(np.percentile(z_sub[gy : gy + gh_b, gx : gx + gw_b], 20))
            bx1, by1 = gx * step, gy * step
            bx2, by2 = min((gx + gw_b) * step, w), min((gy + gh_b) * step, h)
            st = "BAHAYA" if blob_dist_m <= danger_m else "WASPADA"
            name = "Dinding/Penghalang" if (bx2 - bx1) >= 0.42 * w else "Rintangan 3D"
            cx_b = 0.5 * (bx1 + bx2)
            pos = "kiri" if cx_b < 0.38 * w else ("kanan" if cx_b > 0.62 * w else "depan tengah")
            blobs_3d.append((bx1, by1, bx2, by2, name, blob_dist_m, st))
            hazards.append({"label": name, "pos": pos, "dist_m": blob_dist_m, "status": st})

        # Determine overall zone status
        if any(h_item["status"] == "BAHAYA" for h_item in hazards):
            zone_status = "BAHAYA"
        elif any(h_item["status"] == "WASPADA" for h_item in hazards):
            zone_status = "WASPADA"
        else:
            zone_status = "AMAN"

        hazards.sort(key=lambda item: (0 if item["status"] == "BAHAYA" else 1, item["dist_m"]))
        nearest_m = hazards[0]["dist_m"] if hazards else corridor_meters["tengah"]

        # Refine steering away from primary hazard side when left/right clearance is tied or hazard is on one side
        if hazards and best_dir == "lurus":
            best_dir = "kiri" if corridor_meters["kiri"] >= corridor_meters["kanan"] else "kanan"
        if hazards and abs(corridor_meters["kiri"] - corridor_meters["kanan"]) < 0.35:
            top_pos = hazards[0]["pos"]
            if top_pos == "kiri" and corridor_meters["kanan"] >= 1.0:
                best_dir = "kanan"
            elif top_pos == "kanan" and corridor_meters["kiri"] >= 1.0:
                best_dir = "kiri"

        # --- Left RGB Panel Annotation ---
        rgb_vis = frame.copy()
        zone_bgr = STATUS_BGR[zone_status]
        overlay = rgb_vis.copy()
        cv2.fillPoly(overlay, [self.polygon_px], zone_bgr)
        cv2.addWeighted(overlay, 0.14, rgb_vis, 0.86, 0.0, rgb_vis)
        cv2.polylines(rgb_vis, [self.polygon_px], True, zone_bgr, 2, cv2.LINE_AA)

        if len(dets) > 0 and dets.tracker_id is not None:
            rgb_vis = self._trace_ann.annotate(scene=rgb_vis, detections=dets)

        status_arr = np.array(statuses) if statuses else np.empty(0, dtype=str)
        for level in ("AMAN", "WASPADA", "BAHAYA"):
            mask = status_arr == level
            if np.any(mask):
                sub_dets = dets[mask]
                sub_lbls = [lbl for lbl, keep in zip(labels, mask) if keep]
                rgb_vis = self._box_ann[level].annotate(scene=rgb_vis, detections=sub_dets)
                rgb_vis = self._lbl_ann[level].annotate(scene=rgb_vis, detections=sub_dets, labels=sub_lbls)

        for bx1, by1, bx2, by2, name, b_dist, st in blobs_3d:
            b_bgr = STATUS_BGR[st]
            cv2.rectangle(rgb_vis, (bx1, by1), (bx2, by2), b_bgr, 2, cv2.LINE_AA)
            tag = f"[3D] {name} {b_dist:.1f}m {st}"
            ty = max(by1 - 6, 18)
            cv2.rectangle(rgb_vis, (bx1, ty - 16), (min(bx1 + len(tag) * 9 + 8, w), ty + 4), b_bgr, -1)
            cv2.putText(rgb_vis, tag, (bx1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # Navigation direction pill on RGB HUD
        if zone_status == "AMAN":
            nav_txt = "JALUR AMAN: LURUS"
        elif best_dir == "kiri":
            nav_txt = f"<< HINDAR KE KIRI ({nearest_m:.1f}m)"
        elif best_dir == "kanan":
            nav_txt = f"HINDAR KE KANAN >> ({nearest_m:.1f}m)"
        else:
            nav_txt = f"PELAN / BERHENTI ({nearest_m:.1f}m)"

        cv2.rectangle(rgb_vis, (12, 10), (310, 42), (16, 20, 28), -1)
        cv2.rectangle(rgb_vis, (12, 10), (310, 42), zone_bgr, 2)
        cv2.putText(rgb_vis, nav_txt, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 248, 252), 2, cv2.LINE_AA)

        # --- Right 3D LiDAR Panel ---
        if self.view_3d_mode == "POINTCLOUD":
            lidar_vis = self._render_perspective_pointcloud(x_3d, y_3d, z_sub, tunnel_hw, danger_m, caution_m, (640, 480))
            bev = self._render_bev_radar(x_3d, y_3d, z_sub, tunnel_hw, danger_m, caution_m, best_dir, (180, 188))
            lidar_vis[480 - 196 : 480 - 8, 640 - 188 : 640 - 8] = bev
            title_3d = f"3D POINT CLOUD | Terdekat: {nearest_m:.1f}m"
        else:
            # Fixed-scale metric closeness heatmap (indoor 0.3..4.2m | outdoor 0.3..12.0m)
            vis_far = 12.0 if self.scene_mode == "outdoor" else 4.20
            closeness = np.clip((vis_far - z_meters) / (vis_far - 0.30), 0.0, 1.0)
            lidar_vis = cv2.applyColorMap((closeness * 255.0).astype(np.uint8), self.colormap)
            if (w, h) != (640, 480):
                lidar_vis = cv2.resize(lidar_vis, (640, 480), interpolation=cv2.INTER_AREA)
            sx_r, sy_r = 640.0 / w, 480.0 / h
            poly_r = (self.polygon_px.astype(np.float32) * np.array([sx_r, sy_r])).astype(np.int32)
            cv2.polylines(lidar_vis, [poly_r], True, (220, 240, 255), 1, cv2.LINE_AA)
            for i in range(len(dets)):
                x1, y1, x2, y2 = dets.xyxy[i]
                cv2.rectangle(
                    lidar_vis,
                    (int(x1 * sx_r), int(y1 * sy_r)),
                    (int(x2 * sx_r), int(y2 * sy_r)),
                    STATUS_BGR[statuses[i]],
                    1,
                    cv2.LINE_AA,
                )
            for bx1, by1, bx2, by2, _, _, st in blobs_3d:
                cv2.rectangle(
                    lidar_vis,
                    (int(bx1 * sx_r), int(by1 * sy_r)),
                    (int(bx2 * sx_r), int(by2 * sy_r)),
                    STATUS_BGR[st],
                    2,
                    cv2.LINE_AA,
                )
            bev = self._render_bev_radar(x_3d, y_3d, z_sub, tunnel_hw, danger_m, caution_m, best_dir, (210, 220))
            lidar_vis[480 - 228 : 480 - 8, 640 - 218 : 640 - 8] = bev
            title_3d = f"METRIC 3D LiDAR + BEV | Terdekat: {nearest_m:.1f}m"

        cv2.rectangle(lidar_vis, (8, 8), (375, 36), (12, 16, 24), -1)
        cv2.putText(lidar_vis, title_3d, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        return FrameResult(
            rgb_vis=rgb_vis,
            lidar_vis=lidar_vis,
            zone_status=zone_status,
            hazards=hazards,
            corridor_meters=corridor_meters,
            best_dir=best_dir,
            nearest_m=nearest_m,
        )
