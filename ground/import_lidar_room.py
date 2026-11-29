"""1-Command iPhone 12 Pro LiDAR Room Importer (Scaniverse / Polycam / 3d Scanner App .glb/.obj).

Converts a 45-second iPhone LiDAR living-room scan into:
  1. Aligned Z-up room mesh (carpet shifted cleanly to z = 0.00 m) + texture (for sim-before-real!)
  2. Automatic room_bounds [xmin, xmax, ymin, ymax, 0.0, ceiling_z]
  3. Automatic padded 3D static furniture boxes [cx, cy, cz, hx, hy, hz] (sofas, tables, lamps)
  4. Annotated metric top-down floorplan.png (read off exact gate coords in 30 seconds!)
  5. Ready-to-edit track JSON compatible directly with ground/run_fpv.py!

Usage (from ground/):
    uv run python import_lidar_room.py --scan ~/Downloads/my_living_room.glb --out-dir ./my_room
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import trimesh


def _load_and_align_scan(scan_path: Path, y_up: bool = True):
    """Load .glb/.obj scene, rotate ARKit Y-up -> Z-up if needed, shift floor to z=0 and center XY."""
    loaded = trimesh.load(str(scan_path))
    if isinstance(loaded, trimesh.Scene):
        meshes = []
        for node_name in loaded.graph.nodes_geometry:
            T, geom_name = loaded.graph[node_name]
            m = loaded.geometry[geom_name].copy()
            m.apply_transform(T)
            meshes.append(m)
        if not meshes:
            raise RuntimeError(f"No triangle geometry found in {scan_path}")
        mesh = trimesh.util.concatenate(meshes)
    else:
        mesh = loaded.copy()

    if y_up:
        # glTF 2.0 (.glb/.gltf) is ALWAYS Y-up by spec; use vertical-extent heuristic only for .obj/.ply
        v0 = np.asarray(mesh.vertices, dtype=np.float64)
        ext = np.percentile(v0, 98, axis=0) - np.percentile(v0, 2, axis=0)
        is_gltf = scan_path.suffix.lower() in (".glb", ".gltf")
        if is_gltf or ext[1] < ext[2] * 0.92:
            Rx90 = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
            mesh.apply_transform(Rx90)

    v = np.asarray(mesh.vertices, dtype=np.float64)
    # Level small ARKit scan tilt (1-5 deg) via RANSAC floor-plane fit on bottom vertices!
    z_lo_all, z_hi_all = float(np.percentile(v[:, 2], 1)), float(np.percentile(v[:, 2], 99))
    low_pts = v[v[:, 2] < z_lo_all + 0.25 * max(z_hi_all - z_lo_all, 1.0)]
    if len(low_pts) >= 50:
        rng = np.random.default_rng(0)
        sub_fl = low_pts[rng.choice(len(low_pts), size=min(4000, len(low_pts)), replace=False)]
        best_n, best_cnt = np.array([0.0, 0.0, 1.0]), -1
        for _ in range(40):
            p3 = sub_fl[rng.choice(len(sub_fl), size=3, replace=False)]
            nrm = np.cross(p3[1] - p3[0], p3[2] - p3[0])
            nn = float(np.linalg.norm(nrm))
            if nn < 1e-4:
                continue
            nrm /= nn
            if nrm[2] < 0:
                nrm = -nrm
            if nrm[2] < 0.94:  # ignore walls/sofas (>20 deg from horizontal)
                continue
            d = np.abs((sub_fl - p3[0]) @ nrm)
            cnt = int(np.sum(d < 0.03))
            if cnt > best_cnt:
                best_cnt = cnt
                best_n = nrm
        if best_cnt > 100 and best_n[2] < 0.9999:
            axis = np.cross(best_n, np.array([0.0, 0.0, 1.0]))
            s_ang = float(np.linalg.norm(axis))
            if s_ang > 1e-5:
                R_lvl = trimesh.transformations.rotation_matrix(math.asin(min(1.0, s_ang)), axis / s_ang)
                mesh.apply_transform(R_lvl)
                v = np.asarray(mesh.vertices, dtype=np.float64)

    # Detect dominant floor Z via 2 cm histogram in the bottom 30% of vertical range
    z_lo_all, z_hi_all = float(np.percentile(v[:, 2], 1)), float(np.percentile(v[:, 2], 99))
    low_z = v[v[:, 2] < z_lo_all + 0.30 * max(z_hi_all - z_lo_all, 1.0), 2]
    hist, edges = np.histogram(low_z, bins=max(10, int((low_z.max() - low_z.min()) / 0.02)))
    floor_z = float(0.5 * (edges[int(np.argmax(hist))] + edges[int(np.argmax(hist)) + 1]))

    cx = 0.5 * (float(np.percentile(v[:, 0], 2)) + float(np.percentile(v[:, 0], 98)))
    cy = 0.5 * (float(np.percentile(v[:, 1], 2)) + float(np.percentile(v[:, 1], 98)))
    mesh.apply_translation([-cx, -cy, -floor_z])
    v = np.asarray(mesh.vertices, dtype=np.float64)

    xmin, xmax = float(np.percentile(v[:, 0], 1.5)), float(np.percentile(v[:, 0], 98.5))
    ymin, ymax = float(np.percentile(v[:, 1], 1.5)), float(np.percentile(v[:, 1], 98.5))
    zmax = float(np.percentile(v[:, 2], 98.5))
    room_bounds = [round(xmin, 2), round(xmax, 2), round(ymin, 2), round(ymax, 2), 0.0, round(max(zmax, 2.0), 2)]
    return mesh, room_bounds


def extract_furniture_boxes(vertices: np.ndarray, room_bounds: list[float],
                            cell_m: float = 0.06, pad_m: float = 0.06, max_boxes: int = 12) -> list[list[float]]:
    """Cluster interior furniture vertices (excluding floor, ceiling, and outer walls)
    into padded 3D axis-aligned keep-out boxes [cx, cy, cz, hx, hy, hz]."""
    xmin, xmax, ymin, ymax, _, zmax = room_bounds
    wall_margin = 0.22
    # Cap top Z at min(zmax - 0.45, 1.95) so doorway lintels never bridge open doorways shut!
    mask = (
        (vertices[:, 0] > xmin + wall_margin) & (vertices[:, 0] < xmax - wall_margin) &
        (vertices[:, 1] > ymin + wall_margin) & (vertices[:, 1] < ymax - wall_margin) &
        (vertices[:, 2] > 0.22) & (vertices[:, 2] < min(zmax - 0.45, 1.95))
    )
    pts = vertices[mask]
    if len(pts) < 50:
        return []

    gw = max(8, int(math.ceil((xmax - xmin) / cell_m)))
    gh = max(8, int(math.ceil((ymax - ymin) / cell_m)))
    grid = np.zeros((gh, gw), dtype=np.uint8)
    ix = np.clip(((pts[:, 0] - xmin) / cell_m).astype(int), 0, gw - 1)
    iy = np.clip(((pts[:, 1] - ymin) / cell_m).astype(int), 0, gh - 1)
    grid[iy, ix] = 255
    k3 = np.ones((3, 3), np.uint8)
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, k3)
    grid = cv2.morphologyEx(grid, cv2.MORPH_OPEN, k3)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
    boxes = []
    for lbl in range(1, n_lbl):
        area_cells = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_cells < 6:  # skip tiny < 0.02 m^2 noise
            continue
        x0 = xmin + stats[lbl, cv2.CC_STAT_LEFT] * cell_m
        x1 = x0 + stats[lbl, cv2.CC_STAT_WIDTH] * cell_m
        y0 = ymin + stats[lbl, cv2.CC_STAT_TOP] * cell_m
        y1 = y0 + stats[lbl, cv2.CC_STAT_HEIGHT] * cell_m
        # Slice vertices belonging to THIS exact connected component (never adjacent furniture in AABB!)
        sub = pts[labels[iy, ix] == lbl]
        if len(sub) < 20:
            continue
        z_bot_p5 = float(np.percentile(sub[:, 2], 5))
        z_bot_p25 = float(np.percentile(sub[:, 2], 25))
        z_top = float(np.percentile(sub[:, 2], 98))
        # Preserve elevated overhanging tabletops (even with thin legs!) while grounding solid sofas at z=0
        if z_bot_p25 > 0.58 and z_top - z_bot_p25 < 0.35:
            z_lo = max(0.0, z_bot_p25 - pad_m)
        else:
            z_lo = 0.0 if z_bot_p5 < 0.45 else max(0.0, z_bot_p5 - pad_m)
        z_hi = min(zmax, z_top + pad_m)
        cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z_lo + z_hi)
        hx = 0.5 * (x1 - x0) + pad_m
        hy = 0.5 * (y1 - y0) + pad_m
        hz = 0.5 * (z_hi - z_lo)
        boxes.append((area_cells, [round(cx, 3), round(cy, 3), round(cz, 3), round(hx, 3), round(hy, 3), round(hz, 3)]))

    boxes.sort(key=lambda t: -t[0])
    return [b[1] for b in boxes[:max_boxes]]


def render_floorplan(vertices: np.ndarray, room_bounds: list[float], boxes: list[list[float]],
                     gates: list[dict], out_png: Path):
    xmin, xmax, ymin, ymax, _, zmax = room_bounds
    W, H = 900, 900
    pad = 50
    scale = min((W - 2 * pad) / max(xmax - xmin, 1.0), (H - 2 * pad) / max(ymax - ymin, 1.0))
    ox = 0.5 * W - 0.5 * (xmin + xmax) * scale
    oy = 0.5 * H + 0.5 * (ymin + ymax) * scale
    def _px(x, y):
        return int(round(ox + x * scale)), int(round(oy - y * scale))

    img = np.full((H, W, 3), 248, dtype=np.uint8)
    for gx in range(int(math.floor(xmin)) - 1, int(math.ceil(xmax)) + 2):
        p1, p2 = _px(gx, ymin - 0.5), _px(gx, ymax + 0.5)
        cv2.line(img, p1, p2, (225, 225, 225), 1)
        cv2.putText(img, f"x={gx}", (p1[0] + 2, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 110, 110), 1)
    for gy in range(int(math.floor(ymin)) - 1, int(math.ceil(ymax)) + 2):
        p1, p2 = _px(xmin - 0.5, gy), _px(xmax + 0.5, gy)
        cv2.line(img, p1, p2, (225, 225, 225), 1)
        cv2.putText(img, f"y={gy}", (6, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 110, 110), 1)

    # Scatter furniture & wall vertices
    m_lo = (vertices[:, 2] >= 0.20) & (vertices[:, 2] <= 1.05)
    m_hi = (vertices[:, 2] > 1.05) & (vertices[:, 2] <= zmax - 0.25)
    for mask, col in [(m_lo, (130, 185, 240)), (m_hi, (120, 45, 30))]:
        pts = vertices[mask]
        if len(pts) > 80000:
            pts = pts[::len(pts) // 80000]
        u = np.round(ox + pts[:, 0] * scale).astype(int)
        vv = np.round(oy - pts[:, 1] * scale).astype(int)
        ok = (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
        img[vv[ok], u[ok]] = col

    # Draw extracted padded furniture SDF boxes
    for i, b in enumerate(boxes):
        cx, cy, cz, hx, hy, hz = b
        p1, p2 = _px(cx - hx, cy + hy), _px(cx + hx, cy - hy)
        cv2.rectangle(img, p1, p2, (0, 60, 210), 2)
        cv2.putText(img, f"O{i} z<{cz+hz:.2f}m", (p1[0] + 3, p1[1] + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 40, 180), 1, cv2.LINE_AA)

    # Draw suggested default gates
    for gi, g in enumerate(gates):
        p = _px(g["pos"][0], g["pos"][1])
        cv2.circle(img, p, 8, (0, 175, 60), -1)
        cv2.putText(img, f"G{gi}", (p[0] + 10, p[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 120, 30), 2)

    cv2.putText(img, f"iPhone LiDAR Room Import | bounds={room_bounds} | {len(boxes)} obstacles",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_png), img)


def main():
    ap = argparse.ArgumentParser(description="Import an iPhone 12 Pro LiDAR Scaniverse/Polycam .glb/.obj room scan")
    ap.add_argument("--scan", required=True, help="Path to .glb or .obj scan file")
    ap.add_argument("--out-dir", required=True, help="Output directory for my_room.json, floorplan.png, and aligned room.obj")
    ap.add_argument("--z-up", action="store_true", help="Pass if scan is already Z-up (skip ARKit Y-up -> Z-up rotation)")
    ap.add_argument("--pad", type=float, default=0.06, help="Outward safety padding (m) around detected furniture boxes")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh, room_bounds = _load_and_align_scan(Path(args.scan), y_up=(not args.z_up))
    v = np.asarray(mesh.vertices, dtype=np.float64)
    boxes = extract_furniture_boxes(v, room_bounds, pad_m=args.pad)

    # Build a clean starter 6-gate oval inside the room bounds (edit coordinates from floorplan.png!)
    xmin, xmax, ymin, ymax, _, zmax = room_bounds
    rx = max(0.8, 0.5 * (xmax - xmin) - 0.85)
    ry = max(0.8, 0.5 * (ymax - ymin) - 0.85)
    cx_r, cy_r = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    z_g = min(1.30, max(0.50, 0.55 * zmax))
    pts = [[cx_r + rx * math.cos(2 * math.pi * k / 6), cy_r + ry * math.sin(2 * math.pi * k / 6), z_g] for k in range(6)]
    # Nudge any starter gate out of detected furniture boxes (clear 0.35 m gate radius!)
    for p in pts:
        for _ in range(10):
            hit = False
            for cx_b, cy_b, cz_b, hx_b, hy_b, hz_b in boxes:
                if (abs(p[0] - cx_b) < hx_b + 0.38 and abs(p[1] - cy_b) < hy_b + 0.38
                        and abs(p[2] - cz_b) < hz_b + 0.35):
                    hit = True
                    dx, dy = p[0] - cx_b, p[1] - cy_b
                    nrm = max(math.hypot(dx, dy), 1e-4)
                    p[0] = float(np.clip(p[0] + 0.25 * dx / nrm, xmin + 0.55, xmax - 0.55))
                    p[1] = float(np.clip(p[1] + 0.25 * dy / nrm, ymin + 0.55, ymax - 0.55))
            if not hit:
                break
    gates = []
    for k in range(6):
        t = np.array(pts[(k + 1) % 6]) - np.array(pts[(k - 1) % 6])
        t = t / max(float(np.linalg.norm(t)), 1e-6)
        gates.append({
            "pos": [round(float(x), 3) for x in pts[k]],
            "normal": [round(float(x), 4) for x in t],
            "radius": 0.35,
        })

    # Launch pad cleanly 1.35 m in front of Gate 0
    g0p, g0n = np.array(gates[0]["pos"]), np.array(gates[0]["normal"])
    pad_xy = np.clip(g0p[:2] - g0n[:2] * 1.35, [xmin + 0.5, ymin + 0.5], [xmax - 0.5, ymax - 0.5])
    pad_yaw = math.degrees(math.atan2(g0p[1] - pad_xy[1], g0p[0] - pad_xy[0]))

    track_cfg = {
        "drone": {
            "profile_id": 3,
            "cells": 2,
            "twr_cap": 2.6,
            "hover_throttle": 0.28,
            "gamma": 2.0,
            "min_idle": 0.04,
            "floor_z": 0.03,
            "crsf_delay_ticks": 5,
        },
        "camera": {
            "pitch_deg": 20.0,
            "delay_ticks": 6,
            "mount_rad": [0.0, 0.0, 0.0],
        },
        "launch_pad": {
            "start_gate_idx": 0,
            "xy": [round(float(pad_xy[0]), 3), round(float(pad_xy[1]), 3)],
            "yaw_deg": round(float(pad_yaw), 1),
            "hover_z": round(float(max(z_g, 0.52)), 2),
        },
        "room_bounds": room_bounds,
        "gates": gates,
        "obstacles": boxes,
    }
    json_p = out_dir / "my_room.json"
    json_p.write_text(json.dumps(track_cfg, indent=2))
    render_floorplan(v, room_bounds, boxes, gates, out_dir / "floorplan.png")
    mesh.export(str(out_dir / "room_aligned.obj"))

    print(f"Imported iPhone LiDAR scan -> {out_dir}")
    print(f"  room_bounds : {room_bounds}")
    print(f"  obstacles   : {len(boxes)} padded 3D furniture boxes extracted")
    print(f"  files       : {json_p}, {out_dir / 'floorplan.png'}, {out_dir / 'room_aligned.obj'}")


if __name__ == "__main__":
    main()
