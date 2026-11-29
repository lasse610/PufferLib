"""Evening-2 Zero-Click Real-Video Recorder & Auto-Labeler for CornerNet-Geo Fine-Tuning.

Eliminates manual corner clicking when adapting CornerNet-Geo to your real DIY PVC+LED gates,
real Caddx Ant / C03 fisheye lens, and real living-room lighting:
  1. `--record` captures synchronized undistorted 160x120 frames (via the EXACT calibrated
     equidistant cv2.fisheye LUT used by GeoGateDetector) + CRSF 0x1E attitude during a 3-5 min
     props-off hand-walk around your gates.
  2. `--auto-label` runs anchor detection (existing CornerNet-Geo OR bright-LED contour bootstrap),
     solves 6-DOF camera pose against your calibrated 3D gate map via cv2.SOLVEPNP_SQPNP, and
     projects ALL visible mapped 3D gates cleanly onto every frame -> exports exact
     (X: [N,120,160,3], Y: [N,6,4,3]) `.npz` ready for:
       train_corner_geo.py --data mujoco_cnn_data_6k.npz --extra-data real_walk_labeled.npz

Usage (from ground/):
  1. Record 3-min props-off hand-walk:
       uv run python label_real_walk.py --track my_room_cal.json --crsf-port /dev/cu.usbserial-* --record walk_raw.npz
  2. Auto-label & export training dataset (with optional --review UI):
       uv run python label_real_walk.py --track my_room_cal.json --auto-label walk_raw.npz --out real_walk_labeled.npz --review
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

GROUND = Path(__file__).resolve().parent
sys.path.insert(0, str(GROUND))

from betaflight_sitl.run_bf_mujoco import act_to_bf_aetr_us  # noqa: E402
from calibrate_map import _gate_corners_np, _pnp_init_frame, _project_uv, _rpy_to_R  # noqa: E402
from crsf import CRSF_ADDR_TRANSMITTER, CrsfLink  # noqa: E402
from fpv_sitl.analog_render import TAN_HFOV2, TAN_VFOV2  # noqa: E402
from mujoco_sitl.geo_detector import GeoGateDetector  # noqa: E402
from mujoco_sitl.world import FX_NOM, FY_NOM, H, W  # noqa: E402
from run_fpv import AnalogCaptureThread, _px_to_ekf_norm, load_track_config  # noqa: E402


def _make_undistort_maps(cfg: dict):
    """Build the EXACT 320x240 equidistant undistort LUT matching GeoGateDetector."""
    cam = cfg.get("camera", {})
    D = cam.get("fisheye_D", None)
    if D is None:
        return None, None
    K_in = cam.get("K_in", None)
    if K_in is not None:
        Kin = np.asarray(K_in, dtype=np.float64).copy()
        Kin[0, :] *= 0.5
        Kin[1, :] *= 0.5
    else:
        Kin = np.array([[FX_NOM * 0.5, 0.0, 160.0], [0.0, FY_NOM * 0.5, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Kout = np.array([[FX_NOM * 0.5, 0.0, 160.0], [0.0, FY_NOM * 0.5, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return cv2.fisheye.initUndistortRectifyMap(
        Kin, np.asarray(D, dtype=np.float64).reshape(4, 1), np.eye(3), Kout, (320, 240), cv2.CV_16SC2
    )


def preprocess_frame(bgr_640: np.ndarray, map1, map2) -> np.ndarray:
    """Deinterlace (even field) -> undistort at 320x240 -> resize to 160x120 (exact GeoGateDetector input)."""
    half = bgr_640[0::2, ::2]
    if half.shape[0] != 240 or half.shape[1] != 320:
        half = cv2.resize(half, (320, 240), interpolation=cv2.INTER_LINEAR)
    if map1 is not None:
        half = cv2.remap(half, map1, map2, cv2.INTER_LINEAR)
    return cv2.resize(half, (160, 120), interpolation=cv2.INTER_AREA)


def _bright_led_bootstrap_quads(bgr_160: np.ndarray, val_thresh: int = 200) -> list:
    """Fallback classical bright-LED quad finder for bootstrapping brand-new DIY gates."""
    gray = cv2.cvtColor(bgr_160, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, val_thresh, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if area < 120.0:
            continue
        peri = cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, 0.045 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(4, 2).astype(np.float32) * 4.0  # 160x120 -> 640x480
            out.append((_px_to_ekf_norm(pts), [1, 1, 1, 1], -1, pts))
    return out


def project_all_gates_to_labels(gates: list[dict], cam_pos: np.ndarray, R_bw: np.ndarray,
                                cam_pitch_rad: float, mount_rad: np.ndarray) -> tuple[np.ndarray, int]:
    """Project all mapped 3D gates into 640x480 corner label tensor Y (6, 4, 3) = (px_x, px_y, vis)."""
    Y = np.zeros((6, 4, 3), dtype=np.float32)
    n_vis_gates = 0
    for gi, g in enumerate(gates[:6]):
        cc = _gate_corners_np(g["pos"], g["normal"], g["radius"], 0.0)
        n_ok = 0
        pts_px = []
        for k in range(4):
            uv = _project_uv(cc[k], cam_pos, R_bw, cam_pitch_rad, mount_rad, TAN_HFOV2, TAN_VFOV2)
            if uv is None:
                pts_px.append((0.0, 0.0, 0.0))
                continue
            px = 0.5 * W + uv[0] * TAN_HFOV2 * FX_NOM
            py = 0.5 * H + uv[1] * TAN_VFOV2 * FY_NOM
            vis = 1.0 if (4.0 <= px <= W - 4.0 and 4.0 <= py <= H - 4.0) else 0.0
            if vis > 0.5:
                n_ok += 1
            pts_px.append((px, py, vis))
        if n_ok >= 3:
            # Skip tiny distant gates (< 18 px diagonal)
            vis_xy = np.array([[p[0], p[1]] for p in pts_px if p[2] > 0.5])
            span = float(np.linalg.norm(vis_xy.max(axis=0) - vis_xy.min(axis=0)))
            if span >= 18.0:
                for k in range(4):
                    Y[gi, k] = pts_px[k]
                n_vis_gates += 1
    return Y, n_vis_gates


def _solve_6dof_camera_pnp(dets: list, gates: list[dict], prev_pos: np.ndarray | None = None):
    """Solve full 6-DOF camera pose (R_cw, tvec, cam_pos) directly via cv2.SOLVEPNP_SQPNP on the
    largest 4-corner anchor detection. Completely immune to mount_rad offsets & wrist tilt without CRSF!"""
    K_px = np.array([[FX_NOM, 0.0, 0.5 * W], [0.0, FY_NOM, 0.5 * H], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Pick largest 4-corner quad as anchor
    anchor_px = None
    best_area = -1.0
    for _, val4, _, px in dets:
        if sum(val4) < 4:
            continue
        p = np.asarray(px, dtype=np.float64).reshape(4, 2)
        c = p.mean(axis=0)
        p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
        area = 0.5 * abs(sum(float(p[k, 0] * p[(k + 1) & 3, 1] - p[(k + 1) & 3, 0] * p[k, 1]) for k in range(4)))
        if area > best_area:
            best_area = area
            anchor_px = p
    if anchor_px is None:
        return None, None, None, None

    best_score = -1e9
    best_res = (None, None, None, None)
    for gi, g in enumerate(gates):
        cw = _gate_corners_np(g["pos"], g["normal"], g["radius"], 0.0)
        for flip in (False, True):
            cw_u = cw[::-1] if flip else cw
            for sh in range(4):
                obj = np.ascontiguousarray(np.roll(cw_u, -sh, axis=0), dtype=np.float64)
                ok, rvec, tvec = cv2.solvePnP(obj, anchor_px, K_px, None, flags=cv2.SOLVEPNP_SQPNP)
                if not ok:
                    continue
                R_cw, _ = cv2.Rodrigues(rvec)
                t_c = tvec.reshape(3)
                cam_pos = (-R_cw.T @ t_c).ravel()
                if not np.all(np.isfinite(cam_pos)) or cam_pos[2] < -0.15 or cam_pos[2] > 3.2:
                    continue
                if float((R_cw @ g["pos"] + t_c)[2]) < 0.25:
                    continue
                # Score multi-gate support across all detections in pixel space
                inliers = 0
                err_sum = 0.0
                for _, vd, _, px_o in dets:
                    if sum(vd) < 3:
                        continue
                    po = np.asarray(px_o, dtype=np.float64).reshape(4, 2)
                    b_err = 1e9
                    for go in gates:
                        cwo = _gate_corners_np(go["pos"], go["normal"], go["radius"], 0.0)
                        pc = (R_cw @ cwo.T).T + t_c
                        if np.any(pc[:, 2] < 0.20):
                            continue
                        pr = np.column_stack([0.5 * W + FX_NOM * pc[:, 0] / pc[:, 2],
                                              0.5 * H + FY_NOM * pc[:, 1] / pc[:, 2]])
                        for sho in range(4):
                            for cand in (pr, pr[::-1]):
                                e = float(np.mean(np.linalg.norm(po - np.roll(cand, -sho, axis=0), axis=1)))
                                if e < b_err:
                                    b_err = e
                    if b_err < 25.0:
                        inliers += 1
                        err_sum += b_err
                smooth = -4.0 * float(np.linalg.norm(cam_pos - prev_pos)) if prev_pos is not None else 0.0
                score = inliers * 30.0 - err_sum + smooth
                if score > best_score:
                    best_score = score
                    best_res = (R_cw, t_c, cam_pos, anchor_px)
    return best_res


def project_all_gates_6dof(gates: list[dict], R_cw: np.ndarray, t_c: np.ndarray) -> tuple[np.ndarray, int]:
    """Project all mapped 3D gates directly from full 6-DOF camera (R_cw, t_c) into Y (6, 4, 3)."""
    Y = np.zeros((6, 4, 3), dtype=np.float32)
    n_vis_gates = 0
    for gi, g in enumerate(gates[:6]):
        cc = _gate_corners_np(g["pos"], g["normal"], g["radius"], 0.0)
        pc = (R_cw @ cc.T).T + t_c
        n_ok = 0
        pts_px = []
        for k in range(4):
            if pc[k, 2] < 0.20:
                pts_px.append((0.0, 0.0, 0.0))
                continue
            px = 0.5 * W + FX_NOM * pc[k, 0] / pc[k, 2]
            py = 0.5 * H + FY_NOM * pc[k, 1] / pc[k, 2]
            vis = 1.0 if (4.0 <= px <= W - 4.0 and 4.0 <= py <= H - 4.0) else 0.0
            if vis > 0.5:
                n_ok += 1
            pts_px.append((px, py, vis))
        if n_ok >= 3:
            vis_xy = np.array([[p[0], p[1]] for p in pts_px if p[2] > 0.5])
            span = float(np.linalg.norm(vis_xy.max(axis=0) - vis_xy.min(axis=0)))
            if span >= 18.0:
                for k in range(4):
                    Y[gi, k] = pts_px[k]
                n_vis_gates += 1
    return Y, n_vis_gates


def auto_label_frames(frames_160: np.ndarray, rpys: np.ndarray, cfg: dict,
                      detector: GeoGateDetector | None = None,
                      use_led_bootstrap: bool = False,
                      max_reproj_px: float = 10.0,
                      review: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Solve full 6-DOF camera pose via PnP on each walk frame and auto-project all 3D gate labels!
    Works cleanly with arbitrary camera mount_rad and arbitrary wrist tilt even without CRSF!"""
    gates = cfg["gates"]
    X_out, Y_out = [], []
    prev_pos = None
    for i in range(len(frames_160)):
        im160 = frames_160[i]
        dets = []
        if detector is not None:
            raw = detector.detect(cv2.resize(im160, (W, H), interpolation=cv2.INTER_LINEAR), field="full")
            dets = [(_px_to_ekf_norm(px), val, -1, px) for _, val, _, px in raw]
        if not dets and use_led_bootstrap:
            dets = _bright_led_bootstrap_quads(im160)
        if not dets:
            continue

        R_cw, t_c, cam_pos, anchor_px = _solve_6dof_camera_pnp(dets, gates, prev_pos=prev_pos)
        if R_cw is None or anchor_px is None:
            continue
        Y, n_vis = project_all_gates_6dof(gates, R_cw, t_c)
        if n_vis == 0:
            continue

        # Verify reprojection consistency against the ACTUAL PnP anchor quad (not arbitrary dets[0]!)
        best_px_err = 1e9
        for gi in range(min(6, len(gates))):
            if Y[gi, :, 2].sum() < 3.5:
                continue
            p_proj = Y[gi, :, :2]
            for sh in range(4):
                err = float(np.mean(np.linalg.norm(anchor_px - np.roll(p_proj, -sh, axis=0), axis=1)))
                best_px_err = min(best_px_err, err)
                err_f = float(np.mean(np.linalg.norm(anchor_px - np.roll(p_proj[::-1], -sh, axis=0), axis=1)))
                best_px_err = min(best_px_err, err_f)
        if best_px_err > max_reproj_px:
            continue

        keep = True
        if review:
            vis = cv2.resize(im160, (W, H), interpolation=cv2.INTER_NEAREST)
            for gi in range(min(6, len(gates))):
                for k in range(4):
                    if Y[gi, k, 2] > 0.5:
                        cv2.circle(vis, (int(Y[gi, k, 0]), int(Y[gi, k, 1])), 6, (0, 255, 0), 2)
            cv2.putText(vis, f"frame {i}/{len(frames_160)} err={best_px_err:.1f}px | SPACE=keep X=skip Q=finish",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 160), 2)
            cv2.imshow("Auto-Label Review", vis)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("x"):
                keep = False
        if keep:
            prev_pos = cam_pos
            X_out.append(im160)
            Y_out.append(Y)

    if review:
        cv2.destroyAllWindows()
    if not X_out:
        return np.zeros((0, 120, 160, 3), dtype=np.uint8), np.zeros((0, 6, 4, 3), dtype=np.float32)
    return np.asarray(X_out, dtype=np.uint8), np.asarray(Y_out, dtype=np.float32)


def record_walk(cfg: dict, out_raw: str, device: int | str, link: CrsfLink | None,
                duration_s: float = 120.0, sample_hz: float = 10.0):
    cap = AnalogCaptureThread(device=device)
    cap.start()
    map1, map2 = _make_undistort_maps(cfg)
    disarmed_us = act_to_bf_aetr_us(np.array([-1.0, 0.0, 0.0, 0.0]), arm=False, angle_mode=True)
    frames, rpys = [], []
    seq = 0
    t0 = time.monotonic()
    last_save_t = 0.0
    next_tick = t0
    print(f"Recording props-off walk for up to {duration_s:.0f}s at {sample_hz:.0f} Hz (Q to stop early)...")
    try:
        while time.monotonic() - t0 < duration_s:
            now = time.monotonic()
            rpy = (0.0, 0.0, 0.0)
            if link is not None:
                link.send_us(disarmed_us)
                if link.telemetry.attitude is not None:
                    rpy = link.telemetry.attitude[:3]
            frm, _, seq2 = cap.latest(seq)
            if frm is not None:
                seq = seq2
                im160 = preprocess_frame(frm, map1, map2)
                if now - last_save_t >= 1.0 / max(sample_hz, 1.0):
                    frames.append(im160)
                    rpys.append(rpy)
                    last_save_t = now
                vis = cv2.resize(im160, (W, H), interpolation=cv2.INTER_NEAREST)
                cv2.putText(vis, f"REC WALK {now-t0:4.1f}s | saved={len(frames)} (Q to stop)",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 160), 2)
                cv2.imshow("Record Real Walk", vis)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break
            next_tick = max(next_tick + 0.01, now)
            rem = next_tick - time.monotonic()
            if rem > 0.0005:
                time.sleep(rem)
    finally:
        cap.stop()
        cv2.destroyAllWindows()
    np.savez_compressed(out_raw, frames=np.asarray(frames, dtype=np.uint8), rpy=np.asarray(rpys, dtype=np.float32))
    print(f"Saved {len(frames)} undistorted walk frames -> {out_raw}")


def main():
    ap = argparse.ArgumentParser(description="Zero-click real-video recorder & PnP auto-labeler for CornerNet-Geo")
    ap.add_argument("--track", required=True, help="Calibrated track JSON (with gates + camera K_in/fisheye_D)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--crsf-port", default="")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--record", default="", help="Record raw undistorted walk frames to .npz")
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--auto-label", default="", help="Input raw walk .npz to auto-label")
    ap.add_argument("--onnx", default=str(GROUND / "mujoco_sitl" / "corner_geo_ugly.onnx"))
    ap.add_argument("--thresh", type=float, default=0.22)
    ap.add_argument("--led-bootstrap", action="store_true", help="Fallback to bright-LED contour bootstrap when CNN misses")
    ap.add_argument("--review", action="store_true", help="Interactively review auto-labeled frames (SPACE=keep, X=skip)")
    ap.add_argument("--out", default="real_walk_labeled.npz")
    args = ap.parse_args()

    cfg = load_track_config(args.track)
    dev: int | str = int(args.device) if args.device.isdigit() else args.device

    if args.record:
        link = CrsfLink(args.crsf_port, baud=args.baud, address=CRSF_ADDR_TRANSMITTER) if args.crsf_port else None
        try:
            record_walk(cfg, args.record, dev, link, duration_s=args.duration)
        finally:
            if link is not None:
                link.close()
        return

    if args.auto_label:
        d = np.load(args.auto_label)
        # No fisheye_D passed here because walk_raw frames are ALREADY undistorted!
        det = GeoGateDetector(args.onnx, conf_thresh=args.thresh) if args.onnx else None
        X, Y = auto_label_frames(
            d["frames"], d["rpy"], cfg, detector=det,
            use_led_bootstrap=args.led_bootstrap, review=args.review,
        )
        np.savez_compressed(args.out, X=X, Y=Y)
        print(f"Auto-labeled {len(X)}/{len(d['frames'])} frames -> {args.out} "
              f"(ready for train_corner_geo.py --extra-data {args.out}!)")
        return

    raise SystemExit("Pass either --record <raw.npz> or --auto-label <raw.npz>")


if __name__ == "__main__":
    main()
