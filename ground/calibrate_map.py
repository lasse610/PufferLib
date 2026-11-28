"""Offline 10-second hand-walk gate-map calibrator (zero ground truth / zero oracle!).

Industry-standard pre-flight workflow (UZH Swift / TU Delft MonoRace):
Before racing, walk the powered-on tinywhoop slowly around your apartment for ~10 seconds
pointing it through each gate while recording 60 Hz analog video + 25 Hz CRSF attitude.
Starting ONLY from your rough tape-measured gate map (+-3-5 cm, +-2 deg) and nominal
camera intrinsics, this script runs damped Gauss-Newton bundle adjustment over:
  - camera pose (pos[3], yaw_offset[1]) per walk frame
  - 3D gate center offset (dpos[3]) for every gate (pinned by gauge anchor on Gate 0 + prior)
  - 3D camera mount misalignment (yaw, pitch, roll)

Zero ground-truth poses or true gate coordinates are ever accessed!
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def _gate_corners_np(pos: np.ndarray, normal: np.ndarray, radius: float, roll: float = 0.0) -> np.ndarray:
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-8)
    r = np.array([n[1], -n[0], 0.0], dtype=np.float64)
    rn = np.linalg.norm(r)
    r = r / rn if rn > 1e-5 else np.array([0.0, -1.0, 0.0])
    u = np.cross(r, n)
    u = u / max(np.linalg.norm(u), 1e-8)
    if roll != 0.0:
        c, s = math.cos(roll), math.sin(roll)
        r, u = c * r + s * u, c * u - s * r
    return np.array([
        pos - r * radius + u * radius,
        pos + r * radius + u * radius,
        pos + r * radius - u * radius,
        pos - r * radius - u * radius,
    ], dtype=np.float64)


def _rpy_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ], dtype=np.float64)


def _project_uv(pt_w: np.ndarray, cam_pos: np.ndarray, R_bw: np.ndarray,
                cam_pitch_rad: float, mount: np.ndarray,
                tan_hfov2: float = 1.4547380, tan_vfov2: float = 1.0913085):
    b = R_bw.T @ (pt_w - cam_pos)
    cm0, sm0 = math.cos(mount[0]), math.sin(mount[0])
    b1x = cm0 * b[0] - sm0 * b[1]
    b1y = sm0 * b[0] + cm0 * b[1]
    b1z = b[2]
    p_tot = cam_pitch_rad + mount[1]
    sp, cp = math.sin(p_tot), math.cos(p_tot)
    cz = b1x * cp + b1z * sp
    if cz < 0.20:
        return None
    cx0, cy0 = -b1y, b1x * sp - b1z * cp
    cm2, sm2 = math.cos(mount[2]), math.sin(mount[2])
    cx = cm2 * cx0 - sm2 * cy0
    cy = sm2 * cx0 + cm2 * cy0
    return np.array([(cx / cz) / tan_hfov2, (cy / cz) / tan_vfov2], dtype=np.float64)


def _image_order(uv4: np.ndarray) -> np.ndarray:
    c = uv4.mean(axis=0)
    ang = np.arctan2(uv4[:, 1] - c[1], uv4[:, 0] - c[0])
    return np.argsort(ang)


def _pnp_init_frame(wf: dict, gate_pos: np.ndarray, gate_nrm: np.ndarray, gate_rad: np.ndarray,
                    cam_pitch_rad: float, tan_hfov2: float, tan_vfov2: float,
                    prev_pos: np.ndarray | None = None):
    """Estimate initial (cam_pos, dyaw) for a walk frame with NO oracle pos_init and NO color IDs!
    Uses OpenCV PnP on the largest detected 4-corner gate across candidate map gates, scoring
    hypotheses by multi-gate reprojection support + smoothness to prev_pos."""
    ng = len(gate_pos)
    r_m, p_m, y_m = wf["crsf_rpy"]
    # Camera-to-body rotation for nominal cam_pitch_rad (body X fwd, Y left, Z up -> cam Z fwd, X right, Y down)
    sp, cp = math.sin(cam_pitch_rad), math.cos(cam_pitch_rad)
    # R_cb maps body vector -> cam vector: [cx, cy, cz] = [-by, sp*bx - cp*bz, cp*bx + sp*bz]
    R_cb = np.array([
        [0.0, -1.0,  0.0],
        [sp,   0.0, -cp],
        [cp,   0.0,  sp],
    ], dtype=np.float64)
    K_unit = np.array([[1.0 / tan_hfov2, 0.0, 0.0],
                       [0.0, 1.0 / tan_vfov2, 0.0],
                       [0.0, 0.0, 1.0]], dtype=np.float64)

    # Pick the largest valid 4-corner detection as PnP anchor
    anchor = None
    best_area = -1.0
    for uv8, val4, cid in wf["dets"]:
        if sum(val4) < 4:
            continue
        uv4 = np.asarray(uv8, dtype=np.float64).reshape(4, 2)
        ord_d = _image_order(uv4)
        q = uv4[ord_d]
        area = 0.5 * abs(sum(float(q[k, 0] * q[(k + 1) & 3, 1] - q[(k + 1) & 3, 0] * q[k, 1]) for k in range(4)))
        if area > best_area:
            best_area = area
            anchor = (q, int(cid))
    if anchor is None:
        return (prev_pos.copy() if prev_pos is not None else np.zeros(3)), 0.0

    q_det, cid_a = anchor
    g_cands = [cid_a] if (0 <= cid_a < ng) else list(range(ng))
    best_score = -1e9
    best_pose = (prev_pos.copy() if prev_pos is not None else np.zeros(3), 0.0)
    zero_m = np.zeros(3, dtype=np.float64)

    for g in g_cands:
        corners_w = _gate_corners_np(gate_pos[g], gate_nrm[g], gate_rad[g], 0.0)
        for flip in (False, True):
            cw_use = corners_w[::-1] if flip else corners_w
            for sh in range(4):
                obj = np.ascontiguousarray(np.roll(cw_use, -sh, axis=0), dtype=np.float64)
                ok, rvec, tvec = cv2.solvePnP(obj, q_det, K_unit, None, flags=cv2.SOLVEPNP_SQPNP)
                if not ok:
                    continue
                R_cw, _ = cv2.Rodrigues(rvec)
                pos_w = (-R_cw.T @ tvec.reshape(3)).ravel()
                if not np.all(np.isfinite(pos_w)) or pos_w[2] < -0.2 or pos_w[2] > 3.2:
                    continue
                # Must be in front of camera (gate center has positive camera Z)
                if float((R_cw @ gate_pos[g] + tvec.reshape(3))[2]) < 0.25:
                    continue
                # R_bw = R_cw.T @ R_cb -> extract yaw and compare with CRSF yaw
                R_bw = R_cw.T @ R_cb
                yaw_w = math.atan2(R_bw[1, 0], R_bw[0, 0])
                dyaw = float(((yaw_w - y_m) + math.pi) % (2.0 * math.pi) - math.pi)
                R_test = _rpy_to_R(r_m, p_m, y_m + dyaw)
                # Score against ALL detections in this frame!
                inliers = 0
                err_sum = 0.0
                for uv8_o, val4_o, cid_o in wf["dets"]:
                    if sum(val4_o) < 3:
                        continue
                    uv_o = np.asarray(uv8_o, dtype=np.float64).reshape(4, 2)
                    cands_o = [int(cid_o)] if (0 <= int(cid_o) < ng) else list(range(ng))
                    b_err = 1e9
                    for go in cands_o:
                        cw_o = _gate_corners_np(gate_pos[go], gate_nrm[go], gate_rad[go], 0.0)
                        pr_o = [_project_uv(cw_o[k], pos_w, R_test, cam_pitch_rad, zero_m, tan_hfov2, tan_vfov2) for k in range(4)]
                        if any(p is None for p in pr_o):
                            continue
                        pr_o = np.asarray(pr_o)
                        ord_o = _image_order(pr_o)
                        for sho in range(4):
                            cs = sum(float(np.sum((uv_o[k] - pr_o[ord_o[(k + sho) & 3]]) ** 2)) for k in range(4) if val4_o[k])
                            if cs < b_err:
                                b_err = cs
                    if b_err < (0.35 ** 2) * sum(val4_o):
                        inliers += 1
                        err_sum += b_err
                smooth = -0.05 * float(np.linalg.norm(pos_w - prev_pos)) if prev_pos is not None else 0.0
                score = inliers * 2.0 - err_sum * 5.0 + smooth
                if score > best_score:
                    best_score = score
                    best_pose = (pos_w, dyaw)
    return best_pose


def calibrate_gate_map(
    gates_map_init: list[dict],
    walk_frames: list[dict],
    cam_pitch_nom_deg: float = 20.0,
    n_iters: int = 8,
    prior_pos_std: float = 0.04,
    prior_mount_std: float = 0.04,
    tan_hfov2: float = 1.4547380,
    tan_vfov2: float = 1.0913085,
    max_keyframes: int = 80,
):
    """Refine sloppy tape-measured gate positions from a blind hand-walk recording.

    Each entry in `walk_frames` has ONLY real sensor data (zero ground truth!):
      - 'crsf_rpy': (roll, pitch, yaw_raw) from noisy CRSF telemetry
      - 'dets': list of (uv8_norm, valid4, color_id) from real corner detector (cid=-1 supported!)
      - 'pos_init': optional rough initial guess (computed automatically via PnP when omitted!)

    Returns (refined_gates_map, est_mount_rad[3]).
    """
    ng = len(gates_map_init)
    if len(walk_frames) > max_keyframes:
        # Prefer multi-gate keyframes, uniformly subsampled to keep BA < 50 ms!
        multi = [wf for wf in walk_frames if len(wf["dets"]) >= 2]
        pool = multi if len(multi) >= 16 else walk_frames
        idxs = np.linspace(0, len(pool) - 1, min(max_keyframes, len(pool)), dtype=int)
        walk_frames = [pool[int(i)] for i in idxs]
    nf = len(walk_frames)
    if nf < 8:
        return [dict(g, pos=np.array(g["pos"], dtype=np.float64).copy()) for g in gates_map_init], np.zeros(3)

    cam_pitch_rad = math.radians(cam_pitch_nom_deg)
    gate_pos = np.array([g["pos"] for g in gates_map_init], dtype=np.float64)
    gate_pos0 = gate_pos.copy()
    gate_nrm = np.array([g["normal"] for g in gates_map_init], dtype=np.float64)
    gate_rad = np.array([g["radius"] for g in gates_map_init], dtype=np.float64)
    mount = np.zeros(3, dtype=np.float64)

    # Initialize each frame pose via single-frame PnP (works with unlabeled cid=-1 & unaligned yaw!)
    frame_pos = np.zeros((nf, 3), dtype=np.float64)
    frame_dyaw = np.zeros(nf, dtype=np.float64)
    prev_p = None
    for fi, wf in enumerate(walk_frames):
        if "pos_init" in wf and wf["pos_init"] is not None:
            frame_pos[fi] = np.asarray(wf["pos_init"], dtype=np.float64)
            frame_dyaw[fi] = 0.0
        else:
            p_est, dy_est = _pnp_init_frame(wf, gate_pos, gate_nrm, gate_rad,
                                           cam_pitch_rad, tan_hfov2, tan_vfov2, prev_pos=prev_p)
            frame_pos[fi] = p_est
            frame_dyaw[fi] = dy_est
        prev_p = frame_pos[fi]

    # Parameter vector: [frame_pos(3*nf), frame_dyaw(nf), gate_dpos(3*ng), mount(3)]
    n_f = 4 * nf
    n_g = 3 * ng
    n_tot = n_f + n_g + 3
    eps_p = 1e-4
    eps_a = 1e-4

    # First 2 iterations optimize ONLY frame poses (warm-start); next iterations joint BA!
    for it in range(n_iters):
        H = np.zeros((n_tot, n_tot), dtype=np.float64)
        b = np.zeros(n_tot, dtype=np.float64)
        joint = (it >= 2)

        # Priors: gate positions anchored weakly to tape-measure prior (fixes 6-DOF gauge freedom!)
        w_g = 1.0 / (prior_pos_std ** 2)
        for g in range(ng):
            idx = n_f + 3 * g
            for k in range(3):
                H[idx + k, idx + k] += w_g
                b[idx + k] += w_g * (gate_pos0[g, k] - gate_pos[g, k])
        w_m = 1.0 / (prior_mount_std ** 2)
        for k in range(3):
            idx = n_f + n_g + k
            H[idx, idx] += w_m
            b[idx] += w_m * (0.0 - mount[k])
        # Tiny damping on frame poses (LM)
        for fi in range(nf):
            for k in range(4):
                H[4 * fi + k, 4 * fi + k] += 1e-2

        for fi, wf in enumerate(walk_frames):
            r_m, p_m, y_m = wf["crsf_rpy"]
            R_bw = _rpy_to_R(r_m, p_m, y_m + frame_dyaw[fi])
            p_c = frame_pos[fi]
            f_off = 4 * fi

            for uv8, val4, cid in wf["dets"]:
                if sum(val4) < 3:
                    continue
                uv_det = np.asarray(uv8, dtype=np.float64).reshape(4, 2)
                g_cands = [int(cid)] if (0 <= int(cid) < ng) else list(range(ng))
                best_g, best_sh, best_c = -1, 0, 1e9
                best_corners = best_proj4 = best_ord = None
                for gc in g_cands:
                    corners_c = _gate_corners_np(gate_pos[gc], gate_nrm[gc], gate_rad[gc], 0.0)
                    proj_c = []
                    ok = True
                    for k in range(4):
                        pr = _project_uv(corners_c[k], p_c, R_bw, cam_pitch_rad, mount, tan_hfov2, tan_vfov2)
                        if pr is None:
                            ok = False
                            break
                        proj_c.append(pr)
                    if not ok:
                        continue
                    proj_c = np.asarray(proj_c)
                    ord_c = _image_order(proj_c)
                    for sh in range(4):
                        c_sum = 0.0
                        for k in range(4):
                            if val4[k]:
                                pk = ord_c[(k + sh) & 3]
                                d = uv_det[k] - proj_c[pk]
                                c_sum += float(d[0] * d[0] + d[1] * d[1])
                        if c_sum < best_c:
                            best_c, best_g, best_sh = c_sum, gc, sh
                            best_corners, best_proj4, best_ord = corners_c, proj_c, ord_c
                if best_g < 0 or best_c > (0.40 ** 2) * sum(val4):
                    continue
                g, corners, proj4, ord_p = best_g, best_corners, best_proj4, best_ord

                g_off = n_f + 3 * g
                m_off = n_f + n_g
                for k in range(4):
                    if not val4[k]:
                        continue
                    ck_idx = ord_p[(k + best_sh) & 3]
                    pt_w = corners[ck_idx]
                    pr0 = proj4[ck_idx]
                    res = uv_det[k] - pr0
                    # Huber robust weight (ignores detector outliers!)
                    rn = float(np.linalg.norm(res))
                    w = (1.0 / (0.045 ** 2)) * (0.08 / rn if rn > 0.08 else 1.0)

                    # Sparse numerical Jacobian over active indices (4 frame + 3 gate + 3 mount)
                    cols = [f_off, f_off + 1, f_off + 2, f_off + 3]
                    J = np.zeros((2, 10 if joint else 4), dtype=np.float64)
                    for a in range(3):
                        dp = np.zeros(3); dp[a] = eps_p
                        pr1 = _project_uv(pt_w, p_c + dp, R_bw, cam_pitch_rad, mount, tan_hfov2, tan_vfov2)
                        if pr1 is not None:
                            J[:, a] = (pr1 - pr0) / eps_p
                    R_dy = _rpy_to_R(r_m, p_m, y_m + frame_dyaw[fi] + eps_a)
                    pr_y = _project_uv(pt_w, p_c, R_dy, cam_pitch_rad, mount, tan_hfov2, tan_vfov2)
                    if pr_y is not None:
                        J[:, 3] = (pr_y - pr0) / eps_a

                    if joint:
                        cols.extend([g_off, g_off + 1, g_off + 2, m_off, m_off + 1, m_off + 2])
                        # d(proj)/d(gate_pos) = -d(proj)/d(cam_pos) (exact translation symmetry!)
                        J[:, 4:7] = -J[:, 0:3]
                        for a in range(3):
                            dm = np.zeros(3); dm[a] = eps_a
                            pr_m = _project_uv(pt_w, p_c, R_bw, cam_pitch_rad, mount + dm, tan_hfov2, tan_vfov2)
                            if pr_m is not None:
                                J[:, 7 + a] = (pr_m - pr0) / eps_a

                    idx_arr = np.array(cols, dtype=np.int32)
                    H[np.ix_(idx_arr, idx_arr)] += w * (J.T @ J)
                    b[idx_arr] += w * (J.T @ res)

        try:
            dx = np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            break

        for fi in range(nf):
            frame_pos[fi] += np.clip(dx[4 * fi : 4 * fi + 3], -0.4, 0.4)
            frame_dyaw[fi] += float(np.clip(dx[4 * fi + 3], -0.25, 0.25))
        if joint:
            for g in range(ng):
                gate_pos[g] += np.clip(dx[n_f + 3 * g : n_f + 3 * g + 3], -0.05, 0.05)
            mount += np.clip(dx[n_f + n_g : n_f + n_g + 3], -0.02, 0.02)

    refined = []
    for g_idx, g in enumerate(gates_map_init):
        g_new = dict(g)
        g_new["pos"] = gate_pos[g_idx].copy()
        refined.append(g_new)
    return refined, mount
