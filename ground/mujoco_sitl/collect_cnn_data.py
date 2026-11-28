"""Generate a diverse MuJoCo hard-daylight + blown-out-LED training dataset for CornerNet.

Rehearses Evening 2 on real hardware: captures 2,500 bob-deinterlaced 160x120 frames across
both bright sunlit rooms (blown-out white LED cores + colored posters/rugs/cushions) and
dim rooms, with exact (x_px, y_px, visible) corner targets for all 6 gates x 4 corners.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

GROUND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GROUND))

from fpv_sitl.analog_render import gate_corners  # noqa: E402
from fpv_sitl.run_sitl import _gen_track, _rpy_to_quat  # noqa: E402
from mujoco_sitl.world import FX_NOM, FY_NOM, H, W, MuJoCoWhoopWorld  # noqa: E402


def _project_mujoco_cam(pts_w, world):
    """Exact projection into MuJoCo's onboard 'fpv' camera (matches OpenGL pixel coords!)."""
    cam_id = world.model.camera("fpv").id
    cpos = world.data.cam_xpos[cam_id]
    # MuJoCo cam_xmat is 3x3 world<-cam where col0=right, col1=up, col2=-forward!
    R_wc = world.data.cam_xmat[cam_id].reshape(3, 3)
    pc = (pts_w - cpos[None, :]) @ R_wc  # world -> cam
    cz = -pc[:, 2]  # MuJoCo looks along -Z
    cx = pc[:, 0]
    cy = -pc[:, 1]  # image y increases DOWN
    safe_z = np.where(cz > 0.08, cz, 0.08)
    px = 0.5 * W + FX_NOM * (cx / safe_z)
    py = 0.5 * H + FY_NOM * (cy / safe_z)
    return np.column_stack([px, py]), cz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", type=int, default=16)
    ap.add_argument("--per-room", type=int, default=160)
    ap.add_argument("--out", default="/tmp/mujoco_cnn_data.npz")
    args = ap.parse_args()

    N = args.rooms * args.per_room
    X = np.empty((N, 120, 160, 3), dtype=np.uint8)
    # Per gate (6) x 4 corners (TL, TR, BR, BL): (px_640, py_480, valid_in_frame)
    Y = np.zeros((N, 6, 4, 3), dtype=np.float32)

    idx = 0
    for r_i in range(args.rooms):
        rng = np.random.default_rng(10000 + r_i)
        hard = (r_i % 4 != 0)  # 75% hard daylight + blown-out white LEDs, 25% dim room
        gates_true, _ = _gen_track(rng, map_pos_err=0.03, map_ang_err_deg=2.0, gate_roll_err_deg=1.5)
        world = MuJoCoWhoopWorld(gates_true, seed=20000 + r_i, analog_fx=True, hard_lighting=hard)

        for f_i in range(args.per_room):
            # Sample realistic flight poses around the track (approaching gates, banked turns!)
            g = int(rng.integers(0, 6))
            gt = gates_true[g]
            dist = float(rng.uniform(0.55, 4.2))
            lat = float(rng.uniform(-1.1, 1.1))
            vert = float(rng.uniform(-0.7, 0.7))
            # Position roughly along track with wide jitter
            p = gt["pos"] - gt["normal"] * dist + np.array([lat, float(rng.uniform(-1.1, 1.1)), vert])
            p[0] = np.clip(p[0], -3.2, 3.2)
            p[1] = np.clip(p[1], -2.7, 2.7)
            p[2] = np.clip(p[2], 0.15, 2.30)

            to_g = gt["pos"] - p
            yaw = float(np.arctan2(to_g[1], to_g[0]) + rng.uniform(-0.85, 0.85))
            roll = float(rng.uniform(-1.15, 1.15))   # up to +-66 deg aggressive bank!
            pitch = float(rng.uniform(-0.55, 0.75))  # nose down/up
            q = _rpy_to_quat(roll, pitch, yaw)
            omega = rng.normal(0.0, 2.5, 3)
            world.set_state(p, np.zeros(3), q, omega)

            # Render raw analog frame (step _prev_field slightly for realistic 480i comb)
            frame = world.render_fpv(omega)
            # Bob-deinterlace even field -> 160x120 (exact input to CornerNet!)
            even = frame[0::2, ::2]  # 320x240
            small = cv2.resize(even, (160, 120), interpolation=cv2.INTER_AREA)
            X[idx] = small

            # Skip targets on full-frame RF snow glitches (let network output zeros!)
            hsv_s = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
            if float((hsv_s > 90).mean()) > 0.45 and float(small.std()) > 60:
                idx += 1
                continue

            for gid, gate in enumerate(gates_true):
                cc = gate_corners(gate["pos"], gate["normal"], gate["radius"], gate["roll"])
                px, cz = _project_mujoco_cam(cc, world)
                if np.any(cz < 0.18):
                    continue
                # Check apparent gate width (skip tiny distant gates < 22 px wide)
                w_px = float(px[:, 0].max() - px[:, 0].min())
                h_px = float(px[:, 1].max() - px[:, 1].min())
                if max(w_px, h_px) < 22.0:
                    continue
                valid = (px[:, 0] >= 6.0) & (px[:, 0] <= W - 6.0) & (px[:, 1] >= 6.0) & (px[:, 1] <= H - 6.0)
                if int(valid.sum()) < 2:
                    continue
                for k in range(4):
                    if valid[k]:
                        Y[idx, gid, k, 0] = px[k, 0]
                        Y[idx, gid, k, 1] = px[k, 1]
                        Y[idx, gid, k, 2] = 1.0
            idx += 1
        world.close()
        print(f"room {r_i + 1:2d}/{args.rooms} (hard={int(hard)}): collected {idx}/{N}", flush=True)

    np.savez_compressed(args.out, X=X, Y=Y)
    print(f"Saved {args.out}: X={X.shape} Y={Y.shape} ({Path(args.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
