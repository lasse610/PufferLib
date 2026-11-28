"""Collect 1,600 realistic ugly DIY PVC + dotted-LED fisheye frames (simulating an Evening 1
hand-walk around real DIY gates) and merge with clean MuJoCo data for universal CornerNet-Geo v3!"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

GROUND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GROUND))

from fpv_sitl.analog_render import gate_corners  # noqa: E402
from fpv_sitl.run_sitl import _rpy_to_quat  # noqa: E402
from mujoco_sitl.collect_cnn_data import _project_mujoco_cam  # noqa: E402
from mujoco_sitl.world import FX_NOM, FY_NOM, H, W  # noqa: E402
from replica_sitl.run_replica import (  # noqa: E402
    REPLICA_DIR,
    ReplicaApartmentWorld,
    build_replica_living_room_track,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", type=int, default=10)
    ap.add_argument("--per-room", type=int, default=160)
    ap.add_argument("--out", default="/private/var/folders/c5/53f9jh794xb4gmr2mb02brsc0000gn/T/opencode/ugly_geo_data.npz")
    args = ap.parse_args()

    N = args.rooms * args.per_room
    X = np.empty((N, 120, 160, 3), dtype=np.uint8)
    Y = np.zeros((N, 6, 4, 3), dtype=np.float32)

    # Precompute 160x120 fisheye undistort LUT matching GeoGateDetector!
    K_in = np.array([[FX_NOM * 1.45 * 0.25, 0.0, 80.0], [0.0, FY_NOM * 1.45 * 0.25, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_out = np.array([[FX_NOM * 0.25, 0.0, 80.0], [0.0, FY_NOM * 0.25, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D_nom = np.array([-0.04, 0.005, 0.0, 0.0], dtype=np.float64).reshape(4, 1)
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K_in, D_nom, np.eye(3), K_out, (160, 120), cv2.CV_16SC2)

    idx = 0
    for r_i in range(args.rooms):
        rng = np.random.default_rng(50000 + r_i)
        all_white = (r_i % 2 == 0)
        mono = (r_i % 5 == 0)
        gates_true, _ = build_replica_living_room_track(rng)
        world = ReplicaApartmentWorld(
            gates_true, REPLICA_DIR / "apartment_1.obj", REPLICA_DIR / "apartment_1.png",
            seed=60000 + r_i, analog_fx=True, all_white_gates=all_white,
            ugly_gates=True, monochrome=mono, brutal_analog=True,
        )
        for _ in range(args.per_room):
            g = int(rng.integers(0, 6))
            gt = gates_true[g]
            dist = float(rng.uniform(0.65, 3.6))
            p = gt["pos"] - gt["normal"] * dist + rng.uniform([-0.8, -0.7, -0.55], [0.8, 0.7, 0.55])
            p[0] = np.clip(p[0], -3.2, 3.0)
            p[1] = np.clip(p[1], 1.2, 4.4)
            p[2] = np.clip(p[2], 0.30, 2.50)
            to_g = gt["pos"] - p
            yaw = float(np.arctan2(to_g[1], to_g[0]) + rng.uniform(-0.8, 0.8))
            roll = float(rng.uniform(-0.95, 0.95))
            pitch = float(rng.uniform(-0.45, 0.65))
            omega = rng.normal(0.0, 2.2, 3)
            world.set_state(p, np.zeros(3), _rpy_to_quat(roll, pitch, yaw), omega)
            world._prev_field = None  # no ghosting from unrelated random teleport pose!

            frame = world.render_fpv(omega)
            small = cv2.resize(frame[0::2, ::2], (160, 120), interpolation=cv2.INTER_AREA)
            # Undistort fisheye -> pinhole 160x120 (exact input seen by GeoGateDetector at runtime!)
            und = cv2.remap(small, m1, m2, cv2.INTER_LINEAR)
            X[idx] = und

            # Skip pure RF snow frames (supervise as empty background!)
            if float(und.std()) > 68.0 and float(cv2.Laplacian(cv2.cvtColor(und, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) > 3500:
                idx += 1
                continue

            for gid, gate in enumerate(gates_true):
                cc = gate_corners(gate["pos"], gate["normal"], gate["radius"], gate["roll"])
                px, cz = _project_mujoco_cam(cc, world)
                if np.any(cz < 0.20):
                    continue
                w_px = float(px[:, 0].max() - px[:, 0].min())
                h_px = float(px[:, 1].max() - px[:, 1].min())
                if max(w_px, h_px) < 26.0:
                    continue
                valid = (px[:, 0] >= 8.0) & (px[:, 0] <= W - 8.0) & (px[:, 1] >= 8.0) & (px[:, 1] <= H - 8.0)
                if int(valid.sum()) < 2:
                    continue
                for k in range(4):
                    if valid[k]:
                        Y[idx, gid, k, 0] = px[k, 0]
                        Y[idx, gid, k, 1] = px[k, 1]
                        Y[idx, gid, k, 2] = 1.0
            idx += 1
        world.close()
        print(f"replica ugly walk {r_i + 1:2d}/{args.rooms}: {idx}/{N}", flush=True)

    np.savez_compressed(args.out, X=X, Y=Y)
    print(f"Saved {args.out}: X={X.shape} Y={Y.shape} ({Path(args.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
