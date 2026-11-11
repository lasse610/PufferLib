"""Camera calibration CLI. See README.md "Calibration" for the procedure.

    # 1. intrinsics, one camera at a time (SPACE grabs a view, c computes, q quits)
    uv run python tools/calibrate.py intrinsics 0 --device /dev/video0
    # 2. recordings from all cameras (blob detections + timestamps only)
    uv run python tools/calibrate.py record wand --seconds 60     # one LED, wave slowly
    uv run python tools/calibrate.py record stick --seconds 30    # two LEDs on a stick
    uv run python tools/calibrate.py record origin --seconds 2    # LED on the floor at origin
    uv run python tools/calibrate.py record xaxis --seconds 2     # LED on the floor along +x
    uv run python tools/calibrate.py record yside --seconds 2     # LED on the floor at +y side
    # 3. solve -> calib/cameras.json
    uv run python tools/calibrate.py solve --stick-length 0.300 --origin 0.5 0.5 0.01
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run import load_config  # noqa: E402
from tracking import calib  # noqa: E402
from tracking.camera import Camera, save_cameras  # noqa: E402
from tracking.capture import CameraStream, open_camera  # noqa: E402
from tracking.detect import DetectConfig  # noqa: E402
from tracking.triangulate import match_and_triangulate  # noqa: E402

CALIB = ROOT / "calib"


def cmd_intrinsics(args, cfg):
    c = cfg["cameras"]
    device = args.device or c["devices"][args.camera]
    device = int(device) if str(device).isdigit() else device
    cap = open_camera(device, c["width"], c["height"], c["fps"])  # auto exposure for the board
    pattern = (args.cols, args.rows)
    corners, size = [], None
    print("Show the checkerboard (needs IR light with the visible-cut filter). "
          "SPACE grab, c compute, q quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        size = gray.shape[::-1]
        found = calib.find_checkerboard(gray, pattern)
        view = frame.copy()
        if found is not None:
            cv2.drawChessboardCorners(view, pattern, found, True)
        cv2.putText(view, f"{len(corners)} views", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow("intrinsics", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and found is not None:
            corners.append(found)
        elif key == ord("c") and len(corners) >= 10:
            K, dist, rms = calib.calibrate_intrinsics(corners, size, pattern, args.square)
            print(f"RMS {rms:.3f} px\nK =\n{K}\ndist = {dist}")
            CALIB.mkdir(exist_ok=True)
            out = CALIB / f"intrinsics_cam{args.camera}.json"
            cam = Camera(f"cam{args.camera}", K, dist, size)
            out.write_text(json.dumps({**cam.to_dict(), "rms_px": rms, "device": str(device)}, indent=2))
            print("saved", out)
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def cmd_record(args, cfg):
    c = cfg["cameras"]
    det = DetectConfig(**cfg.get("detect", {}))
    streams = [CameraStream(d, det, width=c["width"], height=c["height"], fps=c["fps"],
                            exposure=c.get("exposure"), gain=c.get("gain")) for d in c["devices"]]
    for s in streams:
        s.start()
    rec = [[] for _ in streams]
    last = [0] * len(streams)
    end = time.monotonic() + args.seconds
    print(f"recording '{args.name}' for {args.seconds} s")
    while time.monotonic() < end:
        for i, s in enumerate(streams):
            latest = s.get()
            if latest is not None and latest[0] != last[i]:
                last[i] = latest[0]
                rec[i].append([latest[1], latest[2].tolist()])
        time.sleep(0.0005)
    for s in streams:
        s.stop()
    CALIB.mkdir(exist_ok=True)
    out = CALIB / f"rec_{args.name}.json"
    out.write_text(json.dumps({"streams": rec}))
    counts = [sum(1 for f in r if len(f[1]) > 0) for r in rec]
    print(f"saved {out}: frames with blobs per camera {counts}")


def load_recording(name, cams, tol):
    d = json.loads((CALIB / f"rec_{name}.json").read_text())
    streams = [[(t, np.array(p).reshape(-1, 2)) for t, p in s] for s in d["streams"]]
    groups = calib.group_by_time(streams, tol)
    return [[cams[c].undistort(p) for c, p in enumerate(g)] for g in groups]


def triangulate_mean(cams, samples):
    Xs = [found[0][0] for g in samples
          if len(found := match_and_triangulate(cams, g)) == 1]
    if len(Xs) < 5:
        raise RuntimeError("too few frames with a single LED")
    return np.median(Xs, axis=0)


def cmd_solve(args, cfg):
    n = len(cfg["cameras"]["devices"])
    cams = []
    for i in range(n):
        d = json.loads((CALIB / f"intrinsics_cam{i}.json").read_text())
        cams.append(Camera.from_dict(d))
    tol = 0.5 / cfg["cameras"]["fps"]
    stats = calib.calibrate_extrinsics(cams, load_recording("wand", cams, tol))
    print(f"bundle adjustment: {stats}")
    sc = calib.set_scale(cams, load_recording("stick", cams, tol), args.stick_length)
    print(f"scale: {sc}")
    pts = [triangulate_mean(cams, load_recording(k, cams, tol)) for k in ("origin", "xaxis", "yside")]
    calib.align_world(cams, *pts, origin_world=args.origin)
    for c in cams:
        print(f"{c.name}: position {np.round(c.center, 3).tolist()} m")
    out = CALIB / "cameras.json"
    save_cameras(out, cams, {"ba": stats, "scale": sc, "date": time.strftime("%Y-%m-%d %H:%M")})
    print("saved", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "ground.toml"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("intrinsics")
    p.add_argument("camera", type=int, help="index into [cameras] devices")
    p.add_argument("--device", default=None, help="override the device path/index")
    p.add_argument("--cols", type=int, default=9, help="inner corners per row")
    p.add_argument("--rows", type=int, default=6, help="inner corners per column")
    p.add_argument("--square", type=float, default=0.025, help="square size, m")
    p = sub.add_parser("record")
    p.add_argument("name")
    p.add_argument("--seconds", type=float, default=30)
    p = sub.add_parser("solve")
    p.add_argument("--stick-length", type=float, required=True, help="LED-to-LED distance, m")
    p.add_argument("--origin", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                   help="world coordinates of the origin LED (x y z), m")
    args = ap.parse_args()
    cfg = load_config(args.config)
    {"intrinsics": cmd_intrinsics, "record": cmd_record, "solve": cmd_solve}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
