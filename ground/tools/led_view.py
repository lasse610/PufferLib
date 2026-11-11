"""Live blob detection view for one camera.

    uv run python tools/led_view.py 0                 # laptop webcam (index 0)
    uv run python tools/led_view.py /dev/video2 --width 320 --height 240 --fps 187 --exposure 20

Trackbar sets the threshold. Detected blobs are circled with their area; the title shows
the measured frame rate and blob count. Keys: q quits, s saves a snapshot PNG.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking.capture import open_camera  # noqa: E402
from tracking.detect import DetectConfig, detect_blobs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("device", help="camera index (0) or device path (/dev/video0)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--gain", type=float, default=None)
    ap.add_argument("--threshold", type=int, default=200)
    ap.add_argument("--max-area", type=int, default=400)
    args = ap.parse_args()

    device = int(args.device) if args.device.isdigit() else args.device
    cap = open_camera(device, args.width, args.height, args.fps, args.exposure, args.gain)
    win = "led_view"
    cv2.namedWindow(win)
    cv2.createTrackbar("threshold", win, args.threshold, 255, lambda v: None)
    t_prev, fps = time.monotonic(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("no frame")
            break
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        cfg = DetectConfig(threshold=max(1, cv2.getTrackbarPos("threshold", win)),
                           max_area=args.max_area, max_blobs=64)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        blobs, areas = detect_blobs(gray, cfg)
        view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for (x, y), a in zip(blobs, areas):
            cv2.circle(view, (int(round(x)), int(round(y))), 8, (0, 0, 255), 1)
            cv2.putText(view, f"{x:.1f},{y:.1f} a{a}", (int(x) + 10, int(y)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        cv2.putText(view, f"{fps:5.1f} fps  {len(blobs)} blobs  thr {cfg.threshold}", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            name = time.strftime("led_view-%H%M%S.png")
            cv2.imwrite(name, frame)
            print("saved", name)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
