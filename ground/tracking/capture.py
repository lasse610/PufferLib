"""Threaded camera capture with per-frame timestamps and on-thread blob detection.

One thread per camera grabs frames as fast as the camera delivers them, detects blobs and
keeps only the newest result, so the control loop never waits on a camera.

Timestamps: with the V4L2 backend, CAP_PROP_POS_MSEC is the kernel buffer timestamp
(CLOCK_MONOTONIC on Linux, the same clock as time.monotonic()), taken when the frame
finished arriving. If it is missing or not on that clock, the grab time is used instead.
Either way the stamp is later than the exposure by about one frame period (readout and
transfer) plus driver time; `stamp_offset_s` is subtracted so the tracker's timestamps
estimate the exposure time and its extrapolation covers the real camera latency. Default:
one frame period + 2 ms. Measure it with an LED blink test (README) and set it in the config.
"""

import sys
import threading
import time

import cv2

from tracking.detect import DetectConfig, detect_blobs


def open_camera(device, width=320, height=240, fps=187, exposure=None, gain=None):
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    cap = cv2.VideoCapture(device, backend)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera {device}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if exposure is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # V4L2: 1 = manual
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    if gain is not None:
        cap.set(cv2.CAP_PROP_GAIN, gain)
    return cap


class CameraStream(threading.Thread):
    def __init__(self, device, detect_cfg=DetectConfig(), keep_image=False, stamp_offset_s=None,
                 **open_kwargs):
        super().__init__(daemon=True)
        fps = open_kwargs.get("fps", 187)
        self.stamp_offset_s = 1.0 / fps + 0.002 if stamp_offset_s is None else stamp_offset_s
        self.device, self.detect_cfg, self.keep_image = device, detect_cfg, keep_image
        self.cap = open_camera(device, **open_kwargs)
        self.lock = threading.Lock()
        self.latest = None   # (seq, timestamp, blobs (N,2), image or None)
        self.seq = 0
        self.running = True
        self.clock_ok = None  # whether driver timestamps are on time.monotonic()
        self.fps_measured = 0.0

    def _timestamp(self, t_grab):
        ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        if self.clock_ok is None and ms > 0:
            self.clock_ok = abs(ms / 1000.0 - t_grab) < 0.5
            if not self.clock_ok:
                print(f"camera {self.device}: driver timestamps not monotonic-clock, using grab time")
        return ms / 1000.0 if self.clock_ok and ms > 0 else t_grab

    def run(self):
        t_prev = None
        while self.running:
            if not self.cap.grab():
                time.sleep(0.001)
                continue
            t = self._timestamp(time.monotonic()) - self.stamp_offset_s
            ok, frame = self.cap.retrieve()
            if not ok:
                continue
            gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blobs, _ = detect_blobs(gray, self.detect_cfg)
            if t_prev is not None and t > t_prev:
                self.fps_measured = 0.95 * self.fps_measured + 0.05 / (t - t_prev)
            t_prev = t
            with self.lock:
                self.seq += 1
                self.latest = (self.seq, t, blobs, gray if self.keep_image else None)

    def get(self):
        with self.lock:
            return self.latest

    def stop(self):
        self.running = False
        self.join(timeout=1.0)
        self.cap.release()
