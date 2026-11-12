"""Measure each camera's timestamp offset (`[cameras] stamp_offset_s`) with an LED that the
laptop switches at known times.

Wiring: a USB-UART adapter (ideally a spare one; if you use the TX module's adapter,
disconnect the LED before flying). IR LED anode to the adapter's **3.3 V** pin through
330 Ohm, cathode to its RTS pin. RTS is active low: asserting it pulls the pin low and lights
the LED. Use the 3.3 V pin even on a 5 V-capable adapter: from a 5 V pin the LED glows while
"off" (RTS high is only 3.3 V) and the tool reports it never switched. Hold the LED near the
middle of every camera's image (rolling shutter: the offset is defined for the image
centre), room dark or exposure low, as in flight.

    uv run python tools/stamp_offset.py --port /dev/ttyUSB0 --events 60 --exposure-ms 0.5

For each switch-on the first frame that shows the LED was exposed at a uniformly random
time in the frame period after the switch, so its raw stamp minus the switch time is
D + U(0, period), where D is the stamp's delay after the exposure. Estimate: median -
period/2 (the median ignores the odd +1-frame outlier). A bright LED already shows when it
comes on during the exposure, which shortens the measured delay by about half the exposure
time: pass the exposure (`--exposure-ms`, from v4l2-ctl; exposure_absolute is in 100 us
units on many drivers) to add it back. Events next to frames the reader skipped are
dropped. The spread (max - min) should be close to one frame period; much more means
missed frames or USB jitter. The switch time is the midpoint of the RTS request (~1 ms).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run import load_config  # noqa: E402
from tracking.detect import DetectConfig  # noqa: E402


def estimate_offset(on_times, frames, period, window=0.1, exposure_s=0.0, skipped=()):
    """on_times: switch-on times. frames: list of (raw stamp, LED visible) in time order.
    skipped: stamps where the reader missed a frame; events within 3 periods are dropped.
    Returns (offset estimate, delays) where delays[i] = first visible stamp - on_times[i]
    (events with no visible frame within `window` s, or already visible before the switch,
    are skipped too)."""
    stamps = np.array([f[0] for f in frames])
    seen = np.array([bool(f[1]) for f in frames])
    skipped = np.asarray(skipped, float)
    delays = []
    for t0 in on_times:
        if len(skipped) and np.any(np.abs(skipped - t0) < 3 * period + window / 2):
            continue
        before = (stamps < t0) & (stamps > t0 - 2 * period)
        if np.any(seen[before]):      # LED was not off before this switch: skip
            continue
        after = np.nonzero((stamps >= t0) & (stamps < t0 + window) & seen)[0]
        if len(after):
            delays.append(stamps[after[0]] - t0)
    delays = np.array(delays)
    if len(delays) == 0:
        return None, delays
    return float(np.median(delays) - period / 2 + exposure_s / 2), delays


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "ground.toml"))
    ap.add_argument("--port", default=None, help="USB-UART with the LED on RTS (default: [crsf] port)")
    ap.add_argument("--events", type=int, default=60)
    ap.add_argument("--exposure-ms", type=float, default=0.0, help="camera exposure time (bias correction)")
    args = ap.parse_args()

    import serial  # pyserial

    from tracking.capture import CameraStream

    cfg = load_config(args.config)
    c = cfg["cameras"]
    det = DetectConfig(**cfg.get("detect", {}))
    period = 1.0 / c["fps"]
    streams = [CameraStream(dev, det, width=c["width"], height=c["height"], fps=c["fps"],
                            exposure=c.get("exposure"), gain=c.get("gain"),
                            buffers=c.get("buffers", 2), controls=c.get("v4l2_controls"),
                            stamp_offset_s=0.0)          # raw stamps
               for dev in c["devices"]]
    for s in streams:
        s.start()
    port = serial.Serial(args.port or cfg["crsf"]["port"], 115200)
    port.rts = False
    frames = [[] for _ in streams]
    last_seq = [0] * len(streams)

    def poll(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            for k, s in enumerate(streams):
                latest = s.get()
                if latest is not None and latest[0] != last_seq[k]:
                    if latest[0] != last_seq[k] + 1 and last_seq[k]:
                        frames[k].append((latest[1] - 1e-6, None))   # marks a skipped frame
                    last_seq[k] = latest[0]
                    frames[k].append((latest[1], len(latest[2]) > 0))
            time.sleep(0.0005)

    rng = np.random.default_rng()
    on_times = []
    try:
        poll(1.0)
        for i in range(args.events):
            t_a = time.monotonic()
            port.rts = True                                  # LED on
            t_b = time.monotonic()
            on_times.append(0.5 * (t_a + t_b))
            poll(0.15)
            port.rts = False                                 # LED off
            poll(0.15 + rng.uniform(0.0, 0.1))               # random phase vs the cameras
            print(f"\r{i + 1}/{args.events}", end="", flush=True)
        print()
    finally:
        port.rts = False
        port.close()
        for s in streams:
            s.stop()

    for k, dev in enumerate(c["devices"]):
        fr = [f for f in frames[k] if f[1] is not None]
        gaps = [f[0] for f in frames[k] if f[1] is None]
        skipped = len(gaps)
        off, d = estimate_offset(on_times, fr, period, exposure_s=1e-3 * args.exposure_ms, skipped=gaps)
        if off is None:
            print(f"{dev}: LED never seen; check wiring, exposure and that the LED is in view")
            continue
        print(f"{dev}: stamp_offset_s = {off:.4f}  ({len(d)} events, delay min {1e3 * d.min():.1f} "
              f"max {1e3 * d.max():.1f} ms, spread {1e3 * (d.max() - d.min()):.1f} ms vs period "
              f"{1e3 * period:.1f} ms, {skipped} frames skipped by the reader)")
    print("Put the value (or the mean over cameras) in [cameras] stamp_offset_s.")


if __name__ == "__main__":
    main()
