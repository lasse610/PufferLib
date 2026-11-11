"""Hardware-free accuracy report for the tracking pipeline on the synthetic bedroom.

    uv run python tools/synth_accuracy.py [--cameras 3] [--noise 0.2] [--seed 0]

1. Calibration recovery: waved LED -> extrinsics (BA) -> stick scale -> floor alignment,
   compared with the true cameras.
2. Static triangulation accuracy with the estimated calibration.
3. End-to-end flight: unsynced cameras at 187 fps with random phase, LED dropouts and
   blob merging, 100 Hz tracker + filter, compared with the true trajectory.
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quat import quat_inverse, quat_log, quat_mul, quat_rotate, rotation_angle_deg  # noqa: E402
from tracking import calib, synth  # noqa: E402
from tracking.tracker import Tracker, TrackerConfig  # noqa: E402
from tracking.triangulate import match_and_triangulate  # noqa: E402


def normalized(cams, px_groups):
    return [[cams[c].undistort(p) for c, p in enumerate(g)] for g in px_groups]


def run_calibration(truth, noise, rng, n_wand=2000, n_stick=300, stick=0.5):
    cams = [copy.deepcopy(c) for c in truth]
    for c in cams:
        c.R = c.t = None
    wand = synth.wand_path(n_wand, rng)
    samples = [synth.observe(truth, wand[i:i + 1], noise, dropout=0.05, rng=rng)[0]
               for i in range(n_wand)]
    ba = calib.calibrate_extrinsics(cams, normalized(cams, samples))

    sticks = []
    for _ in range(n_stick):
        c = synth.wand_path(1, rng)[0]
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        pts = np.array([c - 0.5 * stick * d, c + 0.5 * stick * d])
        sticks.append(synth.observe(truth, pts, noise, rng=rng)[0])
    sc = calib.set_scale(cams, normalized(cams, sticks), stick)

    def placed(p, frames=100):  # LED held still for ~1 s, average the triangulations
        Xs = []
        for _ in range(frames):
            obs = synth.observe(truth, p[None], noise, rng=rng)[0]
            found = match_and_triangulate(cams, [cams[c].undistort(x) for c, x in enumerate(obs)])
            if found:
                Xs.append(found[0][0])
        return np.mean(Xs, axis=0)

    origin = np.array([0.5, 0.5, 0.0])
    calib.align_world(cams, placed(origin), placed(np.array([2.5, 0.5, 0.0])),
                      placed(np.array([1.0, 3.0, 0.0])), origin_world=origin)
    pos_err = [1000 * np.linalg.norm(a.center - b.center) for a, b in zip(cams, truth)]
    rot_err = [rotation_angle_deg(a.R, b.R) for a, b in zip(cams, truth)]
    return cams, {"ba_rms_px": ba["rms_px"], "samples": ba["num_samples"],
                  "scale_frames": sc["num_frames"], "stick_std_mm": sc["length_std_mm"],
                  "cam_pos_err_mm": pos_err, "cam_rot_err_deg": rot_err}


def static_triangulation(cams, truth, noise, rng, n=500):
    pts = synth.wand_path(n, rng)
    err = []
    for p in pts:
        obs = synth.observe(truth, p[None], noise, rng=rng)[0]
        found = match_and_triangulate(cams, [cams[c].undistort(x) for c, x in enumerate(obs)])
        if found:
            err.append(1000 * np.linalg.norm(found[0][0] - p))
    return np.array(err)


def flight(cams, truth, layout, noise, rng, seconds=10.0, fps=187.0, dropout=0.03, merge_px=1.5,
           max_skew_s=None):
    """Simulate unsynced cameras and the 100 Hz loop. Returns error arrays."""
    tracker = Tracker(cams, layout)
    tracker.cfg = TrackerConfig(max_skew_s=max_skew_s or 1.1 / fps)
    phases = rng.uniform(0, 1 / fps, len(truth))
    errs = {k: [] for k in ("pos_mm", "att_deg", "vel_mps", "omega_rps", "raw_pos_mm")}
    tracked = 0
    ticks = int(seconds * 100)
    latency = 0.004  # frame readout + detection before the control tick can use it
    for k in range(ticks):
        now = 1.0 + k * 0.01
        frames = []
        for c, cam in enumerate(truth):
            tc = np.floor((now - latency - phases[c]) * fps) / fps + phases[c]
            pos, _, q, _ = synth.drone_trajectory(tc)
            px, _ = synth.observe([cam], synth.led_world(layout, pos, q), noise,
                                  dropout=dropout, merge_px=merge_px, rng=rng)
            frames.append((tc, px[0]))
        m = tracker.update(frames)
        st = tracker.state(now)
        if m is not None:
            tracked += 1
            errs["raw_pos_mm"].append(1000 * np.linalg.norm(m.pos - synth.drone_trajectory(m.t)[0]))
        if st is None or k < 50:  # let the filter converge for 0.5 s
            continue
        pos, vel, q, w, age = st
        tp, tv, tq, tw = synth.drone_trajectory(now)
        errs["pos_mm"].append(1000 * np.linalg.norm(pos - tp))
        errs["att_deg"].append(np.degrees(np.linalg.norm(quat_log(quat_mul(quat_inverse(tq), q)))))
        errs["vel_mps"].append(np.linalg.norm(vel - tv))
        errs["omega_rps"].append(np.linalg.norm(w - tw))
    out = {k: np.array(v) for k, v in errs.items()}
    out["tracked_frac"] = tracked / ticks
    return out


def summarize(name, a, unit):
    return f"  {name:<22} mean {np.mean(a):7.3f} {unit:<4} p95 {np.percentile(a, 95):7.3f} max {np.max(a):7.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", type=int, default=3)
    ap.add_argument("--noise", type=float, default=0.2, help="blob centroid noise, px")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=320, help="320 (187 fps) or 640 (60 fps)")
    ap.add_argument("--fps", type=float, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    size = (args.width, args.width * 3 // 4)
    fps = args.fps or (187.0 if args.width <= 320 else 60.0)
    truth = synth.room_cameras(args.cameras, seed=args.seed, size=size)

    cams, cal = run_calibration(truth, args.noise, rng)
    print(f"Calibration ({args.cameras} cameras {size[0]}x{size[1]}, {args.noise} px noise)")
    print(f"  BA reprojection RMS    {cal['ba_rms_px']:.3f} px over {cal['samples']} samples")
    print(f"  stick length std       {cal['stick_std_mm']:.2f} mm ({cal['scale_frames']} frames)")
    print(f"  camera position error  {np.round(cal['cam_pos_err_mm'], 1).tolist()} mm")
    print(f"  camera rotation error  {np.round(cal['cam_rot_err_deg'], 3).tolist()} deg")

    tri = static_triangulation(cams, truth, args.noise, rng)
    print("Static single-LED triangulation (estimated calibration)")
    print(summarize("position error", tri, "mm"))

    f = flight(cams, truth, synth.DEFAULT_LAYOUT, args.noise, rng, fps=fps)
    print(f"Flight, 4 LEDs, unsynced {fps:.0f} fps cameras, 100 Hz loop (tracked {100 * f['tracked_frac']:.1f}% of ticks)")
    print(summarize("raw pose position", f["raw_pos_mm"], "mm"))
    print(summarize("filtered position", f["pos_mm"], "mm"))
    print(summarize("attitude", f["att_deg"], "deg"))
    print(summarize("velocity", f["vel_mps"], "m/s"))
    print(summarize("body rate", f["omega_rps"], "rad/s"))


if __name__ == "__main__":
    main()
