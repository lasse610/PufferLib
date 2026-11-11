"""One-factor-at-a-time SITL: ideal hardware plus one error source at a time.

    uv run python tools/sitl_factors.py [--seeds 4] [--checkpoint ...]
"""

import argparse
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sitl.sim import Reality, Scenario, run  # noqa: E402

FACTORS = [
    ("ideal", {}),
    ("noise 0.3px", {"noise_px": 0.3}),
    ("dropout 5%", {"dropout": 0.05}),
    ("calib 3mm/0.2deg", {"calib_pos_mm": 3.0, "calib_rot_deg": 0.2}),
    ("led err 1.5mm", {"led_err_mm": 1.5}),
    ("sag 0.75", {"sag_start": 0.75, "sag_end": 0.75}),
    ("sag 1.05", {"sag_start": 1.05, "sag_end": 1.05}),
    ("hover thr -15%", {"hover_throttle_err": -0.15}),
    ("hover thr +15%", {"hover_throttle_err": 0.15}),
    ("gamma 1.6", {"gamma_true": 1.6}),
    ("gamma 2.4", {"gamma_true": 2.4}),
    ("rc smoothing 20ms", {"rc_smoothing_tau": 0.02}),
    ("rate gains x0.7", {"kp_scale": 0.7, "kd_scale": 0.7}),
    ("rate gains x1.3", {"kp_scale": 1.3, "kd_scale": 1.3}),
    ("rate scale 0.9", {"rate_scale": 0.9}),
    ("packet 150Hz", {"packet_hz": 150.0}),
    ("compute 10ms", {"compute_s": 0.010}),
    ("cam latency +6ms", {"cam_extra_latency_s": 0.006}),
    ("airframe dr 0.15", {"dr": 0.15}),
]


def _one(job):
    name, over, seed, ckpt, twr = job
    return name, run(replace(Reality(seed=seed), **over), Scenario(), checkpoint=ckpt, sim_twr=twr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--sim-twr", type=float, default=None, help="policy's training thrust cap (g)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", default=None, help="comma-separated factor names")
    args = ap.parse_args()
    factors = [f for f in FACTORS if args.only is None or f[0] in args.only.split(",")]
    jobs = [(n, o, s, args.checkpoint, args.sim_twr) for n, o in factors for s in range(args.seeds)]
    with Pool(args.jobs) as pool:
        res = pool.map(_one, jobs)
    print(f"{'factor':20s} {'crash':>5} {'land':>4} {'noHO':>4} {'err':>5} {'n10':>4} {'trk':>5}  notes")
    for name, _ in factors:
        rs = [r for n, r in res if n == name]
        flew = [r for r in rs if r["policy_s"] > 5]
        notes = sorted({" ".join(r["crash_reason"].split(" ")[:2])
                        or "; ".join(d.split(": ", 1)[-1] for d in r["disarms"] if "landed" not in d)
                        for r in rs} - {""})
        err = np.mean([r["err_mean_m"] for r in flew]) if flew else float("nan")
        n10 = np.mean([r["near10_frac"] for r in flew]) if flew else float("nan")
        trk = np.nanmedian([r["track_err_mm"] for r in rs])
        print(f"{name:20s} {sum(r['crash'] for r in rs):>5} {sum(r['landed'] for r in rs):>4} "
              f"{sum(r['handover_t'] is None for r in rs):>4} {err:5.2f} {n10:4.2f} {trk:5.0f}  {notes}")


if __name__ == "__main__":
    main()
