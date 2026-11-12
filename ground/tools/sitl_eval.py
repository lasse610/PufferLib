"""Fly the ground station in simulation (sitl/sim.py) across many random hardware setups.

    uv run python tools/sitl_eval.py                      # 24 random realities, ground.toml policy
    uv run python tools/sitl_eval.py --n 64 --checkpoint ../checkpoints/drone/<run>/<step>.bin
    uv run python tools/sitl_eval.py --ideal              # one flight, perfect hardware, verbose
    uv run python tools/sitl_eval.py --set hover_throttle_err=0.2 --set sag_start=0.8
    uv run python tools/sitl_eval.py --layout stands      # 1.6 m virtual room, cameras on stands

Prints one row per flight and a summary. --set overrides Reality fields for every flight.
"""

import argparse
import json
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sitl.sim import Reality, Scenario, _load_lib, run  # noqa: E402


def _one(job):
    reality, checkpoint, twr, config, scenario = job
    return run(reality, scenario, config=config, checkpoint=checkpoint, sim_twr=twr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--config", default=None, help="ground.toml variant (relative paths resolve from it)")
    ap.add_argument("--sim-twr", type=float, default=None, help="policy's training thrust cap (g)")
    ap.add_argument("--ideal", action="store_true")
    ap.add_argument("--cam", choices=["320", "640"], default=None, help="fix the camera mode")
    ap.add_argument("--set", action="append", default=[], help="Reality field=value for all flights")
    ap.add_argument("--layout", default="walls", help="camera layout (tracking/synth.py LAYOUTS)")
    ap.add_argument("--cameras", type=int, default=3)
    ap.add_argument("--led-scale", type=float, default=1.0, help="scale the [leds] layout")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--json", default=None, help="write all results here")
    args = ap.parse_args()

    over = {}
    for kv in args.set:
        k, v = kv.split("=")
        over[k] = type(getattr(Reality(), k))(float(v))
    cam = {"320": (320, 187.0), "640": (640, 60.0)}.get(args.cam)
    scenario = Scenario(layout=args.layout, cameras=args.cameras, led_scale=args.led_scale)
    if args.ideal:
        r = run(replace(Reality(), **over), scenario, config=args.config, checkpoint=args.checkpoint,
                sim_twr=args.sim_twr, verbose=True)
        print(json.dumps({k: v for k, v in r.items() if k != "reality"}, indent=1, default=str))
        return
    jobs = [(replace(Reality.random(args.seed0 + i, cam), **over), args.checkpoint, args.sim_twr, args.config,
             scenario) for i in range(args.n)]
    _load_lib()          # build the plant library once, before the workers start
    with Pool(args.jobs) as pool:
        res = pool.map(_one, jobs)

    print(f"{'seed':>5} {'cam':>4} {'sag':>5} {'hovE':>5} {'gam':>4} {'smo':>4} {'crash':>5} "
          f"{'land':>4} {'err':>5} {'p95':>5} {'n10':>4} {'tilt':>4} {'trk':>4} {'wErr':>4}  note")
    for r in res:
        re = r["reality"]
        note = r["crash_reason"] or ("; ".join(d.split(": ", 1)[-1] for d in r["disarms"]
                                               if "landed" not in d))
        print(f"{r['seed']:>5} {re['width']:>4} {re['sag_start']:5.2f} {re['hover_throttle_err']:+5.2f} "
              f"{re['gamma_true']:4.1f} {1e3 * re['rc_smoothing_tau']:4.0f} {str(r['crash'])[0]:>5} "
              f"{str(r['landed'])[0]:>4} {r['err_mean_m']:5.2f} {r['err_p95_m']:5.2f} "
              f"{r['near10_frac']:4.2f} {r['tilt_max_deg']:4.0f} {r['track_err_mm']:4.0f} "
              f"{r['omega_err_rms']:4.2f}  {note}")
    n = len(res)
    crashes = sum(r["crash"] for r in res)
    landed = sum(r["landed"] for r in res)
    flew = [r for r in res if r["policy_s"] > 10]
    print(f"\n{n} flights: {crashes} crashed, {landed} landed cleanly, "
          f"{sum(r['handover_t'] is None for r in res)} never handed over, "
          f"{sum(r['box_exits'] > 0 for r in res)} left the safety box")
    if flew:
        import numpy as np
        print(f"over {len(flew)} flights with >10 s of policy flight: mean error "
              f"{np.mean([r['err_mean_m'] for r in flew]):.3f} m, within 10 cm "
              f"{np.mean([r['near10_frac'] for r in flew]):.2f}, p95 {np.mean([r['err_p95_m'] for r in flew]):.3f} m")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
