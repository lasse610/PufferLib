# Home Flight: Status

Goal: fly a real 65 mm brushless tiny whoop in a bedroom with a policy trained here. The
policy runs on a ground-station laptop and sends collective thrust + body rates (CTBR) over
ExpressLRS to Betaflight; position comes from home-built IR-LED camera tracking.

## Where things stand (2026-11-12)

- **Sim** (`ocean/drone`, all opt-in, defaults bit-identical to upstream): whoop profile
  (estimated constants), CTBR rate loop, sensing delays and noise, bedroom task
  (`task_room.h`), heavy domain randomization incl. a 2 g thrust cap.
- **Policy in use: M1** (`scripts/drone_ctbr_matrix.sh M1`): bedroom task, 2 g cap, moderate
  randomization, 250M steps. `ground/ground.toml` points at it with `sim_twr = 2.0`.
- **Ground station** (`ground/`): tracking, policy, CRSF link, safety, scripted take-off and
  landing, blind hold on tracking loss, soft/hard safety box, online hover-throttle
  calibration. 46 hardware-free tests. Untested on hardware.
- **SITL** (`ground/sitl`): the real ground station flying the training physics, with
  simulated cameras (frame timing, noise, calibration error), ELRS link (packet rate, AUX
  round-robin) and a virtual Betaflight (true throttle curve, battery sag, ANGLE mode with
  trim). `uv run python ground/tools/sitl_eval.py --n 128` sweeps random hardware setups.

**Planned setup: a "virtual room"**: a 1.6 x 1.6 m flight area inside the bedroom with the
cameras on 2.2 m stands around it (`ground/README.md`, Cameras; SITL `--layout stands`).
Shorter cables, closer cameras, and the safety box rather than the walls as the boundary.
The policy needs no retraining: it never sees absolute position, only the target offset.

| SITL, 128 random setups each | crashed | clean landings | within 10 cm | mean error |
|---|---|---|---|---|
| whole bedroom, 3 wall cameras, seeds 6000 | 6 | 121 | 51% | 15.0 cm |
| whole bedroom, 3 wall cameras, seeds 7000 (fresh) | 4 | 123 | 52% | 15.2 cm |
| virtual room, 3 stand cameras, seeds 6000 | 3 | 125 | 52% | 13.7 cm |
| virtual room, 3 stand cameras, seeds 7000 (fresh) | 3 | 124 | 53% | 13.8 cm |
| virtual room, 4 stand cameras, seeds 6000 | 0 | 128 | 53% | 13.8 cm |
| virtual room, 4 stand cameras, seeds 7000 (fresh) | 1 | 125 | 54% | 13.6 cm |

With 3 cameras the virtual room is as safe as the whole room (the difference is noise) and
tracks better (half the tracking dropouts on the fresh seeds); the 4th camera is what
removes most crashes. The remaining failures are tracking dropouts that end in a disarm or
a drop, and one overshoot above the box where the drone left the cameras' view.

## Hardware conclusions from SITL

| Choice | Result |
|---|---|
| LED spread 1.6x a bare whoop (~14 cm span, e.g. carbon-rod cross) | crashes 10 -> 3 of 32; the bare pattern is a few pixels wide at 3 m and cross-camera matching makes ghost points |
| 4th camera | 3 -> 0-1 crashes of 128 in the virtual room (table above); worth the ~€10 |
| Camera height and aim | 2.2 m, aimed at 0.6 m: the take-off spot must sit well inside every image |
| 320x240 @ 187 fps, not 640x480 @ 60 | unsynced cameras at 60 fps rarely give frame pairs within 6 ms: tracking ~40-50% of ticks |
| PS3 Eye centroid noise | the deciding unknown: tracking on the floor is fine at 0.2 px, ~50% at 0.35 px |

## Measure first when the hardware arrives

1. Centroid noise of an LED blob (`ground/tools/led_view.py`) and the camera timestamp
   offset (`[cameras] stamp_offset_s`, LED blink test).
2. Mass, thrust curve (`hover_throttle`, `gamma`), motor time constant, inertia; put them in
   `DRONE_PROFILES[PROFILE_WHOOP75]` and `ground.toml`, retrain M1.
3. End-to-end delay; set the training delay range to cover it with margin (the policy
   degrades past ~50 ms total, sim stress test).
4. Betaflight `get angle_limit` -> `[mapping] bf_angle_limit_deg`; bench tests A-C (README).

## What SITL taught (each fixed and kept)

- Tracker gate must predict from raw measurements, not the lagging filter.
- Never cut motors on a short tracking dropout or a box exit mid-air: ANGLE-mode blind hold,
  scripted landing; hard box only 0.15 m beyond the soft one.
- Scripted take-off/landing need vertical-speed control (P+I) and ANGLE mode with a position
  hold; zero-rate ACRO drifts into walls.
- Hover-throttle calibration online (stick-space averaging, 3 s): crashes 6 -> 2 of 128.
  A theoretically unbiased thrust-space version flew worse (10 vs 3); kept stick-space.
- Land via a policy approach to 0.7 m: 0.5 m is the edge of the trained targets and bounced.

## Training notes

- PPO collapse (KL blow-up after the action log-std shrinks) in every long run with
  `ent_coef = 1.3e-4`; `ent_coef = 0.002` removes it (500M steps stable), 0.005 never learns.
- Heavy randomization (H1, S2) trades precision for no measurable robustness gain over M1
  in SITL; S2's 0-crash result on its selection seeds did not hold on fresh seeds.
- Choose checkpoints on SITL, select on one seed set and confirm on a fresh one.

| Run | Config | SITL |
|---|---|---|
| R6 | bedroom, light realism, uncapped | 7/32 crashed, 17% within 10 cm (early ground code, small LEDs) |
| M1 | same comparison | 10/32 crashed, 45% within 10 cm |
| **M1** | final ground code, 1.6x LEDs | 3-6/128 crashed, ~50% within 10 cm |
| S2@262M | heavy DR, ent 0.002 | 0/64 on its selection seeds, 4/64 on fresh seeds; ~40% |

## Open problems

- Remaining SITL crashes: ceiling overshoots right after handover with large thrust
  mismatch, occasional tracking wrong-locks after long dropouts, and (virtual room) an
  overshoot above the box top where the cameras lose the drone and the blind hold keeps
  hover throttle while it is still climbing.
- Body rate in the observation comes from differentiating tracked attitude (~0.5-1 rad/s
  error); the FC gyro would be better if ELRS telemetry is fast enough.
- The sim has no ground effect or prop wash; SITL's floor contact is crude.

## Gotchas

- Float32 (`--float`) checkpoints load wrongly in the CPU viewer; use default bf16 builds.
- The Claude Code shell is zsh: a `$VAR` holding several flags is ONE argument; use bash.
- `scripts/drone_ctbr_matrix.sh` always rebuilds: a stale trainer ignores new env keys.
- Multiprocessing sweeps: never wrap an already-patched function inside a job (patches nest
  across jobs in a worker); patch via config instead.
