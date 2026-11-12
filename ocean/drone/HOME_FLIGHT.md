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
  calibration, disarm on any signal. 51 hardware-free tests. Untested on hardware.
- **SITL** (`ground/sitl`): the real ground station flying the training physics, with
  simulated cameras, ELRS link (packet rate, AUX round-robin) and a virtual Betaflight (true
  throttle curve, battery sag, ANGLE mode with trim, rate I-term with iterm_relax). Cameras
  are rendered: each LED is a blurred spot (brightness from distance and the LED's emission
  cone) found by the ground station's own detector, plus rolling shutter, frame timing and
  calibration error. Camera stands are obstacles. (Floor reflections are modelled but never
  reach a camera: the LEDs face up.) `uv run python ground/tools/sitl_eval.py
  --layout stands --cameras 4 --n 128` sweeps random hardware setups.
- **Reviews** (2026-11-12): three independent reviews (link/Betaflight/ELRS against their
  sources; tracking, policy parity and SITL; the C sim), then a fourth of the fixes. All
  findings are fixed. The biggest: the old SITL camera model was optimistic (below), and
  disarm was never sent after a closed terminal (now tested end to end with ptys).

**Planned setup: a "virtual room"**: a 1.6 x 1.6 m flight area in the middle of the
bedroom (the safety box), 3 cameras high up around it, on the walls or on 2.2 m stands
(`ground/README.md`, Cameras), and the two-rod LED cross (`ground/README.md`, LED layout).
The policy needs no retraining for it: it never sees absolute position, only the target
offset.

| SITL with rendered cameras, M1, 128 random setups | crashed | clean landings | never took off |
|---|---|---|---|
| virtual room, 4 cameras, old ~14 cm LED pattern | 11 | 44 | 73 |
| virtual room, 4 cameras, old pattern x2 (28 cm) | 5 | 122 | 1 |
| whole room, 3 wall cameras, old pattern x2 | 24 | 88 | 4 |
| **virtual room, 4 cameras, two-rod cross (~17 cm)**, seeds 7000 | 4 | 121 | 2 |
| **same, fresh seeds 8000** | 3 | 123 | 2 |
| virtual room, 3 cameras, two-rod cross | 3 | 117 | 5 |

Final check after the fourth review's fixes (stands as obstacles, calibration error within
the README's acceptance, brighter wide-angle LEDs, Betaflight's I-term reset), fresh seeds
9000-9127, two-rod cross:

| SITL, 128 random setups each | crashed | clean landings |
|---|---|---|
| small area, 4 cameras on stands | 5 | 121 |
| small area, 3 cameras on stands | 5 | 119 |
| **small area, 3 cameras on the walls** | **5** | **120** |
| whole room, 3 cameras on the walls | 16 (10 into walls) | 104 |

So the gain comes from flying a small area with clearance around it, not from where the
cameras are: wall cameras watching the small area do as well as stands (the earlier
"stands vs walls" rows compared different task sizes). A 4th camera makes no difference.

Policy precision in all flyable rows: ~56% of the time within 10 cm, mean error ~13.5 cm.
Earlier numbers in this file's history (0-1 crashes of 128) came from the old camera model,
which treated LEDs as points that merged only below 1.5 px; real blobs are 2-4 px.

## Hardware conclusions from SITL

| Choice | Result |
|---|---|
| LED pattern size | the deciding factor: LEDs closer than ~4 px in an image merge. Two-rod cross ~16/17 cm (README) = old pattern at 28 cm |
| Wide-angle SMD LEDs, facing up | the emission cone matters at the cameras' ~40-50 deg view angle; 5 mm LEDs are too narrow |
| Small flight area with clearance (virtual room) vs the whole room | 5 vs 16 crashes of 128; camera position (walls or stands) does not matter |
| 3 vs 4 cameras | 5 vs 5 crashes of 128: 3 are enough |
| Camera height and aim | 2.2 m, aimed at 0.6 m: the take-off spot must sit well inside every image |
| 320x240 @ 187 fps, not 640x480 @ 60 | unsynced cameras at 60 fps rarely give frame pairs within 6 ms |
| Betaflight I-term | the policy (trained without one) flies the same with I/P 6-14 (0-1 crashes of 128, old camera model) |

## Measure first when the hardware arrives

1. LED blob size and centroid noise (`ground/tools/led_view.py`, auto gain off) and the
   camera timestamp offset (`ground/tools/stamp_offset.py`).
2. Mass, thrust curve (`hover_throttle`, `gamma`), motor time constant, inertia (with the LED
   cross; the profile still has 75 mm geometry); put them in
   `DRONE_PROFILES[PROFILE_WHOOP75]` and `ground.toml`, retrain M1 (consider randomizing the
   rate loop's I gain then).
3. End-to-end delay; set the training delay range to cover it with margin (the policy
   degrades past ~50 ms total, sim stress test).
4. Betaflight: accelerometer calibration, `angle_limit` (4.5+) or `level_limit` (4.4) ->
   `[mapping] bf_angle_limit_deg`, failsafe (`rxfail` AUX1); bench tests A-C (README),
   including pulling the USB-UART.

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
- Not modelled in SITL: the frame/props hiding an LED (only the emission cone is), other IR
  sources, furniture inside the hard box. The tracker does not correct rolling shutter
  (SITL renders it; ~4 mm at 1 m/s).

## Gotchas

- Float32 (`--float`) checkpoints load wrongly in the CPU viewer; use default bf16 builds.
- The Claude Code shell is zsh: a `$VAR` holding several flags is ONE argument; use bash.
- `scripts/drone_ctbr_matrix.sh` always rebuilds: a stale trainer ignores new env keys.
- Multiprocessing sweeps: never wrap an already-patched function inside a job (patches nest
  across jobs in a worker); patch via config instead.
