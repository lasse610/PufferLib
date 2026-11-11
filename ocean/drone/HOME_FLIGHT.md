# Home Flight: Status

One page. Goal: fly a real 75 mm brushless tiny whoop at home with a policy trained here.
Policy on a PC sends collective thrust + body rates over ExpressLRS to Betaflight; position
comes from home-built multi-camera tracking. No external mocap lab.

## Current state (2026-11-11)

Sim additions to upstream `ocean/drone` (all default off, so upstream behaviour is
bit-identical, checked against a saved checkpoint):

| Key | What |
|---|---|
| `drone_profile=1` | Whoop constants. **Estimates**: 30 g, 75 mm, TWR ~3.8, 30 ms motors. Replace with measurements. |
| `action_mode=1` | Collective thrust + body rates via a 500 Hz rate loop (P + D on measurement, gyro feedforward, airmode desaturation) using nominal constants. |
| `obs_latency_*`, `act_latency_*` | Delays in 10 ms steps, sampled per episode. Exact (tested). |
| `obs_noise_*` | Position / velocity / attitude / gyro noise. |

Rate loop step response (`tests/drone_realism_test.c`): whoop 60 ms to 90%, 3% overshoot.
Crazyflie 240 ms (its upstream motor time constant is 0.15 s).

## Results: hover + race, upstream hyperparameters, RTX 3080

| Run | Airframe | Actions | Realism | Steps | Hover perf (dist) | Race completed |
|---|---|---|---|---|---|---|
| E0 | Crazyflie | motor | none | 89M | 0.72 (1.7 cm) | 99.3% |
| E1 | Crazyflie | CTBR | none | 89M | 0.81 (1.5 cm) | 100% |
| E2 | whoop | motor | none | 89M | 0.65 (1.8 cm) | 100% |
| E3 | whoop | CTBR | none | 89M | 0.49 (10.6 cm) | 100% |
| E4 | whoop | CTBR | yes | 89M | 0.41 (9.9 cm) | 100% |
| E4long | whoop | CTBR | yes | 400M | 0.76 (2.5 cm) | 100% |

Realism = obs delay 10-30 ms, action delay 10-20 ms, noise (5 mm, 0.05 m/s, 0.02 rad,
0.1 rad/s), dr 0.1. E4long under stress (race, CPU eval): delays beyond training
(50 + 30 ms) 0.81; dr 0.2: 0.96; 4x position/velocity noise: 0.996.

Reproduce: `aalto push <host>` then `aalto job start <host> m 'bash scripts/drone_ctbr_matrix.sh E0 E1 E2 E3 E4 E4long'`.

## Open questions

- Hover precision with CTBR on the whoop needs ~4x the steps of motor mode. Fine at
  400M (2 minutes); revisit if the real constants make it worse.
- Gyro rate in the observation comes from the flight controller. Over ELRS telemetry it is
  slow; the alternative is differentiating tracked attitude. Decide once the link is built.
- The sim has no floor, ground effect, or prop wash. Matters for take-off and hover near
  the ground.

## Next

1. Buy parts; measure mass, thrust curve (kitchen-scale thrust stand), motor time
   constant, inertia (swing test). Put them in the whoop profile.
2. Build tracking; measure position noise and end-to-end delay; set the realism keys.
3. Retrain, then first hover with a kill switch.

## Gotchas

- Float32 (`--float`) checkpoints do not load correctly in the CPU viewer (alignment).
  Use the default bf16 build for anything you want to watch locally.
- The Claude Code shell is zsh: `$VAR` holding several flags is passed as ONE argument.
  Run flag loops under `bash -c`.
