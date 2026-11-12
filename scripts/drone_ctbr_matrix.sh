#!/usr/bin/env bash
# Train the drone env under several airframe/action/realism configs and keep one log each.
#   bash scripts/drone_ctbr_matrix.sh E0 E1 ...     (run inside an aalto mirror)
# Builds the default (bf16) trainer once; bf16 checkpoints also load in the CPU viewer.
set -euo pipefail
. scripts/aalto_puffer_env.sh
# Always rebuild: a stale binary silently ignores env keys added since it was built.
bash build.sh drone puffer_drone
mkdir -p logs_ctbr

REAL="--env.obs_latency_min=1 --env.obs_latency_max=3 --env.act_latency_min=1 --env.act_latency_max=2 \
--env.obs_noise_pos=0.005 --env.obs_noise_vel=0.05 --env.obs_noise_att=0.02 --env.obs_noise_omega=0.1 --env.dr=0.1"

ROOM="--env.hover_frac=0 --env.race_frac=0 --env.room_frac=1 --env.drone_profile=1 --env.action_mode=1"

# Heavy domain randomization for home flight (ground/sitl showed thrust calibration, battery
# sag and tracking-derived body rates are the big unknowns). 2 g thrust cap: gentler flight.
HEAVY="--env.ctbr_max_thrust=2.0 --env.dr=0.15 \
--env.obs_latency_min=1 --env.obs_latency_max=4 --env.act_latency_min=1 --env.act_latency_max=3 \
--env.obs_noise_pos=0.008 --env.obs_noise_vel=0.1 --env.obs_noise_att=0.03 --env.obs_noise_omega=0.5 \
--env.thrust_scale_min=0.75 --env.thrust_scale_max=1.15 --env.thrust_drift=0.1 \
--env.thrust_curve_min=0.8 --env.thrust_curve_max=1.25 --env.rate_gain_dr=0.3 --env.rate_scale_dr=0.1 \
--env.cmd_lag_max=0.02 --env.ext_force_dr=0.1 --env.com_offset_max=0.003 \
--env.obs_freeze_prob=0.02 --env.obs_freeze_max=5"
# Moderate: half the ranges, same structure.
MODERATE="--env.ctbr_max_thrust=2.0 --env.dr=0.1 \
--env.obs_latency_min=1 --env.obs_latency_max=3 --env.act_latency_min=1 --env.act_latency_max=2 \
--env.obs_noise_pos=0.005 --env.obs_noise_vel=0.05 --env.obs_noise_att=0.02 --env.obs_noise_omega=0.3 \
--env.thrust_scale_min=0.88 --env.thrust_scale_max=1.07 --env.thrust_drift=0.05 \
--env.thrust_curve_min=0.9 --env.thrust_curve_max=1.12 --env.rate_gain_dr=0.15 --env.rate_scale_dr=0.05 \
--env.cmd_lag_max=0.01 --env.ext_force_dr=0.05 --env.com_offset_max=0.0015 \
--env.obs_freeze_prob=0.01 --env.obs_freeze_max=3"

for name in "$@"; do
    case "$name" in
        E0) args="" ;;
        E1) args="--env.action_mode=1" ;;
        E2) args="--env.drone_profile=1" ;;
        E3) args="--env.drone_profile=1 --env.action_mode=1" ;;
        E4) args="--env.drone_profile=1 --env.action_mode=1 $REAL" ;;
        E4long) args="--env.drone_profile=1 --env.action_mode=1 $REAL --train.total_timesteps=400000000" ;;
        # Bedroom task only (task_room.h), whoop, CTBR.
        R0) args="$ROOM --train.total_timesteps=400000000" ;;
        R1) args="$ROOM $REAL --train.total_timesteps=400000000" ;;
        R2) args="$ROOM $REAL --train.total_timesteps=1000000000" ;;
        # Warm starts: INIT=<checkpoint .bin> (upload it first with `aalto upload`).
        R3|R4) args="$ROOM $REAL --train.total_timesteps=400000000 --base.load_model_path=$INIT" ;;
        # Stability: R1 learned the task by ~150M steps, then PPO blew up at ~275M
        # (kl 587, clipfrac 1). Shorter cosine schedule / lower LR, frequent checkpoints.
        R6) args="$ROOM $REAL --train.total_timesteps=250000000 --base.checkpoint_interval=50" ;;
        R7) args="$ROOM $REAL --train.total_timesteps=400000000 --train.learning_rate=0.0043 --base.checkpoint_interval=50" ;;
        R8) args="$ROOM $REAL --env.obs_latency_min=0 --env.obs_latency_max=4 --env.act_latency_min=0 --env.act_latency_max=3 --train.total_timesteps=400000000 --train.learning_rate=0.0043 --base.checkpoint_interval=50" ;;
        H1) args="$ROOM $HEAVY --train.total_timesteps=250000000 --base.checkpoint_interval=25" ;;
        H2) args="$ROOM $HEAVY --train.total_timesteps=400000000 --base.checkpoint_interval=25" ;;
        H3) args="$ROOM $HEAVY --train.total_timesteps=400000000 --train.clip_coef=0.15 --base.checkpoint_interval=25" ;;
        M1) args="$ROOM $MODERATE --train.total_timesteps=250000000 --base.checkpoint_interval=25" ;;
        # Stability: every long run so far learned the task, then collapsed after the
        # action log-std shrank (entropy ~ -9). drone.ini ent_coef is 1.3e-4.
        S1) args="$ROOM $MODERATE --train.total_timesteps=500000000 --train.ent_coef=0.002 --base.checkpoint_interval=25" ;;
        S2) args="$ROOM $HEAVY --train.total_timesteps=500000000 --train.ent_coef=0.002 --base.checkpoint_interval=25" ;;
        S3) args="$ROOM $HEAVY --train.total_timesteps=500000000 --train.ent_coef=0.005 --base.checkpoint_interval=25" ;;
        S4) args="$ROOM $MODERATE --train.total_timesteps=500000000 --base.checkpoint_interval=25" ;;
        R5) args="--env.hover_frac=0.5 --env.race_frac=0 --env.room_frac=0.5 --env.drone_profile=1 --env.action_mode=1 $REAL --train.total_timesteps=1000000000" ;;
        *) echo "unknown config $name" >&2; exit 1 ;;
    esac
    echo "== $name: $args"
    # shellcheck disable=SC2086
    ./puffer_drone train $args > "logs_ctbr/$name.log" 2>&1
    ls -td checkpoints/drone/*/ | head -1 > "logs_ctbr/$name.ckpt"
    echo "   done, checkpoints in $(cat "logs_ctbr/$name.ckpt")"
done
