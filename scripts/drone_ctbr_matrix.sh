#!/usr/bin/env bash
# Train the drone env under several airframe/action/realism configs and keep one log each.
#   bash scripts/drone_ctbr_matrix.sh E0 E1 ...     (run inside an aalto mirror)
# Builds the default (bf16) trainer once; bf16 checkpoints also load in the CPU viewer.
set -euo pipefail
. scripts/aalto_puffer_env.sh
[ -x ./puffer_drone ] || bash build.sh drone puffer_drone
mkdir -p logs_ctbr

REAL="--env.obs_latency_min=1 --env.obs_latency_max=3 --env.act_latency_min=1 --env.act_latency_max=2 \
--env.obs_noise_pos=0.005 --env.obs_noise_vel=0.05 --env.obs_noise_att=0.02 --env.obs_noise_omega=0.1 --env.dr=0.1"

for name in "$@"; do
    case "$name" in
        E0) args="" ;;
        E1) args="--env.action_mode=1" ;;
        E2) args="--env.drone_profile=1" ;;
        E3) args="--env.drone_profile=1 --env.action_mode=1" ;;
        E4) args="--env.drone_profile=1 --env.action_mode=1 $REAL" ;;
        E4long) args="--env.drone_profile=1 --env.action_mode=1 $REAL --train.total_timesteps=400000000" ;;
        *) echo "unknown config $name" >&2; exit 1 ;;
    esac
    echo "== $name: $args"
    # shellcheck disable=SC2086
    ./puffer_drone train $args > "logs_ctbr/$name.log" 2>&1
    ls -td checkpoints/drone/*/ | head -1 > "logs_ctbr/$name.ckpt"
    echo "   done, checkpoints in $(cat "logs_ctbr/$name.ckpt")"
done
