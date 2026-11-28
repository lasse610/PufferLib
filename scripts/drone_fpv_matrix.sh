#!/usr/bin/env bash
# €0 Go/No-Go benchmark for onboard-FPV indoor gate racing (no external cameras).
#   bash scripts/drone_fpv_matrix.sh F0_oracle | F1_fpv_angle | F2_fpv_acro | F3_fpv_acro_att
set -euo pipefail
if [ -z "${FPV_PRINT_ARGS:-}" ]; then
    . scripts/aalto_puffer_env.sh
    if [ -n "${FPV_NVCC_FLAGS:-}" ]; then
        export NVCC_EXTRA="${NVCC_EXTRA:-} ${FPV_NVCC_FLAGS}"
    fi
    bash build.sh drone puffer_drone
    mkdir -p logs_fpv
fi

COMMON="--env.hover_frac=0 --env.race_frac=0 --env.room_frac=0 --env.fpv_race_frac=1 \
--env.drone_profile=1 --env.ctbr_max_thrust=2.8 --env.dr=0.10 \
--env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 \
--env.thrust_scale_min=0.88 --env.thrust_scale_max=1.07 --env.thrust_drift=0.05 \
--env.thrust_curve_min=0.90 --env.thrust_curve_max=1.12 --env.rate_gain_dr=0.15 --env.rate_scale_dr=0.05 \
--env.cmd_lag_max=0.015 --env.ext_force_dr=0.05 --env.com_offset_max=0.0015 \
--env.alpha_omega=0.002 --env.alpha_action=0.005 \
--train.ent_coef=0.002 --train.total_timesteps=${FPV_STEPS:-1500000000} --base.checkpoint_interval=200 ${FPV_EXTRA:-}"

FPV_CAM="--env.obs_mode=1 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.015 \
--env.fpv_drop_prob=0.05 --env.fpv_cam_hz=60.0"

for name in "$@"; do
    case "$name" in
        F0_oracle)
            args="$COMMON --env.obs_mode=0 --env.action_mode=1"
            ;;
        F1_fpv_angle)
            args="$COMMON $FPV_CAM --env.action_mode=2 --env.angle_limit_deg=50.0 --env.angle_kp=6.0 --env.fpv_use_att=0"
            ;;
        F2_fpv_acro)
            args="$COMMON $FPV_CAM --env.action_mode=1 --env.fpv_use_att=0"
            ;;
        F3_fpv_acro_att)
            args="$COMMON $FPV_CAM --env.action_mode=1 --env.fpv_use_att=1 --env.obs_noise_att=0.04"
            ;;
        F4_fpv_angle_clean)
            args="$COMMON --env.obs_mode=1 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.0 --env.fpv_drop_prob=0.0 --env.fpv_cam_hz=0.0 --env.obs_latency_min=0 --env.obs_latency_max=0 --env.act_latency_min=0 --env.act_latency_max=0 --env.action_mode=2 --env.angle_limit_deg=50.0 --env.angle_kp=6.0 --env.fpv_use_att=0"
            ;;
        F5_ekf_acro)
            args="$COMMON --env.obs_mode=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.015 --env.fpv_drop_prob=0.05 --env.fpv_cam_hz=60.0 --env.action_mode=1"
            ;;
        F6_ekf_angle)
            args="$COMMON --env.obs_mode=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.015 --env.fpv_drop_prob=0.05 --env.fpv_cam_hz=60.0 --env.action_mode=2 --env.angle_limit_deg=50.0 --env.angle_kp=6.0"
            ;;
        F6_ekf_angle_lowlr)
            args="$COMMON --env.obs_mode=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.015 --env.fpv_drop_prob=0.05 --env.fpv_cam_hz=60.0 --env.action_mode=2 --env.angle_limit_deg=50.0 --env.angle_kp=6.0 --train.learning_rate=0.005 --train.ent_coef=0.0005"
            ;;
        F7_robust_acro)
            # Consensus estimator on a realistic unlabeled gate-outline detector with clutter,
            # fake gates, reflections, corner misses and frame drops (fpv_det_mode=3).
            args="$COMMON --env.obs_mode=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.02 --env.fpv_drop_prob=0.10 --env.fpv_cam_hz=60.0 --env.action_mode=1 --env.fpv_det_mode=3 --env.fpv_corner_drop=0.10 --env.fpv_fp_rate=1.5 --env.fpv_reflect_prob=0.3 --env.fpv_min_gate_size=0.04 --env.fpv_static_clutter=6 --env.fpv_fake_gates=1 --train.learning_rate=0.003"
            ;;
        F5_lr003)
            args="$COMMON --env.obs_mode=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.015 --env.fpv_drop_prob=0.05 --env.fpv_cam_hz=60.0 --env.action_mode=1 --train.learning_rate=0.003"
            ;;
        A_truth*)
            # Ablation on the labeled-corner EKF: A_truth<mask> replaces parts of the
            # estimate with truth in the observation (1 pos, 2 vel, 4 att, 8 rates).
            mask="${name#A_truth}"
            args="$COMMON --env.obs_mode=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.015 --env.fpv_drop_prob=0.05 --env.fpv_cam_hz=60.0 --env.action_mode=1 --train.learning_rate=0.003 --env.fpv_obs_truth=$mask"
            ;;
        F8_s2r_20g)
            # Sim-to-real torture-hardened Day-1 indoor policy (2.0 g cap, ~3.5 m/s):
            # wide quadratic duct drag, OU turbulence gusts, wide thrust/curve/sag DR,
            # EKF gate switching, 16.7 Hz/30 ms CRSF + high-G AHRS bias, +-10 ms lag err.
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.0 --env.dr=0.15 --env.drag2_min=0.0 --env.drag2_max=0.015 --env.gust_std=0.10 --env.thrust_scale_min=0.80 --env.thrust_scale_max=1.15 --env.thrust_drift=0.08 --env.thrust_curve_min=0.80 --env.thrust_curve_max=1.25 --env.rate_gain_dr=0.25 --env.rate_scale_dr=0.08 --env.cmd_lag_max=0.020 --env.ext_force_dr=0.08 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_obs_lag_err=1 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.018 --env.fpv_drop_prob=0.08 --env.fpv_cam_hz=60.0 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --env.fpv_crsf_div=6 --env.fpv_crsf_delay=3 --env.fpv_crsf_acc_bias=0.5 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015"
            ;;
        F8_s2r_25g)
            # Same torture-hardened sim-to-real recipe at 2.5 g cap (~4.5 m/s faster racer).
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.5 --env.dr=0.15 --env.drag2_min=0.0 --env.drag2_max=0.015 --env.gust_std=0.10 --env.thrust_scale_min=0.80 --env.thrust_scale_max=1.15 --env.thrust_drift=0.08 --env.thrust_curve_min=0.80 --env.thrust_curve_max=1.25 --env.rate_gain_dr=0.25 --env.rate_scale_dr=0.08 --env.cmd_lag_max=0.020 --env.ext_force_dr=0.08 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_obs_lag_err=1 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.018 --env.fpv_drop_prob=0.08 --env.fpv_cam_hz=60.0 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --env.fpv_crsf_div=6 --env.fpv_crsf_delay=3 --env.fpv_crsf_acc_bias=0.5 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015"
            ;;
        F10_sysid)
            # Blind Sys-ID + bullseye gate margin (fpv_drone_radius=0.095 -> +-25.5 cm target):
            # crisp F_s3-style signal + realistic 65mm quadratic drag band + mild gusts + EKF gate switch.
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.12 --env.drag2_min=0.001 --env.drag2_max=0.008 --env.gust_std=0.06 --env.fpv_drone_radius=0.095 --env.thrust_scale_min=0.85 --env.thrust_scale_max=1.12 --env.thrust_drift=0.06 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.015 --env.fpv_drop_prob=0.05 --env.fpv_cam_hz=60.0 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015"
            ;;
        F11_bullseye_3ms)
            # Hardware-first bullseye policy: dead-center gate reward (center_weight=0.65),
            # controlled ~3.0 m/s cruise speed (vel_cap=3.0, 2.2g cap), tight +-25.5cm clearance,
            # EKF gate switching, generic 65mm DR (zero MuJoCo-specific physics!).
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.2 --env.dr=0.12 --env.drag2_min=0.001 --env.drag2_max=0.007 --env.gust_std=0.05 --env.fpv_drone_radius=0.095 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=3.0 --env.thrust_scale_min=0.85 --env.thrust_scale_max=1.12 --env.thrust_drift=0.06 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.015 --env.fpv_drop_prob=0.05 --env.fpv_cam_hz=60.0 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015"
            ;;
        F12_esekf_fast)
            # Full-send ACRO (~4.5 m/s) trained directly on the exact 16-state Quaternion ES-EKF
            # (zero train/deploy estimator mismatch!), bullseye centering (0.65), +-26cm margin,
            # generic 65mm drag/gust DR, mount/map/CRSF noise, and EKF gate switching.
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.12 --env.drag2_min=0.001 --env.drag2_max=0.007 --env.gust_std=0.06 --env.fpv_drone_radius=0.090 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=4.6 --env.thrust_scale_min=0.85 --env.thrust_scale_max=1.12 --env.thrust_drift=0.06 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.020 --env.fpv_drop_prob=0.06 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.02 --env.fpv_map_ang_err=1.5 --env.fpv_mount_err=1.5 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015"
            ;;
        F12_esekf_3ms)
            # Crisp 3.2 m/s ACRO trained directly on the exact 16-state Quaternion ES-EKF.
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.3 --env.dr=0.12 --env.drag2_min=0.001 --env.drag2_max=0.007 --env.gust_std=0.06 --env.fpv_drone_radius=0.095 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=3.2 --env.thrust_scale_min=0.85 --env.thrust_scale_max=1.12 --env.thrust_drift=0.06 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.020 --env.fpv_drop_prob=0.06 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.02 --env.fpv_map_ang_err=1.5 --env.fpv_mount_err=1.5 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015"
            ;;
        *)
            echo "unknown config $name" >&2
            exit 1
            ;;
    esac
    args="$args ${FPV_EXTRA_LATE:-}"  # overrides applied after the config's own args
    if [ -n "${FPV_PRINT_ARGS:-}" ]; then echo "$args"; continue; fi
    echo "== $name: $args"
    # shellcheck disable=SC2086
    tag="$name${FPV_TAG:-}"
    ./puffer_drone train $args > "logs_fpv/$tag.log" 2>&1
    ls -td checkpoints/drone/*/ | head -1 > "logs_fpv/$tag.ckpt"
    echo "   done, checkpoints in $(cat "logs_fpv/$tag.ckpt")"
done
