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
        F13_diverse_fast)
            # Diverse indoor track master (ovals + 3D Figure-8 S-turns + L-hairpins + chicanes),
            # realistic floor-standing & chair/table gate heights (0.43..1.45 m), 30s endurance
            # horizon, 14% 1S battery sag drift, bullseye centering, exact 16-state ES-EKF!
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.12 --env.drag2_min=0.001 --env.drag2_max=0.007 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_horizon=3000 --env.fpv_drone_radius=0.090 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=4.5 --env.thrust_scale_min=0.84 --env.thrust_scale_max=1.12 --env.thrust_drift=0.14 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.020 --env.fpv_drop_prob=0.06 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.02 --env.fpv_map_ang_err=1.5 --env.fpv_mount_err=1.5 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015"
            ;;
        F13_diverse_3ms)
            # Endurance 3.2 m/s ACRO diverse-track + floor-standing specialist (30s horizon, 14% sag).
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.3 --env.dr=0.12 --env.drag2_min=0.001 --env.drag2_max=0.007 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_horizon=3000 --env.fpv_drone_radius=0.095 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=3.2 --env.thrust_scale_min=0.84 --env.thrust_scale_max=1.12 --env.thrust_drift=0.14 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.020 --env.fpv_drop_prob=0.06 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.02 --env.fpv_map_ang_err=1.5 --env.fpv_mount_err=1.5 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015"
            ;;
        F14_endurance_pro)
            # Flagship multi-track endurance ACRO racer: 6 procedural topologies (oval, 3D Figure-8,
            # L-hairpin, vertical chicane, 100% floor-standing W-slalom, random arbitrary polygons),
            # 35s horizon, 16% 1S sag, high crash penalty (22) + gamma=0.995 (2s lookahead) +
            # tight bullseye ring (drone_radius=0.110) + 12% cam drops!
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.12 --env.drag2_min=0.001 --env.drag2_max=0.008 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_horizon=3500 --env.room_crash_penalty=22.0 --env.fpv_drone_radius=0.110 --env.fpv_center_weight=0.75 --env.fpv_vel_cap=3.8 --env.thrust_scale_min=0.82 --env.thrust_scale_max=1.14 --env.thrust_drift=0.16 --env.thrust_curve_min=0.84 --env.thrust_curve_max=1.22 --env.rate_gain_dr=0.22 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.025 --env.fpv_drop_prob=0.12 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.025 --env.fpv_map_ang_err=1.8 --env.fpv_mount_err=1.8 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.gamma=0.995 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015 --train.total_timesteps=${FPV_STEPS:-2500000000}"
            ;;
        F14_robust_diverse)
            # Same 6-topology 35s endurance recipe trained directly under unlabeled RANSAC + clutter + reflections!
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.12 --env.drag2_min=0.001 --env.drag2_max=0.008 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_horizon=3500 --env.room_crash_penalty=22.0 --env.fpv_drone_radius=0.105 --env.fpv_center_weight=0.75 --env.fpv_vel_cap=3.8 --env.thrust_scale_min=0.82 --env.thrust_scale_max=1.14 --env.thrust_drift=0.16 --env.thrust_curve_min=0.84 --env.thrust_curve_max=1.22 --env.rate_gain_dr=0.22 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.022 --env.fpv_drop_prob=0.10 --env.fpv_cam_hz=60.0 --env.fpv_det_mode=3 --env.fpv_corner_drop=0.10 --env.fpv_fp_rate=1.2 --env.fpv_reflect_prob=0.25 --env.fpv_min_gate_size=0.04 --env.fpv_static_clutter=4 --env.fpv_fake_gates=1 --env.fpv_map_pos_err=0.025 --env.fpv_map_ang_err=1.8 --env.fpv_mount_err=1.8 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.gamma=0.995 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015 --train.total_timesteps=${FPV_STEPS:-2000000000}"
            ;;
        F15_obs_aware)
            # 29-D Static-Obstacle-Aware Multi-Track Endurance ACRO Racer:
            # 6-direction body-frame SDF proximity (prox_fwd/bwd/lft/rgt/up/dn) computed from EKF pose +
            # static room map (sofas, coffee tables, tall pillars, overhanging tabletops, floor/ceiling/walls)!
            # Sweet-spot PPO (crash_penalty=14, gamma=0.993, drone_radius=0.100, vel_cap=3.8, 30s horizon, 14% sag).
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.12 --env.drag2_min=0.001 --env.drag2_max=0.008 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_obstacles=1 --env.fpv_horizon=3000 --env.room_crash_penalty=14.0 --env.fpv_drone_radius=0.100 --env.fpv_center_weight=0.70 --env.fpv_vel_cap=3.8 --env.thrust_scale_min=0.84 --env.thrust_scale_max=1.12 --env.thrust_drift=0.14 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.022 --env.fpv_drop_prob=0.08 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.025 --env.fpv_map_ang_err=1.6 --env.fpv_mount_err=1.6 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.gamma=0.993 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015 --train.total_timesteps=${FPV_STEPS:-2000000000}"
            ;;
        F16_sdf_master)
            # Flagship 29-D Obstacle-Aware Multi-Track ACRO Racer:
            # Combines F13's proven fast-converging PPO dynamics (gamma=0.99, crash=10, lr=0.002, drone_r=0.092)
            # with smooth 28cm repulsive obstacle-margin gradients + 5 diverse topologies + sofas/pillars/under-tabletops!
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.12 --env.drag2_min=0.001 --env.drag2_max=0.007 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_obstacles=1 --env.fpv_horizon=3000 --env.room_crash_penalty=10.0 --env.fpv_drone_radius=0.092 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=3.8 --env.thrust_scale_min=0.84 --env.thrust_scale_max=1.12 --env.thrust_drift=0.14 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.020 --env.fpv_drop_prob=0.06 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.02 --env.fpv_map_ang_err=1.5 --env.fpv_mount_err=1.5 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0020 --train.total_timesteps=${FPV_STEPS:-2500000000}"
            ;;
        F17_sdf_clean)
            # Refined 29-D Obstacle-Aware Multi-Track ACRO Racer:
            # Realistic living-room scale (r_lo=0.65), 2..4 well-spaced sofas/pillars/overhanging tabletops,
            # gentle 0.025 repulsive margin gradient, F13's proven lr=0.0015 / vel_cap=4.0 ACRO schedule!
            args="$COMMON --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.12 --env.drag2_min=0.001 --env.drag2_max=0.007 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_obstacles=1 --env.fpv_horizon=3000 --env.room_crash_penalty=10.0 --env.fpv_drone_radius=0.092 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=4.0 --env.thrust_scale_min=0.84 --env.thrust_scale_max=1.12 --env.thrust_drift=0.14 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.020 --env.fpv_drop_prob=0.06 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.02 --env.fpv_map_ang_err=1.5 --env.fpv_mount_err=1.5 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015 --train.total_timesteps=${FPV_STEPS:-2500000000}"
            ;;
        F18_s2r_real)
            # Honest Hardware-Ready Sim-to-Real 65mm Whoop Policy:
            # - PROFILE_WHOOP65 (25g, 32.5mm arm) + 18% mass/inertia DR
            # - Stock Betaflight 10 Hz / 50 ms CRSF + high-G AHRS bias (fpv_crsf_div=10, delay=5, bias=0.5)
            # - Real USB capture latency bracket 40-80 ms + +-10 ms lag error
            # - Full unlabeled RANSAC vision + clutter + floor reflections + fake gates (fpv_det_mode=3)
            # - 29-D Static Room-Obstacle SDF + 5 diverse floor-standing topologies + 30s endurance + 14% sag
            args="$COMMON --env.drone_profile=2 --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.18 --env.drag2_min=0.001 --env.drag2_max=0.008 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_obstacles=1 --env.fpv_horizon=3000 --env.room_crash_penalty=10.0 --env.fpv_drone_radius=0.095 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=3.8 --env.thrust_scale_min=0.82 --env.thrust_scale_max=1.14 --env.thrust_drift=0.14 --env.thrust_curve_min=0.84 --env.thrust_curve_max=1.22 --env.rate_gain_dr=0.22 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=4 --env.obs_latency_max=8 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_obs_lag_err=1 --env.fpv_crsf_div=10 --env.fpv_crsf_delay=5 --env.fpv_crsf_acc_bias=0.5 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.022 --env.fpv_drop_prob=0.08 --env.fpv_cam_hz=60.0 --env.fpv_det_mode=3 --env.fpv_corner_drop=0.10 --env.fpv_fp_rate=1.2 --env.fpv_reflect_prob=0.25 --env.fpv_min_gate_size=0.04 --env.fpv_static_clutter=4 --env.fpv_fake_gates=1 --env.fpv_map_pos_err=0.025 --env.fpv_map_ang_err=1.8 --env.fpv_mount_err=1.8 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015 --train.total_timesteps=${FPV_STEPS:-2500000000}"
            ;;
        F18_s2r_day1)
            # Fast-converging Day-1 Real-Hardware 65mm Air65 Policy:
            # - PROFILE_WHOOP65 (25g, 32.5mm arm) + 18% DR (covers 21-30g!)
            # - Stock Betaflight 10 Hz / 50 ms CRSF + high-G AHRS bias (0.5)
            # - Real USB analog capture latency 40-80 ms + +-10 ms lag error + 12% cam drops + 0.025 noise
            # - Crisp Day-1 indoor speed cap (3.2 m/s) + 29-D SDF obstacles + 5 diverse floor tracks + 30s/14% sag
            args="$COMMON --env.drone_profile=2 --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.18 --env.drag2_min=0.001 --env.drag2_max=0.008 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_obstacles=1 --env.fpv_horizon=3000 --env.room_crash_penalty=10.0 --env.fpv_drone_radius=0.095 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=3.2 --env.thrust_scale_min=0.82 --env.thrust_scale_max=1.14 --env.thrust_drift=0.14 --env.thrust_curve_min=0.84 --env.thrust_curve_max=1.22 --env.rate_gain_dr=0.22 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=4 --env.obs_latency_max=8 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_obs_lag_err=1 --env.fpv_crsf_div=10 --env.fpv_crsf_delay=5 --env.fpv_crsf_acc_bias=0.5 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.025 --env.fpv_drop_prob=0.12 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.025 --env.fpv_map_ang_err=1.8 --env.fpv_mount_err=1.8 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015 --train.total_timesteps=${FPV_STEPS:-2500000000}"
            ;;
        M1_mobula8_day1)
            # Mobula8 V3 (85mm 2S, 72g AUW, +-18% DR covering 59-85g incl. Stage-2 Luckfox payload!)
            # Crisp forgiving Day-1 indoor policy (vel_cap=2.8 m/s, extra 5cm bullseye margin, 29-D SDF, 5 floor tracks).
            args="$COMMON --env.drone_profile=3 --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.18 --env.drag2_min=0.001 --env.drag2_max=0.008 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_obstacles=1 --env.fpv_horizon=3000 --env.room_crash_penalty=10.0 --env.fpv_drone_radius=0.100 --env.fpv_center_weight=0.70 --env.fpv_vel_cap=2.8 --env.thrust_scale_min=0.84 --env.thrust_scale_max=1.14 --env.thrust_drift=0.14 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=6 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_crsf_div=6 --env.fpv_crsf_delay=3 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.020 --env.fpv_drop_prob=0.06 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.02 --env.fpv_map_ang_err=1.5 --env.fpv_mount_err=1.5 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015 --train.total_timesteps=${FPV_STEPS:-2000000000}"
            ;;
        M2_mobula8_race)
            # Mobula8 V3 (85mm 2S, 72g AUW) Full-Send Indoor ACRO Racer (vel_cap=4.0 m/s, 29-D SDF, 5 floor tracks).
            args="$COMMON --env.drone_profile=3 --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.18 --env.drag2_min=0.001 --env.drag2_max=0.008 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_obstacles=1 --env.fpv_horizon=3000 --env.room_crash_penalty=10.0 --env.fpv_drone_radius=0.095 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=4.0 --env.thrust_scale_min=0.84 --env.thrust_scale_max=1.14 --env.thrust_drift=0.14 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=6 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_crsf_div=6 --env.fpv_crsf_delay=3 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.020 --env.fpv_drop_prob=0.06 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.02 --env.fpv_map_ang_err=1.5 --env.fpv_mount_err=1.5 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015 --train.total_timesteps=${FPV_STEPS:-2000000000}"
            ;;
        M3_mobula8_toss)
            # Mega-Demo Phase 1: Mobula8 V3 (72g 2S) + 35% Upside-Down Spinning Mid-Air Hand-Toss Launch!
            # Same 29-D SDF obstacles + 5 diverse floor tracks + 30s endurance; learns <0.25s tumble recovery
            # straight into 3.8 m/s ACRO laps (also massively boosts mid-air bump/propwash recovery!).
            args="$COMMON --env.drone_profile=3 --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.18 --env.drag2_min=0.001 --env.drag2_max=0.008 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_obstacles=1 --env.fpv_toss_prob=0.35 --env.fpv_horizon=3000 --env.room_crash_penalty=10.0 --env.fpv_drone_radius=0.095 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=3.8 --env.thrust_scale_min=0.84 --env.thrust_scale_max=1.14 --env.thrust_drift=0.14 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.020 --env.fpv_drop_prob=0.06 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.02 --env.fpv_map_ang_err=1.5 --env.fpv_mount_err=1.5 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015 --train.total_timesteps=${FPV_STEPS:-2500000000}"
            ;;
        M4_acrobat_v3)
            # Mega-Demo Phase 2 v3 (30-D obs: +1 map-derived gate slot_narrow warning 3m ahead!):
            # 24cm Knife-Edge Vertical Slots (r_disc=22.4cm flat vs 5.6cm knife-edge -> +-9.5cm EKF margin!)
            # + 52 deg camera-visible Split-S Dive Rings + 29-D SDF sofas/tabletops + 5 diverse floor tracks!
            args="$COMMON --env.drone_profile=3 --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.8 --env.dr=0.14 --env.drag2_min=0.001 --env.drag2_max=0.007 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_obstacles=1 --env.fpv_acrobat=1 --env.fpv_toss_prob=0.0 --env.fpv_horizon=3000 --env.room_crash_penalty=10.0 --env.fpv_drone_radius=0.095 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=3.8 --env.thrust_scale_min=0.84 --env.thrust_scale_max=1.14 --env.thrust_drift=0.14 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.020 --env.fpv_drop_prob=0.06 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.02 --env.fpv_map_ang_err=1.5 --env.fpv_mount_err=1.5 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015 --train.total_timesteps=${FPV_STEPS:-3000000000}"
            ;;
        M5_mobula8_moving_hoop_v2)
            # Mega-Demo Phase 3 v2 (33-D obs + Round-3 hardened moving-hoop C tracker + realistic human hoop speed!):
            # Smooth +-0.58m sideways & +-0.26m vertical motion (0.20-0.38 Hz, ~0.6-1.35 m/s),
            # obstacle-cleared sweep, instant re-acquisition snap, zero drone-EKF poisoning!
            args="$COMMON --env.drone_profile=3 --env.obs_mode=2 --env.action_mode=1 --env.ctbr_max_thrust=2.6 --env.dr=0.16 --env.drag2_min=0.001 --env.drag2_max=0.008 --env.gust_std=0.06 --env.fpv_track_diverse=1 --env.fpv_obstacles=1 --env.fpv_moving_hoop=1 --env.fpv_horizon=3000 --env.room_crash_penalty=10.0 --env.fpv_drone_radius=0.095 --env.fpv_center_weight=0.65 --env.fpv_vel_cap=3.8 --env.thrust_scale_min=0.84 --env.thrust_scale_max=1.14 --env.thrust_drift=0.14 --env.thrust_curve_min=0.85 --env.thrust_curve_max=1.20 --env.rate_gain_dr=0.20 --env.rate_scale_dr=0.06 --env.cmd_lag_max=0.018 --env.ext_force_dr=0.06 --env.com_offset_max=0.002 --env.obs_latency_min=3 --env.obs_latency_max=5 --env.act_latency_min=1 --env.act_latency_max=2 --env.fpv_cam_pitch=20.0 --env.fpv_corner_noise=0.020 --env.fpv_drop_prob=0.06 --env.fpv_cam_hz=60.0 --env.fpv_map_pos_err=0.02 --env.fpv_map_ang_err=1.5 --env.fpv_mount_err=1.5 --env.fpv_spawn_mode=1 --env.fpv_ekf_gate_switch=1 --train.logstd_min=-1.6 --train.logstd_max=0.0 --train.learning_rate=0.0015 --train.total_timesteps=${FPV_STEPS:-2500000000}"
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
