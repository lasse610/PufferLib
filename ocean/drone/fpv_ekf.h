#pragma once

// 16-state Error-State Quaternion Visual-Inertial EKF (ES-EKF) for onboard FPV gate racing.
//
// Error state dx[16]:
//   0..2  : dp[3]      world position error (m)
//   3..5  : dv[3]      world velocity error (m/s)
//   6..8  : dtheta[3]  body-frame 3D attitude error (rad), R_true = R_nom * (I + [dtheta]_x)
//   9     : dyaw_bias  CRSF gyro yaw drift offset (rad)
//   10    : dthr       multiplicative thrust scale (battery sag / thrust mismatch)
//   11..13: dmount[3]  camera mount misalignment [yaw_z, pitch_y, roll_opt] (rad)
//   14..15: dab_xy[2]  body-frame horizontal residual accel (absorbs drag, gusts, flapping)
//
// Key properties:
// - Full SO(3) quaternion attitude (no Euler singularities or +-86 deg pitch clamps).
// - 60 Hz camera gate corners directly correct Roll, Pitch, Yaw, Pos, Vel, Mount, Thrust,
//   and horizontal aero drag via exact analytic Jacobians + fixed-lag delay compensation.
// - 25 Hz CRSF ATTITUDE telemetry is fused as a proper low-rate Kalman update (not a
//   hardcoded blend), so the 60 Hz camera outvotes high-G accelerometer tilt bias.
// - Identical 16-state filter runs in PufferLib training (~4M SPS) and real deployment.

#include <math.h>
#include <string.h>
#include "dronelib.h"

#define EKF_DIM 16
#define EKF_MAX_GATES 8
#define EKF_MAX_VIS_GATES 3
#define EKF_MAX_QUADS 12
#define EKF_TAN_HFOV2 1.7320508f  // 120 deg HFOV
#define EKF_TAN_VFOV2 1.0913085f  // 95 deg VFOV (4:3 analog)

#ifndef EKF_MOUNT_CAL
#define EKF_MOUNT_CAL 1
#endif
#ifndef EKF_ACC_BIAS
#define EKF_ACC_BIAS 1
#endif
#ifndef EKF_SHADOW_THRUST
#define EKF_SHADOW_THRUST 1
#endif

#define EKF_THR_SIGMA0   0.06f
#define EKF_MOUNT_SIGMA0 0.035f  // ~2 deg mount tolerance
#define EKF_AB_SIGMA0    0.8f    // m/s^2 body horizontal accel bias prior
#define EKF_AB_TAU       2.0f    // s, gentle OU decay for horizontal accel bias
#define EKF_Q_VEL        0.09f   // m/s per 10 ms tick
#ifndef EKF_CAM_RP
#define EKF_CAM_RP 1
#endif
#ifndef EKF_Q_ATT
#define EKF_Q_ATT        0.014f  // rad per 10 ms tick (~0.8 deg open-loop rate integration)
#endif
#define EKF_Q_YAWB       0.002f
#define EKF_Q_THR        0.0012f
#define EKF_Q_MOUNT      0.000015f
#define EKF_Q_AB         0.08f   // m/s^2 per 10 ms tick (~0.8 m/s^2 per sqrt(s))
#define EKF_CAM_R_STD    0.055f  // normalized pixel measurement std (matches real detector + 3cm map noise)
#ifndef EKF_CRSF_R_STD
#define EKF_CRSF_R_STD   0.035f  // rad (~2.0 deg): physical CRSF spec, Huber-reweighted under high-G bias
#endif
#define EKF_DPOS_CLAMP   0.40f

typedef struct {
    int count;
    int gate_id[EKF_MAX_VIS_GATES];
    float uv[EKF_MAX_VIS_GATES][8];
    int nquads;
    float quad[EKF_MAX_QUADS][8];
    int qvalid[EKF_MAX_QUADS][4];
    int quad_color[EKF_MAX_QUADS];
    int quad_truth[EKF_MAX_QUADS]; // diagnostics only; never read by filter
    int has_frame;
} EkfCamFrame;

typedef struct {
    double pts, true_pts, assigned, correct, wrong_gate, clutter, ambiguous, wrong_corner;
} EkfAssocStats;

typedef struct {
    // Nominal state
    Vec3 pos;
    Vec3 vel;
    Quat quat;              // body -> world unit quaternion
    float yaw_bias;         // CRSF gyro yaw drift offset
    float thrust_scale;     // multiplicative thrust ratio
    float mount[3];         // camera mount [yaw_z, pitch_y, roll_opt]
    float ab_xy[2];         // body-frame horizontal residual accel (m/s^2)
    float P[EKF_DIM][EKF_DIM];

    // Fixed-lag history ring (for 30-50 ms delayed camera and 20-40 ms delayed CRSF)
    Vec3 pos_hist[DRONE_HIST];
    Quat quat_hist[DRONE_HIST];
    float yawb_hist[DRONE_HIST];
    float mount_hist[DRONE_HIST][3];

    // Nominal command/actuator prediction
    float omega_est[3];
    float sh_rpm[4];
    float sh_ix, sh_iy, sh_iz, sh_pwx, sh_pwy, sh_pwz;
    float sh_fnom;
    float cmd_model[4];

    // Delayed sensor rings (used inside PufferLib sim; deploy wrapper pushes externally)
    float crsf_ring[DRONE_HIST][3];
    int crsf_valid[DRONE_HIST];
    int crsf_phase;
    int crsf_age;
    float yaw_drift_rate;
    float yaw_drift_acc;
    EkfCamFrame cam_ring[DRONE_HIST];
    int ring_head;
    int blind_steps;
    int lockout_frames;

    // RANSAC temporal confirmation for large jumps
    float cand_dx[16][3];
    int cand_cnt[16], cand_age[16];

    // EKF-triggered gate switching + simulated high-G AHRS bias state
    int ekf_gate_idx;
    int ekf_approached;
    Vec3 ekf_prev_pos;
    Vec3 true_prev_vel;
    Vec3 ahrs_up;

    // Dynamic Moving Hoop tracker (purely vision-driven from unmatched quads; NEVER poisons drone EKF!)
    int dyn_gate_idx;              // -1 = all gates static; >=0 = moving hoop index
    Vec3 dyn_home;                 // nominal center of the moving hoop
    Vec3 dyn_pos;                  // live estimated 3D position of moving hoop (m)
    Vec3 dyn_vel;                  // live estimated 3D velocity of moving hoop (m/s)
    Vec3 dyn_pos_hist[DRONE_HIST]; // fixed-lag history of dyn_pos for obs_lag compensation
    int dyn_age;                   // ticks since last moving-hoop detection
} FpvEkf;

// Thread-local CRSF stress overrides (defaults: 25 Hz, 20 ms delay, no high-G bias).
static __thread int g_crsf_div = 4;
static __thread int g_crsf_delay = 2;
static __thread float g_crsf_acc_bias = 0.0f;

static inline float ekf_wrap_pi(float a) {
    while (a > (float)M_PI) a -= 2.0f * (float)M_PI;
    while (a < -(float)M_PI) a += 2.0f * (float)M_PI;
    return a;
}

static inline Quat ekf_quat_norm(Quat q) {
    float n = sqrtf(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (n < 1e-8f) return (Quat){1.0f, 0.0f, 0.0f, 0.0f};
    float inv = 1.0f / n;
    return (Quat){q.w * inv, q.x * inv, q.y * inv, q.z * inv};
}

// Exponential map: rotation vector dtheta (rad) -> unit quaternion exp(0.5 * dtheta).
static inline Quat ekf_quat_exp(float dx, float dy, float dz) {
    float th2 = dx * dx + dy * dy + dz * dz;
    if (th2 < 1e-8f) {
        return ekf_quat_norm((Quat){1.0f, 0.5f * dx, 0.5f * dy, 0.5f * dz});
    }
    float th = sqrtf(th2);
    float half = 0.5f * th;
    float s = sinf(half) / th;
    return (Quat){cosf(half), dx * s, dy * s, dz * s};
}

static inline void ekf_quat_to_R(Quat q, float R[9]) {
    float w = q.w, x = q.x, y = q.y, z = q.z;
    R[0] = 1.0f - 2.0f * (y * y + z * z);
    R[1] = 2.0f * (x * y - w * z);
    R[2] = 2.0f * (x * z + w * y);
    R[3] = 2.0f * (x * y + w * z);
    R[4] = 1.0f - 2.0f * (x * x + z * z);
    R[5] = 2.0f * (y * z - w * x);
    R[6] = 2.0f * (x * z - w * y);
    R[7] = 2.0f * (y * z + w * x);
    R[8] = 1.0f - 2.0f * (x * x + y * y);
}

static inline void ekf_quat_to_rpy(Quat q, float* roll, float* pitch, float* yaw) {
    float r00 = 1.0f - 2.0f * (q.y * q.y + q.z * q.z);
    float r10 = 2.0f * (q.x * q.y + q.w * q.z);
    float r20 = 2.0f * (q.x * q.z - q.w * q.y);
    float r21 = 2.0f * (q.y * q.z + q.w * q.x);
    float r22 = 1.0f - 2.0f * (q.x * q.x + q.y * q.y);
    *pitch = -asinf(clampf(r20, -1.0f, 1.0f));
    *roll = atan2f(r21, r22);
    *yaw = atan2f(r10, r00);
}

static inline Quat ekf_rpy_to_quat(float roll, float pitch, float yaw) {
    float cr = cosf(0.5f * roll), sr = sinf(0.5f * roll);
    float cp = cosf(0.5f * pitch), sp = sinf(0.5f * pitch);
    float cy = cosf(0.5f * yaw), sy = sinf(0.5f * yaw);
    return (Quat){
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    };
}

static inline void ekf_gate_corners(const Target* gate, Vec3 corners[4]) {
    Vec3 rvec = {gate->normal.y, -gate->normal.x, 0.0f};
    float rn = norm3(rvec);
    rvec = rn > 1e-5f ? scalmul3(rvec, 1.0f / rn) : (Vec3){0.0f, -1.0f, 0.0f};
    Vec3 uvec = {
        rvec.y * gate->normal.z - rvec.z * gate->normal.y,
        rvec.z * gate->normal.x - rvec.x * gate->normal.z,
        rvec.x * gate->normal.y - rvec.y * gate->normal.x,
    };
    float un = norm3(uvec);
    uvec = un > 1e-5f ? scalmul3(uvec, 1.0f / un) : (Vec3){0.0f, 0.0f, 1.0f};
    if (gate->roll != 0.0f) {
        float c = cosf(gate->roll), s_ = sinf(gate->roll);
        Vec3 r2 = add3(scalmul3(rvec, c), scalmul3(uvec, s_));
        Vec3 u2 = sub3(scalmul3(uvec, c), scalmul3(rvec, s_));
        rvec = r2; uvec = u2;
    }
    float gr = gate->radius;
    corners[0] = add3(sub3(gate->pos, scalmul3(rvec, gr)), scalmul3(uvec, gr));
    corners[1] = add3(add3(gate->pos, scalmul3(rvec, gr)), scalmul3(uvec, gr));
    corners[2] = sub3(add3(gate->pos, scalmul3(rvec, gr)), scalmul3(uvec, gr));
    corners[3] = sub3(sub3(gate->pos, scalmul3(rvec, gr)), scalmul3(uvec, gr));
}

static inline void ekf_reset_init(FpvEkf* e, Vec3 p0, Vec3 v0, Quat q0, float yaw_bias0) {
    memset(e, 0, sizeof(FpvEkf));
    e->pos = p0;
    e->vel = v0;
    e->quat = ekf_quat_norm(q0);
    e->yaw_bias = yaw_bias0;
    e->thrust_scale = 1.0f;

    float ms2 = EKF_MOUNT_CAL ? EKF_MOUNT_SIGMA0 * EKF_MOUNT_SIGMA0 : 1e-12f;
    float ab2 = EKF_ACC_BIAS ? EKF_AB_SIGMA0 * EKF_AB_SIGMA0 : 1e-12f;
    float diag[EKF_DIM] = {
        0.08f * 0.08f, 0.08f * 0.08f, 0.08f * 0.08f,   // pos
        0.35f * 0.35f, 0.35f * 0.35f, 0.35f * 0.35f,   // vel
        0.08f * 0.08f, 0.08f * 0.08f, 0.12f * 0.12f,   // 3D attitude error (roll, pitch, yaw)
        0.10f * 0.10f,                                 // CRSF yaw_bias
        EKF_THR_SIGMA0 * EKF_THR_SIGMA0,               // thrust_scale
        ms2, ms2, ms2,                                 // camera mount
        ab2, ab2,                                      // body horizontal accel bias
    };
    for (int i = 0; i < EKF_DIM; i++) e->P[i][i] = diag[i];
    for (int m = 0; m < 4; m++) e->sh_rpm[m] = -1.0f;
    e->ekf_prev_pos = p0;
    e->ahrs_up = (Vec3){0.0f, 0.0f, 1.0f};
    for (int h = 0; h < DRONE_HIST; h++) {
        e->pos_hist[h] = e->pos;
        e->quat_hist[h] = e->quat;
        e->yawb_hist[h] = e->yaw_bias;
    }
    e->dyn_gate_idx = -1;
}

static inline void ekf_init_dyn_gate(FpvEkf* e, int dyn_idx, Vec3 home_pos) {
    e->dyn_gate_idx = dyn_idx;
    e->dyn_home = home_pos;
    e->dyn_pos = home_pos;
    e->dyn_vel = (Vec3){0.0f, 0.0f, 0.0f};
    e->dyn_age = 20;  // snap cleanly onto first visual lock!
    for (int h = 0; h < DRONE_HIST; h++) e->dyn_pos_hist[h] = home_pos;
}

static inline void ekf_predict_dyn_gate(FpvEkf* e, float dt) {
    if (e->dyn_gate_idx < 0) return;
    e->dyn_age++;
    e->dyn_pos.x += e->dyn_vel.x * dt;
    e->dyn_pos.y += e->dyn_vel.y * dt;
    e->dyn_pos.z += e->dyn_vel.z * dt;
    // Gentle damping + home-tether clamp so unobserved moving hoop stays bounded near its zone
    float v_dec = expf(-dt / 1.8f);
    e->dyn_vel.x *= v_dec; e->dyn_vel.y *= v_dec; e->dyn_vel.z *= v_dec;
    if (e->dyn_age > 20) {
        float pull = 0.03f;
        e->dyn_pos.x += pull * (e->dyn_home.x - e->dyn_pos.x);
        e->dyn_pos.y += pull * (e->dyn_home.y - e->dyn_pos.y);
        e->dyn_pos.z += pull * (e->dyn_home.z - e->dyn_pos.z);
    }
    Vec3 off = sub3(e->dyn_pos, e->dyn_home);
    float on = norm3(off);
    if (on > 1.35f) {
        float s = 1.35f / on;
        e->dyn_pos = add3(e->dyn_home, scalmul3(off, s));
    }
    e->dyn_pos.z = clampf(e->dyn_pos.z, 0.38f, 2.30f);
    e->dyn_pos_hist[e->ring_head] = e->dyn_pos;
}

static inline void ekf_reset(FpvEkf* e, const State* true_state, unsigned int* rng) {
    Vec3 p0 = {
        true_state->pos.x + 0.05f * rndn(rng),
        true_state->pos.y + 0.05f * rndn(rng),
        true_state->pos.z + 0.05f * rndn(rng),
    };
    Vec3 v0 = {
        true_state->vel.x + 0.10f * rndn(rng),
        true_state->vel.y + 0.10f * rndn(rng),
        true_state->vel.z + 0.10f * rndn(rng),
    };
    Quat dq = ekf_quat_exp(0.03f * rndn(rng), 0.03f * rndn(rng), 0.07f * rndn(rng));
    Quat q0 = ekf_quat_norm(quat_mul(true_state->quat, dq));
    ekf_reset_init(e, p0, v0, q0, 0.0f);
    e->crsf_phase = (int)(rand_r(rng) % 4u);
    e->yaw_drift_rate = rndf(-0.045f, 0.045f, rng);
    e->true_prev_vel = true_state->vel;
    float r, p, y;
    ekf_quat_to_rpy(true_state->quat, &r, &p, &y);
    for (int h = 0; h < DRONE_HIST; h++) {
        e->crsf_ring[h][0] = r; e->crsf_ring[h][1] = p; e->crsf_ring[h][2] = y;
        e->crsf_valid[h] = 0;
    }
}

// Sparse scalar Kalman helpers (16x16)
static inline void ekf_Ph(float P[EKF_DIM][EKF_DIM], const float h[EKF_DIM], float Ph[EKF_DIM]) {
    int nz[EKF_DIM], n = 0;
    for (int j = 0; j < EKF_DIM; j++) if (h[j] != 0.0f) nz[n++] = j;
    for (int i = 0; i < EKF_DIM; i++) {
        float acc = 0.0f;
        for (int a = 0; a < n; a++) acc += P[i][nz[a]] * h[nz[a]];
        Ph[i] = acc;
    }
}

static inline float ekf_hPh(const float h[EKF_DIM], const float Ph[EKF_DIM]) {
    float acc = 0.0f;
    for (int i = 0; i < EKF_DIM; i++) acc += h[i] * Ph[i];
    return acc;
}

static inline void ekf_cov_update(float P[EKF_DIM][EKF_DIM], const float Ph[EKF_DIM], float invS) {
    for (int i = 0; i < EKF_DIM; i++) {
        float ki = Ph[i] * invS;
        if (ki == 0.0f) continue;
        for (int j = i; j < EKF_DIM; j++) {
            float v = P[i][j] - ki * Ph[j];
            P[i][j] = P[j][i] = v;
        }
    }
}

// Inject accumulated error state dx[16] onto nominal state + fixed-lag history shift!
// q_ref is the quaternion at the delayed measurement timestamp so body-frame dtheta at t-L
// is transported cleanly via world-frame rotation dq_w = q_ref * exp(dtheta) * q_ref^-1,
// preserving exact relative gyro rotation between t-L and t during fast ACRO flips/turns!
static inline void ekf_inject_dx(FpvEkf* e, float dx[EKF_DIM], Quat q_ref) {
    for (int i = 0; i < 3; i++) dx[i] = clampf(dx[i], -EKF_DPOS_CLAMP, EKF_DPOS_CLAMP);
    for (int i = 3; i < 6; i++) dx[i] = clampf(dx[i], -1.5f, 1.5f);
    for (int i = 6; i < 9; i++) dx[i] = clampf(dx[i], -0.25f, 0.25f);
    dx[9] = clampf(dx[9], -0.25f, 0.25f);
    dx[10] = clampf(dx[10], -0.15f, 0.15f);
    for (int i = 11; i < 14; i++) dx[i] = clampf(dx[i], -0.015f, 0.015f);
    for (int i = 14; i < 16; i++) dx[i] = clampf(dx[i], -1.0f, 1.0f);

    e->pos.x = clampf(e->pos.x + dx[0], -10.0f, 10.0f);
    e->pos.y = clampf(e->pos.y + dx[1], -10.0f, 10.0f);
    e->pos.z = clampf(e->pos.z + dx[2], -2.0f, 6.0f);
    e->vel.x = clampf(e->vel.x + dx[3], -20.0f, 20.0f);
    e->vel.y = clampf(e->vel.y + dx[4], -20.0f, 20.0f);
    e->vel.z = clampf(e->vel.z + dx[5], -20.0f, 20.0f);

    Quat dq_b = ekf_quat_exp(dx[6], dx[7], dx[8]);
    Quat dq_w = ekf_quat_norm(quat_mul(quat_mul(q_ref, dq_b), quat_inverse(q_ref)));
    e->quat = ekf_quat_norm(quat_mul(dq_w, e->quat));
    e->yaw_bias = ekf_wrap_pi(e->yaw_bias + dx[9]);
    e->thrust_scale = clampf(e->thrust_scale + dx[10], 0.65f, 1.45f);
    for (int k = 0; k < 3; k++) e->mount[k] = clampf(e->mount[k] + dx[11 + k], -0.12f, 0.12f);
    for (int k = 0; k < 2; k++) e->ab_xy[k] = clampf(e->ab_xy[k] + dx[14 + k], -8.0f, 8.0f);

    for (int i = 0; i < EKF_DIM; i++) {
        float floor_v = (i < 11 || (i < 14 && EKF_MOUNT_CAL) || (i >= 14 && EKF_ACC_BIAS)) ? 1e-6f : 1e-12f;
        if (e->P[i][i] < floor_v) e->P[i][i] = floor_v;
        if (e->P[i][i] > 4.0f) e->P[i][i] = 4.0f;
        for (int j = i + 1; j < EKF_DIM; j++) {
            float sym = 0.5f * (e->P[i][j] + e->P[j][i]);
            e->P[i][j] = e->P[j][i] = sym;
        }
    }

    // Fixed-lag history shift so subsequent delayed camera/CRSF updates don't double-count!
    for (int h = 0; h < DRONE_HIST; h++) {
        e->pos_hist[h].x += dx[0];
        e->pos_hist[h].y += dx[1];
        e->pos_hist[h].z += dx[2];
        e->quat_hist[h] = ekf_quat_norm(quat_mul(dq_w, e->quat_hist[h]));
        e->yawb_hist[h] = ekf_wrap_pi(e->yawb_hist[h] + dx[9]);
        for (int k = 0; k < 3; k++) e->mount_hist[h][k] = e->mount[k];
    }
}

// Proper Kalman update from one delayed CRSF ATTITUDE packet (roll, pitch, yaw_raw)
// sampled `crsf_delay` ticks ago. Corrects 3D attitude & gyro yaw_bias cleanly!
static inline void ekf_fuse_crsf(FpvEkf* e, float roll_m, float pitch_m, float yaw_raw_m, int crsf_delay) {
    int cdel = crsf_delay < 0 ? 0 : (crsf_delay >= DRONE_HIST ? DRONE_HIST - 1 : crsf_delay);
    int hidx = (e->ring_head - cdel + DRONE_HIST) % DRONE_HIST;
    Quat q_old = e->quat_hist[hidx];
    float yb_old = e->yawb_hist[hidx];

    float yaw_corr = ekf_wrap_pi(yaw_raw_m - yb_old);
    Quat q_meas = ekf_rpy_to_quat(roll_m, pitch_m, yaw_corr);
    Quat q_err = quat_mul(quat_inverse(q_old), q_meas);
    if (q_err.w < 0.0f) { q_err.w = -q_err.w; q_err.x = -q_err.x; q_err.y = -q_err.y; q_err.z = -q_err.z; }
    // Small-angle exact rotation vector 2 * vec(q_err)
    float r_vec[3] = {2.0f * q_err.x, 2.0f * q_err.y, 2.0f * q_err.z};

    // Measurement model: q_meas = Rz(yaw_raw - yaw_bias_nom) * Ry * Rx = Rz(+dyaw_bias) * q_true =>
    //   q_old^-1 * q_meas = exp(0.5 * (dtheta + R_old^T * e_z * dyaw_bias))
    // where R_old^T * e_z = row 2 of R_old = (R[6], R[7], R[8])!
    float R_old[9];
    ekf_quat_to_R(q_old, R_old);
    float r_var = EKF_CRSF_R_STD * EKF_CRSF_R_STD;

    float dx[EKF_DIM] = {0};
    for (int k = 0; k < 3; k++) {
        // Adjust residual for already-accumulated dx[6..8] and dx[9] in this update
        float res = r_vec[k] - (dx[6 + k] + R_old[6 + k] * dx[9]);
        if (fabsf(res) > 0.8f) continue; // outlier guard
        float h[EKF_DIM] = {0};
        h[6 + k] = 1.0f;
        h[9] = R_old[6 + k];
        float Ph[EKF_DIM];
        ekf_Ph(e->P, h, Ph);
        float hPh = ekf_hPh(h, Ph);
        float S0 = r_var + hPh;
        if (S0 < 1e-8f) continue;
        // Robust Huber reweighting (standard PX4 EKF2): if 60 Hz camera strongly disagrees
        // with a high-G biased CRSF tilt packet, down-weight CRSF instead of corrupting state!
        float nis = (res * res) / S0;
        float r_eff = nis > 3.0f ? r_var * (nis / 3.0f) : r_var;
        float S = r_eff + hPh;
        float invS = 1.0f / S;
        // Observability decoupling (standard PX4 EKF2): CRSF orientation updates attitude &
        // yaw_bias ONLY — never shoves pos/vel/mount/ab via transient gyro-lag cross-covariance!
        for (int i = 6; i < 10; i++) dx[i] += Ph[i] * invS * res;
        float K[EKF_DIM] = {0};
        for (int i = 6; i < 10; i++) K[i] = Ph[i] * invS;
        // Joseph-safe decoupled covariance update: P <- P - K*h^T*P - P*h*K^T + K*S*K^T
        for (int i = 0; i < EKF_DIM; i++) {
            for (int j = i; j < EKF_DIM; j++) {
                float v = e->P[i][j] - K[i] * Ph[j] - Ph[i] * K[j] + K[i] * K[j] * S;
                e->P[i][j] = e->P[j][i] = v;
            }
        }
    }
    ekf_inject_dx(e, dx, q_old);
    e->crsf_age = 0;
}

// Predict 1 step (10 ms) on the SO(3) quaternion manifold with exact error-state F Jacobian!
static inline void ekf_predict(FpvEkf* e, const DroneProfile* prof, float ctbr_max_thrust,
        int action_mode, float max_rate, float angle_limit_rad, float angle_kp,
        const float cmd[4], const State* true_state, int step_idx, unsigned int* rng,
        const CtbrConfig* ccfg_nom) {
    const float dt = ACTION_DT;
    int head = e->ring_head;

    // 1. In PufferLib sim (g_crsf_div > 0), sample simulated CRSF ATTITUDE telemetry
    if (g_crsf_div > 0 && true_state != NULL) {
        if (g_crsf_acc_bias > 0.0f) {
            Vec3 aw = scalmul3(sub3(true_state->vel, e->true_prev_vel), 1.0f / dt);
            Vec3 fw = (Vec3){aw.x, aw.y, aw.z + BASE_GRAVITY};
            float fn = norm3(fw);
            if (fn > 1.0f) {
                Vec3 u_acc = scalmul3(fw, 1.0f / fn);
                float k = clampf(g_crsf_acc_bias * (dt / 2.5f), 0.0f, 0.25f);
                e->ahrs_up.x += k * (u_acc.x - e->ahrs_up.x);
                e->ahrs_up.y += k * (u_acc.y - e->ahrs_up.y);
                e->ahrs_up.z += k * (u_acc.z - e->ahrs_up.z);
                float an = norm3(e->ahrs_up);
                if (an > 1e-4f) e->ahrs_up = scalmul3(e->ahrs_up, 1.0f / an);
            }
        }
        e->true_prev_vel = true_state->vel;
        e->yaw_drift_acc += e->yaw_drift_rate * dt;
        if (((step_idx + e->crsf_phase) % g_crsf_div) == 0) {
            float r, p, y;
            ekf_quat_to_rpy(true_state->quat, &r, &p, &y);
            if (g_crsf_acc_bias > 0.0f) {
                Vec3 ub = quat_rotate(quat_inverse(true_state->quat), e->ahrs_up);
                p = -asinf(clampf(ub.x, -1.0f, 1.0f));
                r = atan2f(ub.y, ub.z);
            }
            e->crsf_ring[head][0] = r + 0.026f * rndn(rng);
            e->crsf_ring[head][1] = p + 0.026f * rndn(rng);
            e->crsf_ring[head][2] = ekf_wrap_pi(y + e->yaw_drift_acc + 0.015f * rndn(rng));
            e->crsf_valid[head] = 1;
        } else {
            e->crsf_valid[head] = 0;
        }
    }

    // 2. Nominal shadow actuator (rate loop + mixer + motor lag) -> f_nom & omega_est
    float wx_cmd, wy_cmd, wz_cmd = cmd[3] * max_rate;
    if (action_mode == 2) {
        float r_, p_, y_;
        ekf_quat_to_rpy(e->quat, &r_, &p_, &y_);
        wx_cmd = clampf(angle_kp * (cmd[1] * angle_limit_rad - r_), -max_rate, max_rate);
        wy_cmd = clampf(angle_kp * (cmd[2] * angle_limit_rad - p_), -max_rate, max_rate);
    } else {
        wx_cmd = cmd[1] * max_rate;
        wy_cmd = cmd[2] * max_rate;
    }

    float f_nom = -1.0f;
    if (EKF_SHADOW_THRUST && ccfg_nom != NULL && action_mode != 0) {
        if (e->sh_rpm[0] < 0.0f) {
            float hover = sqrtf(prof->mass * BASE_GRAVITY / (4.0f * ccfg_nom->k_thrust));
            for (int m = 0; m < 4; m++) e->sh_rpm[m] = hover;
            e->sh_ix = e->sh_iy = e->sh_iz = 0.0f;
            e->sh_pwx = e->omega_est[0]; e->sh_pwy = e->omega_est[1]; e->sh_pwz = e->omega_est[2];
        }
        float a[4] = {cmd[0], wx_cmd / max_rate, wy_cmd / max_rate, wz_cmd / max_rate};
        float tsum = 0.0f;
        float inv_tau = 1.0f / fmaxf(prof->k_mot, 1e-4f);
        for (int sub = 0; sub < ACTION_SUBSTEPS; sub++) {
            float tgt[4];
            ctbr_motor_rpms(ccfg_nom, a, e->omega_est[0], e->omega_est[1], e->omega_est[2],
                &e->sh_ix, &e->sh_iy, &e->sh_iz, &e->sh_pwx, &e->sh_pwy, &e->sh_pwz, tgt);
            float th = 0.0f;
            for (int m = 0; m < 4; m++) {
                e->sh_rpm[m] += (tgt[m] - e->sh_rpm[m]) * fminf(1.0f, DT * inv_tau);
                th += ccfg_nom->k_thrust * e->sh_rpm[m] * e->sh_rpm[m];
            }
            tsum += th;
        }
        f_nom = (tsum / (float)ACTION_SUBSTEPS) / prof->mass;
    }
    if (f_nom < 0.0f) {
        float t_hover = prof->mass * BASE_GRAVITY;
        float t_max = 4.0f * prof->k_thrust * prof->max_rpm * prof->max_rpm;
        if (ctbr_max_thrust > 0.0f && ctbr_max_thrust * t_hover < t_max) t_max = ctbr_max_thrust * t_hover;
        float thr = cmd[0] >= 0.0f ? t_hover + cmd[0] * (t_max - t_hover) : t_hover * (1.0f + cmd[0]);
        f_nom = thr / prof->mass;
    }
    e->sh_fnom = f_nom;

    const float alpha_w = 0.28f;
    e->omega_est[0] += alpha_w * (wx_cmd - e->omega_est[0]);
    e->omega_est[1] += alpha_w * (wy_cmd - e->omega_est[1]);
    e->omega_est[2] += alpha_w * (wz_cmd - e->omega_est[2]);

    // 3. Nominal state propagation on SO(3) + R^3 (midpoint attitude -> zero 10 ms thrust phase lag!)
    Quat dq_half = ekf_quat_exp(0.5f * e->omega_est[0] * dt, 0.5f * e->omega_est[1] * dt, 0.5f * e->omega_est[2] * dt);
    Quat q_mid = ekf_quat_norm(quat_mul(e->quat, dq_half));
    float R[9];
    ekf_quat_to_R(q_mid, R);
    float abx = EKF_ACC_BIAS ? e->ab_xy[0] : 0.0f;
    float aby = EKF_ACC_BIAS ? e->ab_xy[1] : 0.0f;
    float abz = f_nom * e->thrust_scale;

    float drag_k = prof->b_drag / prof->mass;
    float ax = R[0] * abx + R[1] * aby + R[2] * abz - drag_k * e->vel.x;
    float ay = R[3] * abx + R[4] * aby + R[5] * abz - drag_k * e->vel.y;
    float az = R[6] * abx + R[7] * aby + R[8] * abz - BASE_GRAVITY - drag_k * e->vel.z;

    e->pos.x = clampf(e->pos.x + e->vel.x * dt + 0.5f * ax * dt * dt, -10.0f, 10.0f);
    e->pos.y = clampf(e->pos.y + e->vel.y * dt + 0.5f * ay * dt * dt, -10.0f, 10.0f);
    e->pos.z = clampf(e->pos.z + e->vel.z * dt + 0.5f * az * dt * dt, 0.0f, 6.0f);
    e->vel.x = clampf(e->vel.x + ax * dt, -prof->max_vel, prof->max_vel);
    e->vel.y = clampf(e->vel.y + ay * dt, -prof->max_vel, prof->max_vel);
    e->vel.z = clampf(e->vel.z + az * dt, -prof->max_vel, prof->max_vel);
    if (e->pos.z <= 0.0f && e->vel.z < 0.0f) e->vel.z = 0.0f;

    e->quat = ekf_quat_norm(quat_mul(q_mid, dq_half));

    float ab_decay = EKF_ACC_BIAS ? expf(-dt / EKF_AB_TAU) : 1.0f;
    e->ab_xy[0] *= ab_decay;
    e->ab_xy[1] *= ab_decay;

    // 4. Exact error-state Jacobian F (16x16) and P = F P F^T + Q:
    //   dv/dtheta = -R * [a_b]_x * dt
    //   [a_b]_x = [ 0   -abz   aby; abz  0  -abx; -aby  abx  0 ]
    //   -R * [a_b]_x:
    //     col0 = -(R[:,1]*abz - R[:,2]*aby)
    //     col1 = -(-R[:,0]*abz + R[:,2]*abx)
    //     col2 = -(R[:,0]*aby - R[:,1]*abx)
    float M[3][3];
    for (int r = 0; r < 3; r++) {
        float r0 = R[3 * r + 0], r1 = R[3 * r + 1], r2 = R[3 * r + 2];
        M[r][0] = (-r1 * abz + r2 * aby) * dt;
        M[r][1] = ( r0 * abz - r2 * abx) * dt;
        M[r][2] = (-r0 * aby + r1 * abx) * dt;
    }
    float wx = e->omega_est[0] * dt, wy = e->omega_est[1] * dt, wz = e->omega_est[2] * dt;
    // R_theta = I - [w*dt]_x (exact first-order SO(3) attitude-error transport)
    float Rt[3][3] = {
        { 1.0f,  wz,  -wy },
        { -wz,  1.0f,  wx },
        {  wy,  -wx,  1.0f},
    };
    float fz_col[3] = {R[2] * f_nom * dt, R[5] * f_nom * dt, R[8] * f_nom * dt};
    float abx_col[3] = {R[0] * dt, R[3] * dt, R[6] * dt};
    float aby_col[3] = {R[1] * dt, R[4] * dt, R[7] * dt};

    float FP[EKF_DIM][EKF_DIM];
    for (int j = 0; j < EKF_DIM; j++) {
        for (int r = 0; r < 3; r++) {
            FP[r][j] = e->P[r][j] + dt * e->P[3 + r][j];
            FP[3 + r][j] = e->P[3 + r][j]
                + M[r][0] * e->P[6][j] + M[r][1] * e->P[7][j] + M[r][2] * e->P[8][j]
                + fz_col[r] * e->P[10][j]
                + (EKF_ACC_BIAS ? (abx_col[r] * e->P[14][j] + aby_col[r] * e->P[15][j]) : 0.0f);
            FP[6 + r][j] = Rt[r][0] * e->P[6][j] + Rt[r][1] * e->P[7][j] + Rt[r][2] * e->P[8][j];
        }
        for (int k = 9; k < 14; k++) FP[k][j] = e->P[k][j];
        FP[14][j] = ab_decay * e->P[14][j];
        FP[15][j] = ab_decay * e->P[15][j];
    }

    const float q_diag[EKF_DIM] = {
        0.002f * 0.002f, 0.002f * 0.002f, 0.002f * 0.002f,
        EKF_Q_VEL * EKF_Q_VEL, EKF_Q_VEL * EKF_Q_VEL, EKF_Q_VEL * EKF_Q_VEL,
        EKF_Q_ATT * EKF_Q_ATT, EKF_Q_ATT * EKF_Q_ATT, EKF_Q_ATT * EKF_Q_ATT,
        EKF_Q_YAWB * EKF_Q_YAWB,
        EKF_Q_THR * EKF_Q_THR,
        EKF_MOUNT_CAL ? EKF_Q_MOUNT * EKF_Q_MOUNT : 0.0f,
        EKF_MOUNT_CAL ? EKF_Q_MOUNT * EKF_Q_MOUNT : 0.0f,
        EKF_MOUNT_CAL ? EKF_Q_MOUNT * EKF_Q_MOUNT : 0.0f,
        EKF_ACC_BIAS ? EKF_Q_AB * EKF_Q_AB : 0.0f,
        EKF_ACC_BIAS ? EKF_Q_AB * EKF_Q_AB : 0.0f,
    };
    for (int i = 0; i < EKF_DIM; i++) {
        for (int c = 0; c < 3; c++) {
            e->P[i][c] = FP[i][c] + dt * FP[i][3 + c];
            e->P[i][3 + c] = FP[i][3 + c]
                + M[c][0] * FP[i][6] + M[c][1] * FP[i][7] + M[c][2] * FP[i][8]
                + fz_col[c] * FP[i][10]
                + (EKF_ACC_BIAS ? (abx_col[c] * FP[i][14] + aby_col[c] * FP[i][15]) : 0.0f);
            e->P[i][6 + c] = Rt[c][0] * FP[i][6] + Rt[c][1] * FP[i][7] + Rt[c][2] * FP[i][8];
        }
        for (int k = 9; k < 14; k++) e->P[i][k] = FP[i][k];
        e->P[i][14] = ab_decay * FP[i][14];
        e->P[i][15] = ab_decay * FP[i][15];
        e->P[i][i] += q_diag[i];
        if (e->P[i][i] > 4.0f) e->P[i][i] = 4.0f;
    }

    // Record history before fusing delayed CRSF
    e->pos_hist[head] = e->pos;
    e->quat_hist[head] = e->quat;
    e->yawb_hist[head] = e->yaw_bias;
    for (int k = 0; k < 3; k++) e->mount_hist[head][k] = e->mount[k];
    ekf_predict_dyn_gate(e, dt);

    // 5. Fuse delayed CRSF packet in sim mode
    e->crsf_age++;
    if (g_crsf_div > 0 && true_state != NULL) {
        int cdel = g_crsf_delay < 0 ? 0 : (g_crsf_delay >= DRONE_HIST ? DRONE_HIST - 1 : g_crsf_delay);
        int csrc = (head - cdel + DRONE_HIST) % DRONE_HIST;
        if (e->crsf_valid[csrc]) {
            ekf_fuse_crsf(e, e->crsf_ring[csrc][0], e->crsf_ring[csrc][1], e->crsf_ring[csrc][2], cdel);
        }
    }
}

// Stationary ground prediction (disarmed or spooling on the carpet before liftoff):
// prevents freefall underground and protects thrust_scale while allowing vision + CRSF lock!
static inline void ekf_predict_on_ground(FpvEkf* e, float floor_z) {
    int head = e->ring_head;
    e->pos.z = floor_z;
    e->vel = (Vec3){0.0f, 0.0f, 0.0f};
    e->omega_est[0] = e->omega_est[1] = e->omega_est[2] = 0.0f;
    for (int m = 0; m < 4; m++) e->sh_rpm[m] = 0.0f;
    e->sh_ix = e->sh_iy = e->sh_iz = 0.0f;
    e->sh_pwx = e->sh_pwy = e->sh_pwz = 0.0f;
    e->sh_fnom = 0.0f;
    e->ab_xy[0] = e->ab_xy[1] = 0.0f;
    // Keep velocity covariance tight at 0 while letting XY/yaw stay observable to vision + CRSF
    for (int i = 3; i < 6; i++) {
        for (int j = 0; j < EKF_DIM; j++) e->P[i][j] = e->P[j][i] = 0.0f;
        e->P[i][i] = 1e-4f;
    }
    e->P[0][0] = fminf(e->P[0][0] + 1e-5f, 1.0f);
    e->P[1][1] = fminf(e->P[1][1] + 1e-5f, 1.0f);
    e->P[2][2] = fminf(e->P[2][2] + 1e-6f, 0.04f);
    for (int c = 6; c < 9; c++) e->P[c][c] = fminf(e->P[c][c] + 1e-5f, 0.5f);
    e->P[9][9] = fminf(e->P[9][9] + EKF_Q_YAWB * EKF_Q_YAWB, 1.0f);
    e->pos_hist[head] = e->pos;
    e->quat_hist[head] = e->quat;
    e->yawb_hist[head] = e->yaw_bias;
    for (int k = 0; k < 3; k++) e->mount_hist[head][k] = e->mount[k];
    ekf_predict_dyn_gate(e, ACTION_DT);
    e->crsf_age++;
}

// Exact analytic camera projection & Jacobian for 3D point c w.r.t.
//   dp (0..2), dtheta (6..8, full Roll/Pitch/Yaw!), and mount (11..13)!
static inline int ekf_cam_model_analytic(Vec3 pos, Quat q, const float m[3],
        float sp_nom, float cp_nom, Vec3 c,
        float* u_out, float* v_out, float h[2][EKF_DIM]) {
    float R[9];
    ekf_quat_to_R(q, R);
    float dpx = c.x - pos.x, dpy = c.y - pos.y, dpz = c.z - pos.z;

    // Body frame: b = R^T * (c - pos)
    float bx = R[0] * dpx + R[3] * dpy + R[6] * dpz;
    float by = R[1] * dpx + R[4] * dpy + R[7] * dpz;
    float bz = R[2] * dpx + R[5] * dpy + R[8] * dpz;

    // Mount yaw about body z: b1 = Rz(m0) * b
    float cm0 = cosf(m[0]), sm0 = sinf(m[0]);
    float b1x = cm0 * bx - sm0 * by;
    float b1y = sm0 * bx + cm0 * by;
    float b1z = bz;

    // Pitch upward by cam_pitch_nom + m1:
    float cm1 = cosf(m[1]), sm1 = sinf(m[1]);
    float sp = sp_nom * cm1 + cp_nom * sm1;
    float cp = cp_nom * cm1 - sp_nom * sm1;

    float cz = b1x * cp + b1z * sp;
    if (cz < 0.15f) return 0;
    float cx0 = -b1y;
    float cy0 = b1x * sp - b1z * cp;

    // Mount roll about optical axis:
    float cm2 = cosf(m[2]), sm2 = sinf(m[2]);
    float cx = cm2 * cx0 - sm2 * cy0;
    float cy = sm2 * cx0 + cm2 * cy0;

    float inv_z = 1.0f / cz;
    float u = (cx * inv_z) / EKF_TAN_HFOV2;
    float v = (cy * inv_z) / EKF_TAN_VFOV2;
    *u_out = u;
    *v_out = v;

    if (h == NULL) return 1;
    memset(h, 0, 2 * EKF_DIM * sizeof(float));

    // Exact combined body->cam rotation matrix T = R_roll(m2) * R_pitch(p_nom+m1) * R_yaw(m0):
    // Row 0 of R_pitch*R_yaw: ( -sm0,        -cm0,        0  )
    // Row 1 of R_pitch*R_yaw: ( sp*cm0,      -sp*sm0,    -cp )
    // Row 2 of R_pitch*R_yaw: ( cp*cm0,      -cp*sm0,     sp )
    float p00 = -sm0,      p01 = -cm0,      p02 = 0.0f;
    float p10 = sp * cm0,  p11 = -sp * sm0, p12 = -cp;
    float T[9] = {
        cm2 * p00 - sm2 * p10, cm2 * p01 - sm2 * p11, cm2 * p02 - sm2 * p12,
        sm2 * p00 + cm2 * p10, sm2 * p01 + cm2 * p11, sm2 * p02 + cm2 * p12,
        cp * cm0,              -cp * sm0,              sp,
    };

    // d(u, v) / d(cx, cy, cz):
    float ju_x = inv_z / EKF_TAN_HFOV2, ju_z = -(cx * inv_z * inv_z) / EKF_TAN_HFOV2;
    float jv_y = inv_z / EKF_TAN_VFOV2, jv_z = -(cy * inv_z * inv_z) / EKF_TAN_VFOV2;

    // d(u, v) / d(b) = J_proj * T  (2 x 3)
    float Jb[2][3];
    for (int col = 0; col < 3; col++) {
        Jb[0][col] = ju_x * T[col] + ju_z * T[6 + col];
        Jb[1][col] = jv_y * T[3 + col] + jv_z * T[6 + col];
    }

    // 1. Position Jacobian: db/dp = -R^T => d(u,v)/dp = -Jb * R^T
    //    (col k of R^T is row k of R: R[3*k + 0..2])
    for (int k = 0; k < 3; k++) {
        h[0][k] = -(Jb[0][0] * R[3 * k] + Jb[0][1] * R[3 * k + 1] + Jb[0][2] * R[3 * k + 2]);
        h[1][k] = -(Jb[1][0] * R[3 * k] + Jb[1][1] * R[3 * k + 1] + Jb[1][2] * R[3 * k + 2]);
    }

    // 2. Full 3D Attitude Error Jacobian (Roll, Pitch, Yaw!):
    //    b_new = (I - [dtheta]_x) b = b + [b]_x dtheta
    //    [b]_x = [ 0  -bz  by; bz  0  -bx; -by  bx  0 ]
    for (int r = 0; r < 2; r++) {
        if (EKF_CAM_RP) {
            h[r][6] =  Jb[r][1] * bz - Jb[r][2] * by;
            h[r][7] = -Jb[r][0] * bz + Jb[r][2] * bx;
        }
        h[r][8] =  Jb[r][0] * by - Jb[r][1] * bx;
    }

    // 3. Camera Mount Misalignment Jacobian (states 11, 12, 13):
    if (EKF_MOUNT_CAL) {
        // dm0 (yaw about body z): db1/dm0 = (-b1y, b1x, 0)
        float dcx0_m0 = -b1x, dcy0_m0 = -b1y * sp, dcz_m0 = -b1y * cp;
        float dcx_m0 = cm2 * dcx0_m0 - sm2 * dcy0_m0;
        float dcy_m0 = sm2 * dcx0_m0 + cm2 * dcy0_m0;
        h[0][11] = ju_x * dcx_m0 + ju_z * dcz_m0;
        h[1][11] = jv_y * dcy_m0 + jv_z * dcz_m0;

        // dm1 (pitch upward): d(sp)/dm1 = cp, d(cp)/dm1 = -sp
        //   dcz/dm1 = -b1x*sp + b1z*cp = -cy0,  dcy0/dm1 = b1x*cp + b1z*sp = cz,  dcx0/dm1 = 0
        float dcx_m1 = -sm2 * cz, dcy_m1 = cm2 * cz, dcz_m1 = -cy0;
        h[0][12] = ju_x * dcx_m1 + ju_z * dcz_m1;
        h[1][12] = jv_y * dcy_m1 + jv_z * dcz_m1;

        // dm2 (roll about optical axis): dcx/dm2 = -cy, dcy/dm2 = cx, dcz/dm2 = 0
        h[0][13] = ju_x * (-cy);
        h[1][13] = jv_y * cx;
    }
    return 1;
}

static inline void ekf_image_order(const float uv[8], int ord[4]) {
    float cu = 0.25f * (uv[0] + uv[2] + uv[4] + uv[6]);
    float cv = 0.25f * (uv[1] + uv[3] + uv[5] + uv[7]);
    float ang[4];
    for (int k = 0; k < 4; k++) {
        ord[k] = k;
        ang[k] = atan2f(uv[2 * k + 1] - cv, uv[2 * k] - cu);
    }
    for (int i = 1; i < 4; i++) {
        int o = ord[i]; float a = ang[i]; int j = i - 1;
        while (j >= 0 && ang[j] > a) { ord[j + 1] = ord[j]; ang[j + 1] = ang[j]; j--; }
        ord[j + 1] = o; ang[j + 1] = a;
    }
}

// Pure read-only 4-iter analytic Gauss-Newton 3D position solver for a dynamic moving hoop.
// Rejects underground floor reflections (pg.z < 0.35 m) and distant clutter (> 1.35 m from home).
static inline int ekf_solve_dyn_gate_uv(const FpvEkf* e, const Target* dyn_nom,
        float cam_pitch_nom_rad, int obs_latency_nom, const float uv8[8], const int val4[4],
        Vec3* p_out, float* rms_out) {
    if (e->dyn_gate_idx < 0) return 0;
    int nv = val4[0] + val4[1] + val4[2] + val4[3];
    if (nv < 3) return 0;
    int ln = obs_latency_nom < 0 ? 0 : (obs_latency_nom >= DRONE_HIST ? DRONE_HIST - 1 : obs_latency_nom);
    int hidx = (e->ring_head - ln + DRONE_HIST) % DRONE_HIST;
    Vec3 p_old = e->pos_hist[hidx];
    Quat q_old = e->quat_hist[hidx];
    const float* m_old = e->mount_hist[hidx];
    float cp = cosf(cam_pitch_nom_rad), sp = sinf(cam_pitch_nom_rad);

    Target g0 = *dyn_nom;
    g0.pos = (Vec3){0.0f, 0.0f, 0.0f};
    Vec3 off4[4];
    ekf_gate_corners(&g0, off4);

    Vec3 p_init = e->dyn_pos_hist[hidx];
    Vec3 best_p = p_init;
    float best_rms = 1e9f;
    for (int flip = 0; flip < 2; flip++) {
        for (int sh = 0; sh < 4; sh++) {
            Vec3 pg = p_init;
            int valid_solve = 1;
            for (int it = 0; it < 6; it++) {
                float H[3][3] = {{0.05f, 0, 0}, {0, 0.05f, 0}, {0, 0, 0.05f}};
                float b[3] = {0, 0, 0};
                int cnt = 0;
                for (int k = 0; k < 4; k++) {
                    if (!val4[k]) continue;
                    int ck = flip ? ((3 - k + sh) & 3) : ((k + sh) & 3);
                    Vec3 cw = add3(pg, off4[ck]);
                    float up, vp, h_rows[2][EKF_DIM];
                    if (!ekf_cam_model_analytic(p_old, q_old, m_old, sp, cp, cw, &up, &vp, h_rows)) {
                        valid_solve = 0; break;
                    }
                    float ru = uv8[2 * k] - up, rv = uv8[2 * k + 1] - vp;
                    float J[2][3] = {
                        {-h_rows[0][0], -h_rows[0][1], -h_rows[0][2]},
                        {-h_rows[1][0], -h_rows[1][1], -h_rows[1][2]},
                    };
                    for (int r = 0; r < 3; r++) {
                        b[r] += J[0][r] * ru + J[1][r] * rv;
                        for (int c = 0; c < 3; c++) H[r][c] += J[0][r] * J[0][c] + J[1][r] * J[1][c];
                    }
                    cnt++;
                }
                if (!valid_solve || cnt < 3) { valid_solve = 0; break; }
                float det = H[0][0]*(H[1][1]*H[2][2]-H[1][2]*H[2][1])
                          - H[0][1]*(H[1][0]*H[2][2]-H[1][2]*H[2][0])
                          + H[0][2]*(H[1][0]*H[2][1]-H[1][1]*H[2][0]);
                if (fabsf(det) < 1e-8f) { valid_solve = 0; break; }
                float id = 1.0f / det;
                float dpx = (b[0]*(H[1][1]*H[2][2]-H[1][2]*H[2][1]) - H[0][1]*(b[1]*H[2][2]-H[1][2]*b[2]) + H[0][2]*(b[1]*H[2][1]-H[1][1]*b[2])) * id;
                float dpy = (H[0][0]*(b[1]*H[2][2]-H[1][2]*b[2]) - b[0]*(H[1][0]*H[2][2]-H[1][2]*H[2][0]) + H[0][2]*(H[1][0]*b[2]-b[1]*H[2][0])) * id;
                float dpz = (H[0][0]*(H[1][1]*b[2]-b[1]*H[2][1]) - H[0][1]*(H[1][0]*b[2]-b[1]*H[2][0]) + b[0]*(H[1][0]*H[2][1]-H[1][1]*H[2][0])) * id;
                float step_n = sqrtf(dpx*dpx + dpy*dpy + dpz*dpz);
                if (step_n > 0.6f) { float sc = 0.6f / step_n; dpx *= sc; dpy *= sc; dpz *= sc; }
                pg.x += dpx; pg.y += dpy; pg.z += dpz;
            }
            if (!valid_solve) continue;
            // Reject underground floor reflections (pg.z < 0.35m) and distant clutter (> 1.35m from home)!
            if (pg.z < 0.35f || pg.z > 2.45f) continue;
            if (norm3(sub3(pg, e->dyn_home)) > 1.35f) continue;
            float err2 = 0.0f;
            int cnt = 0;
            for (int k = 0; k < 4; k++) {
                if (!val4[k]) continue;
                int ck = flip ? ((3 - k + sh) & 3) : ((k + sh) & 3);
                float up, vp;
                if (!ekf_cam_model_analytic(p_old, q_old, m_old, sp, cp, add3(pg, off4[ck]), &up, &vp, NULL)) { cnt = 0; break; }
                float du = uv8[2 * k] - up, dv = uv8[2 * k + 1] - vp;
                err2 += du * du + dv * dv;
                cnt++;
            }
            if (cnt >= 3) {
                float rms = sqrtf(err2 / (float)cnt);
                if (rms < best_rms) { best_rms = rms; best_p = pg; }
            }
        }
    }
    if (best_rms > 0.085f) return 0; // tight gate rejects clutter & warped false quads!
    *p_out = best_p;
    *rms_out = best_rms;
    return 1;
}

static inline void ekf_apply_dyn_gate_obs(FpvEkf* e, Vec3 best_p, int obs_latency_nom) {
    int ln = obs_latency_nom < 0 ? 0 : (obs_latency_nom >= DRONE_HIST ? DRONE_HIST - 1 : obs_latency_nom);
    if (e->dyn_age >= 15) {
        // Fresh re-acquisition after being out of view: snap straight onto solved position & reset stale velocity!
        e->dyn_pos = add3(e->dyn_pos, scalmul3(sub3(best_p, e->dyn_pos), 0.85f));
        e->dyn_pos.z = clampf(e->dyn_pos.z, 0.38f, 2.30f);
        e->dyn_vel = (Vec3){0.0f, 0.0f, 0.0f};
        e->dyn_age = 0;
        return;
    }
    float lag_s = (float)ln * ACTION_DT;
    Vec3 meas_now = {
        best_p.x + e->dyn_vel.x * lag_s,
        best_p.y + e->dyn_vel.y * lag_s,
        best_p.z + e->dyn_vel.z * lag_s,
    };
    Vec3 dp = sub3(meas_now, e->dyn_pos);
    float dt_eff = fmaxf(0.025f, fminf(0.18f, (float)e->dyn_age * ACTION_DT));
    float alpha = 0.50f, beta = 0.10f;
    e->dyn_pos = add3(e->dyn_pos, scalmul3(dp, alpha));
    e->dyn_pos.z = clampf(e->dyn_pos.z, 0.38f, 2.30f);
    e->dyn_vel.x = clampf(e->dyn_vel.x + (beta / dt_eff) * dp.x, -1.8f, 1.8f);
    e->dyn_vel.y = clampf(e->dyn_vel.y + (beta / dt_eff) * dp.y, -1.8f, 1.8f);
    e->dyn_vel.z = clampf(e->dyn_vel.z + (beta / dt_eff) * dp.z, -1.4f, 1.4f);
    e->dyn_age = 0;
}

static inline int ekf_update_dyn_gate_uv(FpvEkf* e, const Target* dyn_nom,
        float cam_pitch_nom_rad, int obs_latency_nom, const float uv8[8], const int val4[4]) {
    Vec3 best_p; float rms;
    if (!ekf_solve_dyn_gate_uv(e, dyn_nom, cam_pitch_nom_rad, obs_latency_nom, uv8, val4, &best_p, &rms))
        return 0;
    ekf_apply_dyn_gate_obs(e, best_p, obs_latency_nom);
    return 1;
}

// Fast labeled-corner update (used during clean PufferLib training).
static inline void ekf_update_cam(FpvEkf* e, const Target* gates, int num_gates,
        float cam_pitch_nom_rad, int obs_latency_true, int obs_latency_nom) {
    int lt = obs_latency_true < 0 ? 0 : (obs_latency_true >= DRONE_HIST ? DRONE_HIST - 1 : obs_latency_true);
    int ln = obs_latency_nom < 0 ? 0 : (obs_latency_nom >= DRONE_HIST ? DRONE_HIST - 1 : obs_latency_nom);
    int cidx = (e->ring_head - lt + DRONE_HIST) % DRONE_HIST;
    const EkfCamFrame* cf = &e->cam_ring[cidx];
    if (cf->count <= 0) { e->blind_steps++; return; }

    int hidx = (e->ring_head - ln + DRONE_HIST) % DRONE_HIST;
    Vec3 p_old = e->pos_hist[hidx];
    Quat q_old = e->quat_hist[hidx];
    const float* m_old = e->mount_hist[hidx];
    float cp = cosf(cam_pitch_nom_rad), sp = sinf(cam_pitch_nom_rad);

    float dx_tot[EKF_DIM] = {0};
    const float R_var = EKF_CAM_R_STD * EKF_CAM_R_STD;
    int used = 0;

    for (int g = 0; g < cf->count; g++) {
        int gid = cf->gate_id[g];
        if (gid < 0 || gid >= num_gates) continue;
        // Dynamic moving hoop: NEVER fuse into drone EKF; track its own 3D pos & vel instead!
        if (gid == e->dyn_gate_idx) {
            int val4[4] = {
                fabsf(cf->uv[g][0]) <= 0.98f && fabsf(cf->uv[g][1]) <= 0.98f,
                fabsf(cf->uv[g][2]) <= 0.98f && fabsf(cf->uv[g][3]) <= 0.98f,
                fabsf(cf->uv[g][4]) <= 0.98f && fabsf(cf->uv[g][5]) <= 0.98f,
                fabsf(cf->uv[g][6]) <= 0.98f && fabsf(cf->uv[g][7]) <= 0.98f,
            };
            ekf_update_dyn_gate_uv(e, &gates[gid], cam_pitch_nom_rad, obs_latency_nom, cf->uv[g], val4);
            continue;
        }
        Vec3 corners[4];
        ekf_gate_corners(&gates[gid], corners);
        for (int k = 0; k < 4; k++) {
            float um = cf->uv[g][2 * k], vm = cf->uv[g][2 * k + 1];
            if (fabsf(um) > 0.98f || fabsf(vm) > 0.98f) continue;

            Vec3 p_cur = {p_old.x + dx_tot[0], p_old.y + dx_tot[1], p_old.z + dx_tot[2]};
            Quat q_cur = ekf_quat_norm(quat_mul(q_old, ekf_quat_exp(dx_tot[6], dx_tot[7], dx_tot[8])));
            float m_cur[3] = {m_old[0] + dx_tot[11], m_old[1] + dx_tot[12], m_old[2] + dx_tot[13]};

            float up, vp, h_rows[2][EKF_DIM];
            if (!ekf_cam_model_analytic(p_cur, q_cur, m_cur, sp, cp, corners[k], &up, &vp, h_rows)) continue;
            float ru = um - up, rv = vm - vp;
            float gate_lim = e->blind_steps > 15 ? 1.5f : 0.65f;
            if (fabsf(ru) > gate_lim || fabsf(rv) > gate_lim) continue;

            float res_v[2] = {ru, rv};
            for (int r = 0; r < 2; r++) {
                float Ph[EKF_DIM];
                ekf_Ph(e->P, h_rows[r], Ph);
                float S = R_var + ekf_hPh(h_rows[r], Ph);
                if (S < 1e-8f) continue;
                float invS = 1.0f / S;
                for (int i = 0; i < EKF_DIM; i++) dx_tot[i] += Ph[i] * invS * res_v[r];
                ekf_cov_update(e->P, Ph, invS);
            }
            used++;
        }
    }

    if (used > 0) {
        ekf_inject_dx(e, dx_tot, q_old);
        e->blind_steps = 0;
    } else {
        e->blind_steps++;
    }
}

// ---------------------------------------------------------------------------------------
// RANSAC Consensus Quad Association (deployable on unlabeled/colored quads + clutter +
// floor reflections!). Shared bit-for-bit with ground/fpv_sitl & ground/mujoco_sitl!
// ---------------------------------------------------------------------------------------

#define EKF_QUAD_MIN_EXTENT 0.06f
#define EKF_QUAD_MIN_SIDE   0.015f
#define EKF_INLIER_STD      0.055f
#define EKF_RANSAC_CAND_PER_Q 3
#define EKF_MAX_HYP         (1 + EKF_MAX_QUADS * EKF_RANSAC_CAND_PER_Q)
#define EKF_RANSAC_CONFIRM  3
#define EKF_SCALAR_CHI2     9.0f
#define EKF_TRUST_DX        0.08f
#define EKF_AGREE_DX        0.08f

typedef struct {
    int ok;
    float uv[8];
    Vec3 w[4];
} EkfPredOutline;

static inline float ekf_chi2_99(int dof) {
    static const float t[9] = {0.0f, 6.63f, 9.21f, 11.34f, 13.28f, 15.09f, 16.81f, 18.48f, 20.09f};
    return dof >= 0 && dof <= 8 ? t[dof] : 2.5f * (float)dof;
}

static inline void ekf_predict_outlines(const Target* gates, int ng,
        Vec3 pos, Quat q, const float m[3], float sp, float cp, EkfPredOutline po[2 * EKF_MAX_GATES]) {
    for (int g = 0; g < ng; g++) {
        Vec3 c[4];
        ekf_gate_corners(&gates[g], c);
        for (int pass = 0; pass < 2; pass++) {
            int idx = pass == 0 ? g : ng + g;
            po[idx].ok = 0;
            float uv[8];
            int ok = 1, in_view = 0;
            Vec3 cp_[4];
            for (int k = 0; k < 4 && ok; k++) {
                cp_[k] = c[k];
                if (pass == 1) cp_[k].z = -cp_[k].z; // floor reflection decoy!
                ok = ekf_cam_model_analytic(pos, q, m, sp, cp, cp_[k], &uv[2 * k], &uv[2 * k + 1], NULL);
                if (ok && fabsf(uv[2 * k]) <= 1.25f && fabsf(uv[2 * k + 1]) <= 1.25f) in_view++;
            }
            if (!ok || in_view < 2) continue;
            int ord[4];
            ekf_image_order(uv, ord);
            for (int k = 0; k < 4; k++) {
                po[idx].uv[2 * k] = uv[2 * ord[k]];
                po[idx].uv[2 * k + 1] = uv[2 * ord[k] + 1];
                po[idx].w[k] = cp_[ord[k]];
            }
            po[idx].ok = 1;
        }
    }
}

static inline float ekf_outline_cost(const EkfCamFrame* cf, int q,
        const EkfPredOutline* po, int shift, float inv_s) {
    float c = 0.0f;
    for (int k = 0; k < 4; k++) {
        if (!cf->qvalid[q][k]) continue;
        int pk = (k + shift) & 3;
        float du = cf->quad[q][2 * k] - po->uv[2 * pk];
        float dv = cf->quad[q][2 * k + 1] - po->uv[2 * pk + 1];
        c += (du * du + dv * dv) * inv_s;
    }
    return c;
}

static inline int ekf_fuse_quad(float P[EKF_DIM][EKF_DIM], float dx[EKF_DIM],
        Vec3 p_old, Quat q_old, const float m_old[3], float sp, float cp,
        const float quv[8], const int qval[4], int shift, const Vec3 gw[4],
        float R_var, float scalar_chi2) {
    int used = 0;
    for (int k = 0; k < 4; k++) {
        if (!qval[k]) continue;
        Vec3 p_cur = {p_old.x + dx[0], p_old.y + dx[1], p_old.z + dx[2]};
        Quat q_cur = ekf_quat_norm(quat_mul(q_old, ekf_quat_exp(dx[6], dx[7], dx[8])));
        float m_cur[3] = {m_old[0] + dx[11], m_old[1] + dx[12], m_old[2] + dx[13]};
        float up, vp, h[2][EKF_DIM];
        if (!ekf_cam_model_analytic(p_cur, q_cur, m_cur, sp, cp, gw[(k + shift) & 3], &up, &vp, h)) continue;
        float res[2] = {quv[2 * k] - up, quv[2 * k + 1] - vp};
        for (int r = 0; r < 2; r++) {
            float Ph[EKF_DIM];
            ekf_Ph(P, h[r], Ph);
            float S = R_var + ekf_hPh(h[r], Ph);
            if (S < 1e-8f || res[r] * res[r] > scalar_chi2 * S) continue;
            float invS = 1.0f / S;
            for (int i = 0; i < EKF_DIM; i++) dx[i] += Ph[i] * invS * res[r];
            ekf_cov_update(P, Ph, invS);
            used++;
        }
    }
    return used;
}

static inline int ekf_consensus(const EkfCamFrame* cf, const int usable[EKF_MAX_QUADS],
        const int nvq[EKF_MAX_QUADS], int ng, const EkfPredOutline po[2 * EKF_MAX_GATES],
        float inv_in, int in_gate[EKF_MAX_QUADS], int in_shift[EKF_MAX_QUADS], int* ngates_out) {
    int nq = cf->nquads;
    float best_c[EKF_MAX_QUADS];
    for (int q = 0; q < nq; q++) {
        in_gate[q] = -1;
        in_shift[q] = 0;
        best_c[q] = 1e30f;
        if (!usable[q]) continue;
        int qc = cf->quad_color[q];
        for (int hg = 0; hg < 2 * ng; hg++) {
            if (!po[hg].ok) continue;
            if (qc >= 0 && (hg % ng) != qc) continue;
            for (int sh = 0; sh < 4; sh++) {
                float c = ekf_outline_cost(cf, q, &po[hg], sh, inv_in);
                if (c < best_c[q]) { best_c[q] = c; in_gate[q] = hg; in_shift[q] = sh; }
            }
        }
        if (in_gate[q] >= 0 && best_c[q] > ekf_chi2_99(2 * nvq[q])) in_gate[q] = -1;
    }
    // Keep the best-fitting outline per gate (not greedy first-come-first-served!)
    for (int q = 0; q < nq; q++) {
        int g = in_gate[q];
        if (g < 0) continue;
        for (int q2 = 0; q2 < nq; q2++)
            if (q2 != q && in_gate[q2] == g && best_c[q2] < best_c[q]) { in_gate[q] = -1; break; }
    }
    int support = 0, ngates = 0;
    for (int q = 0; q < nq; q++) {
        int g = in_gate[q];
        if (g < 0) continue;
        if (g >= ng) { in_gate[q] = -2; continue; } // floor reflection decoy
        support += nvq[q];
        ngates++;
    }
    *ngates_out = ngates;
    return support;
}

static inline void ekf_update_cam_ransac(FpvEkf* e, const Target* gates, int num_gates,
        float cam_pitch_nom_rad, int obs_latency_true, int obs_latency_nom, EkfAssocStats* st) {
    int lt = obs_latency_true < 0 ? 0 : (obs_latency_true >= DRONE_HIST ? DRONE_HIST - 1 : obs_latency_true);
    int ln = obs_latency_nom < 0 ? 0 : (obs_latency_nom >= DRONE_HIST ? DRONE_HIST - 1 : obs_latency_nom);
    int cidx = (e->ring_head - lt + DRONE_HIST) % DRONE_HIST;
    const EkfCamFrame* cf = &e->cam_ring[cidx];
    if (cf->nquads <= 0) { e->blind_steps++; return; }

    int hidx = (e->ring_head - ln + DRONE_HIST) % DRONE_HIST;
    Vec3 p_old = e->pos_hist[hidx];
    Quat q_old = e->quat_hist[hidx];
    const float* m_old = e->mount_hist[hidx];
    float cp = cosf(cam_pitch_nom_rad), sp = sinf(cam_pitch_nom_rad);
    const float R_var = EKF_CAM_R_STD * EKF_CAM_R_STD;
    const float inv_in = 1.0f / (EKF_INLIER_STD * EKF_INLIER_STD);
    int ng = num_gates < EKF_MAX_GATES ? num_gates : EKF_MAX_GATES;
    int nq = cf->nquads;
    int lost = e->blind_steps > 15 || e->lockout_frames >= 2;
    float lost_mult = lost ? 6.0f : 1.0f;

    int usable[EKF_MAX_QUADS] = {0}, nvq[EKF_MAX_QUADS] = {0};
    for (int q = 0; q < nq; q++) {
        int nv = cf->qvalid[q][0] + cf->qvalid[q][1] + cf->qvalid[q][2] + cf->qvalid[q][3];
        nvq[q] = nv;
        if (nv < 2) continue;
        float ext = 0.0f, dmin = 1e9f;
        for (int a = 0; a < 4; a++)
            for (int b = a + 1; b < 4; b++) {
                if (!cf->qvalid[q][a] || !cf->qvalid[q][b]) continue;
                float du = cf->quad[q][2 * a] - cf->quad[q][2 * b];
                float dv = cf->quad[q][2 * a + 1] - cf->quad[q][2 * b + 1];
                float dd = sqrtf(du * du + dv * dv);
                ext = fmaxf(ext, dd); dmin = fminf(dmin, dd);
            }
        if (ext >= EKF_QUAD_MIN_EXTENT && dmin >= EKF_QUAD_MIN_SIDE) usable[q] = 1;
    }

    EkfPredOutline po0[2 * EKF_MAX_GATES];
    ekf_predict_outlines(gates, ng, p_old, q_old, m_old, sp, cp, po0);
    // Exclude moving hoop from static-gate drone localization so it NEVER poisons the drone's EKF!
    if (e->dyn_gate_idx >= 0 && e->dyn_gate_idx < ng) {
        po0[e->dyn_gate_idx].ok = 0;
        po0[ng + e->dyn_gate_idx].ok = 0;
    }

    float sgate[EKF_MAX_GATES];
    for (int g = 0; g < ng; g++) {
        sgate[g] = R_var;
        if (!po0[g].ok) continue;
        float acc = 0.0f;
        for (int k = 0; k < 4; k++) {
            float u, v, h[2][EKF_DIM];
            if (ekf_cam_model_analytic(p_old, q_old, m_old, sp, cp, po0[g].w[k], &u, &v, h)) {
                float Ph0[EKF_DIM], Ph1[EKF_DIM];
                ekf_Ph(e->P, h[0], Ph0); ekf_Ph(e->P, h[1], Ph1);
                acc += 0.5f * ((R_var + ekf_hPh(h[0], Ph0)) + (R_var + ekf_hPh(h[1], Ph1)));
            }
        }
        sgate[g] = 0.25f * acc;
    }

    static __thread int in_gate_h[EKF_MAX_HYP][EKF_MAX_QUADS], in_shift_h[EKF_MAX_HYP][EKF_MAX_QUADS];
    int hq[EKF_MAX_HYP], hgate[EKF_MAX_HYP], hsh[EKF_MAX_HYP];
    int nh = 1;
    hq[0] = -1; hgate[0] = -1; hsh[0] = 0;

    int null_ng = 0, all_explained = 1;
    int null_sup = ekf_consensus(cf, usable, nvq, ng, po0, inv_in, in_gate_h[0], in_shift_h[0], &null_ng);
    // Pre-RANSAC dynamic hoop match whenever drone EKF is NOT truly lost-and-drifted
    // (!lost || pos_std < 0.30m -> trace < 0.09): prevents a moving background hoop from EVER
    // poisoning static RANSAC during normal turns, while still letting a truly lost+drifted
    // drone re-lock onto static gates!
    int is_dyn_q[EKF_MAX_QUADS] = {0};
    if (e->dyn_gate_idx >= 0 && e->dyn_gate_idx < ng && (!lost || (e->P[0][0] + e->P[1][1] + e->P[2][2]) < 0.09f)) {
        int best_dq = -1;
        float best_drms = 0.075f;
        Vec3 best_dp = e->dyn_pos;
        Vec3 dyn_ref = e->dyn_pos_hist[hidx];
        for (int q = 0; q < nq; q++) {
            if (!usable[q] || nvq[q] < 3 || in_gate_h[0][q] >= 0) continue;
            Vec3 dp_c; float drms_c;
            if (ekf_solve_dyn_gate_uv(e, &gates[e->dyn_gate_idx], cam_pitch_nom_rad, obs_latency_nom,
                    cf->quad[q], cf->qvalid[q], &dp_c, &drms_c)) {
                if (norm3(sub3(dp_c, dyn_ref)) < 0.65f && drms_c < best_drms) {
                    best_drms = drms_c; best_dp = dp_c; best_dq = q;
                }
            }
        }
        if (best_dq >= 0) {
            ekf_apply_dyn_gate_obs(e, best_dp, obs_latency_nom);
            is_dyn_q[best_dq] = 1;
            usable[best_dq] = 0;
        }
    }
    for (int q = 0; q < nq; q++) if (usable[q] && in_gate_h[0][q] == -1) all_explained = 0;

    for (int q = 0; q < nq && !all_explained; q++) {
        if (!usable[q] || nvq[q] < 3 || in_gate_h[0][q] != -1) continue;
        float cbest[EKF_RANSAC_CAND_PER_Q];
        int cg[EKF_RANSAC_CAND_PER_Q], cs[EKF_RANSAC_CAND_PER_Q], nc = 0;
        int qc = cf->quad_color[q];
        for (int g = 0; g < ng; g++) {
            if (!po0[g].ok || (qc >= 0 && g != qc)) continue;
            float bs = 1e30f; int bsh = 0;
            for (int sh = 0; sh < 4; sh++) {
                float c = ekf_outline_cost(cf, q, &po0[g], sh, 1.0f / sgate[g]);
                if (c < bs) { bs = c; bsh = sh; }
            }
            if (bs > lost_mult * ekf_chi2_99(2 * nvq[q])) continue;
            int pos = nc < EKF_RANSAC_CAND_PER_Q ? nc++ : (bs < cbest[EKF_RANSAC_CAND_PER_Q - 1] ? EKF_RANSAC_CAND_PER_Q - 1 : -1);
            if (pos < 0) continue;
            cbest[pos] = bs; cg[pos] = g; cs[pos] = bsh;
            while (pos > 0 && cbest[pos - 1] > cbest[pos]) {
                float tc = cbest[pos]; cbest[pos] = cbest[pos - 1]; cbest[pos - 1] = tc;
                int t = cg[pos]; cg[pos] = cg[pos - 1]; cg[pos - 1] = t;
                t = cs[pos]; cs[pos] = cs[pos - 1]; cs[pos - 1] = t;
                pos--;
            }
        }
        for (int c = 0; c < nc && nh < EKF_MAX_HYP; c++) { hq[nh] = q; hgate[nh] = cg[c]; hsh[nh] = cs[c]; nh++; }
    }

    float hdx[EKF_MAX_HYP][EKF_DIM];
    int hsup[EKF_MAX_HYP], hng[EKF_MAX_HYP];
    int best = 0;
    float best_mag = 0.0f;
    for (int h = 0; h < nh; h++) {
        memset(hdx[h], 0, sizeof(hdx[h]));
        if (h == 0) { hsup[0] = null_sup; hng[0] = null_ng; continue; }
        float Pl[EKF_DIM][EKF_DIM];
        memcpy(Pl, e->P, sizeof(Pl));
        // Lock roll/pitch/mount during single-quad hypothesis proposal so a warped quad
        // cannot overfit 9 DOF and spoof consensus; full 16-state ES-EKF runs on verified inliers!
        for (int a = 0; a < EKF_DIM; a++) {
            Pl[6][a] = Pl[a][6] = Pl[7][a] = Pl[a][7] = 0.0f;
            for (int m = 11; m < 14; m++) Pl[m][a] = Pl[a][m] = 0.0f;
        }
        if (!ekf_fuse_quad(Pl, hdx[h], p_old, q_old, m_old, sp, cp, cf->quad[hq[h]],
                cf->qvalid[hq[h]], hsh[h], po0[hgate[h]].w, R_var, 1e9f)) {
            hsup[h] = -1; hng[h] = 0; continue;
        }
        // Hypothesis proposal must fit overdetermined 4-DOF (x, y, z, yaw) geometry without
        // bending roll/pitch/mount to overfit a warped detector quad!
        Vec3 p_h = {p_old.x + hdx[h][0], p_old.y + hdx[h][1], p_old.z + hdx[h][2]};
        Quat q_h = ekf_quat_norm(quat_mul(q_old, ekf_quat_exp(0.0f, 0.0f, hdx[h][8])));
        EkfPredOutline po[2 * EKF_MAX_GATES];
        ekf_predict_outlines(gates, ng, p_h, q_h, m_old, sp, cp, po);
        if (e->dyn_gate_idx >= 0 && e->dyn_gate_idx < ng) {
            po[e->dyn_gate_idx].ok = 0;
            po[ng + e->dyn_gate_idx].ok = 0;
        }
        hsup[h] = ekf_consensus(cf, usable, nvq, ng, po, inv_in, in_gate_h[h], in_shift_h[h], &hng[h]);
        if (in_gate_h[h][hq[h]] != hgate[h]) { hsup[h] = -1; continue; }
        float mag = sqrtf(hdx[h][0] * hdx[h][0] + hdx[h][1] * hdx[h][1] + hdx[h][2] * hdx[h][2]);
        if (hsup[h] > hsup[best] || (hsup[h] == hsup[best] && mag < best_mag)) { best = h; best_mag = mag; }
    }

    for (int g = 0; g < 16; g++) if (++e->cand_age[g] > 6) e->cand_cnt[g] = 0;
    int accept = hsup[best] > 0;
    if (accept && best > 0 && (lost || best_mag > EKF_TRUST_DX) && hng[best] < 2) {
        int g = hgate[best];
        float d2 = 0.0f;
        for (int k = 0; k < 3; k++) { float d = hdx[best][k] - e->cand_dx[g][k]; d2 += d * d; }
        if (e->cand_cnt[g] > 0 && d2 < EKF_AGREE_DX * EKF_AGREE_DX) e->cand_cnt[g]++;
        else e->cand_cnt[g] = 1;
        for (int k = 0; k < 3; k++) e->cand_dx[g][k] = hdx[best][k];
        e->cand_age[g] = 0;
        if (e->cand_cnt[g] < EKF_RANSAC_CONFIRM) accept = 0;
    }

    int fused = 0;
    if (accept) {
        float dx_tot[EKF_DIM] = {0};
        // Fuse generating outline first, then remaining inliers (strictly 3-sigma gated)
        int order[EKF_MAX_QUADS], no = 0;
        if (best > 0) order[no++] = hq[best];
        for (int q = 0; q < nq; q++)
            if (usable[q] && in_gate_h[best][q] >= 0 && (best == 0 || q != hq[best])) order[no++] = q;
        float sc_gate = lost ? 25.0f : EKF_SCALAR_CHI2;
        for (int a = 0; a < no; a++) {
            int q = order[a], g = in_gate_h[best][q];
            if (ekf_fuse_quad(e->P, dx_tot, p_old, q_old, m_old, sp, cp, cf->quad[q],
                    cf->qvalid[q], in_shift_h[best][q], po0[g].w, R_var, sc_gate)) {
                fused++;
                if (st) {
                    st->assigned += 1.0;
                    if (cf->quad_truth[q] == g) st->correct += 1.0;
                    else if (cf->quad_truth[q] >= 0) st->wrong_gate += 1.0;
                    else st->clutter += 1.0;
                }
            }
        }
        if (fused > 0) {
            ekf_inject_dx(e, dx_tot, q_old);
            e->blind_steps = 0;
            e->lockout_frames = 0;
        }
    }
    // Post-RANSAC: pick the LOWEST-RMS unmatched quad for the moving hoop (never greedy first-match!)
    if (e->dyn_gate_idx >= 0 && e->dyn_gate_idx < ng) {
        int already = 0;
        for (int q = 0; q < nq; q++) if (is_dyn_q[q]) already = 1;
        if (!already) {
            int best_dq = -1;
            float best_drms = 0.085f;
            Vec3 best_dp = e->dyn_pos;
            for (int q = 0; q < nq; q++) {
                if (!usable[q] || nvq[q] < 3) continue;
                if (accept && in_gate_h[best][q] >= 0) continue;
                Vec3 dp_c; float drms_c;
                if (ekf_solve_dyn_gate_uv(e, &gates[e->dyn_gate_idx], cam_pitch_nom_rad, obs_latency_nom,
                        cf->quad[q], cf->qvalid[q], &dp_c, &drms_c)) {
                    if (drms_c < best_drms) { best_drms = drms_c; best_dp = dp_c; best_dq = q; }
                }
            }
            if (best_dq >= 0) ekf_apply_dyn_gate_obs(e, best_dp, obs_latency_nom);
        }
    }
    if (st) {
        for (int q = 0; q < nq; q++) {
            st->pts += 1.0;
            if (cf->quad_truth[q] >= 0) st->true_pts += 1.0;
        }
    }
    if (!fused) {
        e->blind_steps++;
        int solid = 0;
        for (int q = 0; q < nq; q++) if (usable[q] && nvq[q] >= 3) solid++;
        if (solid > 0) {
            e->lockout_frames++;
            if (e->lockout_frames >= 3) {
                float qp = 0.08f * 0.08f, qv = 4.0f * qp;
                for (int c = 0; c < 3; c++) {
                    e->P[c][c] = fminf(e->P[c][c] + qp, 4.0f);
                    e->P[3 + c][3 + c] = fminf(e->P[3 + c][3 + c] + qv, 4.0f);
                }
            }
        }
    }
}

// --- Static 3D Room-Obstacle SDF Proximity (shared bit-for-bit between training & deployment) ---
#define FPV_MAX_OBSTACLES 16

typedef struct {
    float cx, cy, cz;
    float hx, hy, hz;
} FpvBox;

static inline void fpv_prox_accum_pt(Vec3 p, const float R[9], Vec3 q, float out6[6]) {
    float vx = q.x - p.x, vy = q.y - p.y, vz = q.z - p.z;
    float d2 = vx * vx + vy * vy + vz * vz;
    if (d2 < 1e-8f) {
        for (int k = 0; k < 6; k++) out6[k] = 1.0f;
        return;
    }
    float d = sqrtf(d2);
    float prox = expf(-d / 0.55f);
    if (prox < 1e-4f) return;
    float inv_d = 1.0f / d;
    float ux = vx * inv_d, uy = vy * inv_d, uz = vz * inv_d;
    float bx = R[0] * ux + R[3] * uy + R[6] * uz;
    float by = R[1] * ux + R[4] * uy + R[7] * uz;
    float bz = R[2] * ux + R[5] * uy + R[8] * uz;
    if (bx > 0.0f) out6[0] = fmaxf(out6[0], prox * bx); else out6[1] = fmaxf(out6[1], -prox * bx);
    if (by > 0.0f) out6[2] = fmaxf(out6[2], prox * by); else out6[3] = fmaxf(out6[3], -prox * by);
    if (bz > 0.0f) out6[4] = fmaxf(out6[4], prox * bz); else out6[5] = fmaxf(out6[5], -prox * bz);
}

static inline void fpv_compute_prox6(Vec3 p, const float R[9],
        const FpvBox* boxes, int n_boxes,
        float x_min, float x_max, float y_min, float y_max, float z_min, float z_max,
        float out6[6]) {
    for (int k = 0; k < 6; k++) out6[k] = 0.0f;
    // Room boundary planes (floor, ceiling, 4 walls)
    if (x_max > x_min) {
        fpv_prox_accum_pt(p, R, (Vec3){x_min, p.y, p.z}, out6);
        fpv_prox_accum_pt(p, R, (Vec3){x_max, p.y, p.z}, out6);
    }
    if (y_max > y_min) {
        fpv_prox_accum_pt(p, R, (Vec3){p.x, y_min, p.z}, out6);
        fpv_prox_accum_pt(p, R, (Vec3){p.x, y_max, p.z}, out6);
    }
    if (z_max > z_min) {
        fpv_prox_accum_pt(p, R, (Vec3){p.x, p.y, z_min}, out6);
        fpv_prox_accum_pt(p, R, (Vec3){p.x, p.y, z_max}, out6);
    }
    // Static 3D furniture / tabletop / pillar / doorway boxes
    for (int i = 0; i < n_boxes; i++) {
        const FpvBox* b = &boxes[i];
        Vec3 q = {
            fminf(fmaxf(p.x, b->cx - b->hx), b->cx + b->hx),
            fminf(fmaxf(p.y, b->cy - b->hy), b->cy + b->hy),
            fminf(fmaxf(p.z, b->cz - b->hz), b->cz + b->hz),
        };
        fpv_prox_accum_pt(p, R, q, out6);
    }
}

// Compute [0, 1] narrow-slot indicator for `gate` purely from the static room obstacle map:
// returns ~1.0 when solid pillars pinch BOTH left and right sides of the gate within +-0.22 m,
// giving the policy 3 m early warning to roll knife-edge BEFORE reaching the slot!
static inline float fpv_gate_slot_narrow(const Target* gate, const FpvBox* boxes, int n_boxes) {
    if (n_boxes <= 0 || fabsf(gate->normal.z) > 0.65f) return 0.0f;
    Vec3 gr = {gate->normal.y, -gate->normal.x, 0.0f};
    float rn = norm3(gr);
    if (rn < 1e-4f) return 0.0f;
    gr = scalmul3(gr, 1.0f / rn);
    float d_left = 1.0f, d_right = 1.0f;
    for (int i = 0; i < n_boxes; i++) {
        const FpvBox* b = &boxes[i];
        // Box must overlap gate height vertically and sit near the gate plane
        if (gate->pos.z < b->cz - b->hz || gate->pos.z > b->cz + b->hz) continue;
        Vec3 q = {
            fminf(fmaxf(gate->pos.x, b->cx - b->hx), b->cx + b->hx),
            fminf(fmaxf(gate->pos.y, b->cy - b->hy), b->cy + b->hy),
            gate->pos.z,
        };
        Vec3 d = sub3(q, gate->pos);
        float along_n = fabsf(dot3(d, gate->normal));
        if (along_n > 0.30f) continue;
        float along_r = dot3(d, gr);
        if (along_r < -0.02f) d_left = fminf(d_left, -along_r);
        else if (along_r > 0.02f) d_right = fminf(d_right, along_r);
    }
    if (d_left > 0.22f || d_right > 0.22f) return 0.0f;
    float avg_half = 0.5f * (d_left + d_right);
    return clampf((0.24f - avg_half) / 0.14f, 0.0f, 1.0f);
}
