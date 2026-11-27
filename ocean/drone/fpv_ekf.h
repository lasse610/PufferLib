#pragma once

// Direct-reprojection 8-state Visual-Inertial EKF for onboard analog FPV gate racing.
//
// State x[8] = [px, py, pz, vx, vy, vz, yaw_bias, thrust_scale].
// - Predicts at 100 Hz using ONLY nominal (un-randomized) airframe constants, nominal
//   commanded thrust/rates, and delayed 25 Hz CRSF ATTITUDE telemetry (roll/pitch +
//   slowly drifting gyro yaw).
// - Updates on delayed 60 Hz camera frames via scalar sequential Kalman updates directly
//   on the 2D pixel reprojection residuals (u_meas - u_pred, v_meas - v_pred) of all
//   visible gate corners. Zero matrix inversion, zero fronto-parallel PnP flip ambiguity,
//   and exact fixed-lag compensation for 30-50 ms analog capture latency.

#include <math.h>
#include <string.h>
#include "dronelib.h"

#define EKF_DIM 8
#define EKF_MAX_VIS_GATES 3
#define EKF_TAN_HFOV2 1.7320508f  // tan(60 deg) -> 120 deg HFOV
#define EKF_TAN_VFOV2 1.0913085f  // tan(47.5 deg) -> 95 deg VFOV

typedef struct {
    int count;
    int gate_id[EKF_MAX_VIS_GATES];
    float uv[EKF_MAX_VIS_GATES][8];
} EkfCamFrame;

typedef struct {
    float x[EKF_DIM];
    float P[EKF_DIM][EKF_DIM];
    float x_hist[DRONE_HIST][EKF_DIM];
    float rpy_hist[DRONE_HIST][3];
    float rpy_cur[3];         // current fused (roll, pitch, yaw_raw)
    float omega_est[3];       // estimated body rates from nominal command lag
    float crsf_ring[DRONE_HIST][3];
    int crsf_valid[DRONE_HIST];
    int crsf_phase;
    float yaw_drift_rate;     // rad/s true gyro yaw drift (randomized per episode)
    float yaw_drift_acc;      // accumulated gyro yaw drift (rad)
    EkfCamFrame cam_ring[DRONE_HIST];
    int ring_head;
    int blind_steps;
    float act_prev[4];
} FpvEkf;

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

// Body-to-world rotation matrix R = Rz(yaw) * Ry(pitch) * Rx(roll) in FLU,
// plus dR/dyaw for the yaw_bias Jacobian.
static inline void ekf_rpy_to_R(float roll, float pitch, float yaw, float R[9], float dR_dy[9]) {
    float cr = cosf(roll), sr = sinf(roll);
    float cp = cosf(pitch), sp = sinf(pitch);
    float cy = cosf(yaw), sy = sinf(yaw);
    // R = Rz(y) * Ry(p) * Rx(r)
    float m00 = cp,        m01 = sp * sr,            m02 = sp * cr;
    float m10 = 0.0f,      m11 = cr,                 m12 = -sr;
    float m20 = -sp,       m21 = cp * sr,            m22 = cp * cr;
    R[0] = cy * m00 - sy * m10; R[1] = cy * m01 - sy * m11; R[2] = cy * m02 - sy * m12;
    R[3] = sy * m00 + cy * m10; R[4] = sy * m01 + cy * m11; R[5] = sy * m02 + cy * m12;
    R[6] = m20;                 R[7] = m21;                 R[8] = m22;
    if (dR_dy != NULL) {
        dR_dy[0] = -sy * m00 - cy * m10; dR_dy[1] = -sy * m01 - cy * m11; dR_dy[2] = -sy * m02 - cy * m12;
        dR_dy[3] =  cy * m00 - sy * m10; dR_dy[4] =  cy * m01 - sy * m11; dR_dy[5] =  cy * m02 - sy * m12;
        dR_dy[6] = 0.0f;                 dR_dy[7] = 0.0f;                 dR_dy[8] = 0.0f;
    }
}

static inline float ekf_wrap_pi(float a) {
    while (a > (float)M_PI) a -= 2.0f * (float)M_PI;
    while (a < -(float)M_PI) a += 2.0f * (float)M_PI;
    return a;
}

static inline void ekf_reset(FpvEkf* e, const State* true_state, unsigned int* rng) {
    memset(e, 0, sizeof(FpvEkf));
    float r, p, y;
    ekf_quat_to_rpy(true_state->quat, &r, &p, &y);

    // Realistic startup uncertainty: ~5 cm pos, ~0.1 m/s vel, ~4 deg yaw, unknown thrust sag.
    e->x[0] = true_state->pos.x + 0.05f * rndn(rng);
    e->x[1] = true_state->pos.y + 0.05f * rndn(rng);
    e->x[2] = true_state->pos.z + 0.05f * rndn(rng);
    e->x[3] = true_state->vel.x + 0.10f * rndn(rng);
    e->x[4] = true_state->vel.y + 0.10f * rndn(rng);
    e->x[5] = true_state->vel.z + 0.10f * rndn(rng);
    e->x[6] = 0.07f * rndn(rng); // initial yaw bias error (~4 deg)
    e->x[7] = 1.0f;              // nominal thrust scale (unknown battery sag)

    float diag[EKF_DIM] = {
        0.08f * 0.08f, 0.08f * 0.08f, 0.08f * 0.08f,
        0.35f * 0.35f, 0.35f * 0.35f, 0.35f * 0.35f,
        0.12f * 0.12f, 0.18f * 0.18f,
    };
    for (int i = 0; i < EKF_DIM; i++) e->P[i][i] = diag[i];

    e->rpy_cur[0] = r;
    e->rpy_cur[1] = p;
    e->rpy_cur[2] = y;
    e->crsf_phase = (int)(rand_r(rng) % 4u);
    e->yaw_drift_rate = rndf(-0.045f, 0.045f, rng); // +-2.6 deg/s gyro yaw drift
    e->yaw_drift_acc = 0.0f;

    for (int h = 0; h < DRONE_HIST; h++) {
        memcpy(e->x_hist[h], e->x, sizeof(e->x));
        memcpy(e->rpy_hist[h], e->rpy_cur, sizeof(e->rpy_cur));
        memcpy(e->crsf_ring[h], e->rpy_cur, sizeof(e->rpy_cur));
        e->crsf_valid[h] = 1;
        e->cam_ring[h].count = 0;
    }
}

// Predict 1 step (ACTION_DT = 10 ms) using nominal physics + 25 Hz delayed CRSF attitude.
static inline void ekf_predict(FpvEkf* e, const DroneProfile* prof, float ctbr_max_thrust,
        int action_mode, float max_rate, float angle_limit_rad, float angle_kp,
        const float cmd[4], const State* true_state, int step_idx, unsigned int* rng) {
    const float dt = ACTION_DT;

    // 1. Sample 25 Hz CRSF ATTITUDE telemetry into delayed ring (20 ms delay = 2 ticks).
    e->yaw_drift_acc += e->yaw_drift_rate * dt;
    int head = e->ring_head;
    if (((step_idx + e->crsf_phase) % 4) == 0) {
        float r, p, y;
        ekf_quat_to_rpy(true_state->quat, &r, &p, &y);
        e->crsf_ring[head][0] = r + 0.026f * rndn(rng); // ~1.5 deg accel/AHRS noise
        e->crsf_ring[head][1] = p + 0.026f * rndn(rng);
        e->crsf_ring[head][2] = ekf_wrap_pi(y + e->yaw_drift_acc + 0.015f * rndn(rng));
        e->crsf_valid[head] = 1;
    } else {
        e->crsf_valid[head] = 0;
    }

    // 2. Propagate body rates & attitude at 100 Hz between CRSF packets using nominal commands.
    float wx_cmd, wy_cmd, wz_cmd = cmd[3] * max_rate;
    if (action_mode == 2) { // ACTION_ANGLE
        wx_cmd = clampf(angle_kp * (cmd[1] * angle_limit_rad - e->rpy_cur[0]), -max_rate, max_rate);
        wy_cmd = clampf(angle_kp * (cmd[2] * angle_limit_rad - e->rpy_cur[1]), -max_rate, max_rate);
    } else {
        wx_cmd = cmd[1] * max_rate;
        wy_cmd = cmd[2] * max_rate;
    }
    const float alpha_w = 0.28f; // ~30 ms rate loop rise time
    e->omega_est[0] += alpha_w * (wx_cmd - e->omega_est[0]);
    e->omega_est[1] += alpha_w * (wy_cmd - e->omega_est[1]);
    e->omega_est[2] += alpha_w * (wz_cmd - e->omega_est[2]);
    e->rpy_cur[0] = clampf(e->rpy_cur[0] + e->omega_est[0] * dt, -1.45f, 1.45f);
    e->rpy_cur[1] = clampf(e->rpy_cur[1] + e->omega_est[1] * dt, -1.45f, 1.45f);
    e->rpy_cur[2] = ekf_wrap_pi(e->rpy_cur[2] + e->omega_est[2] * dt);

    // Fuse delayed CRSF ATTITUDE packet (arrives 2 ticks = 20 ms after FC sampled it).
    int csrc = (head - 2 + DRONE_HIST) % DRONE_HIST;
    if (e->crsf_valid[csrc]) {
        // Blend toward CRSF attitude (compensates roll/pitch drift completely; yaw drift
        // is tracked by x[6] = yaw_bias during camera updates).
        float dr = e->crsf_ring[csrc][0] - e->rpy_hist[csrc][0];
        float dp = e->crsf_ring[csrc][1] - e->rpy_hist[csrc][1];
        float dy = ekf_wrap_pi(e->crsf_ring[csrc][2] - e->rpy_hist[csrc][2]);
        e->rpy_cur[0] = clampf(e->rpy_cur[0] + 0.65f * dr, -1.45f, 1.45f);
        e->rpy_cur[1] = clampf(e->rpy_cur[1] + 0.65f * dp, -1.45f, 1.45f);
        e->rpy_cur[2] = ekf_wrap_pi(e->rpy_cur[2] + 0.65f * dy);
        for (int h = 0; h < DRONE_HIST; h++) {
            e->rpy_hist[h][0] = clampf(e->rpy_hist[h][0] + 0.65f * dr, -1.45f, 1.45f);
            e->rpy_hist[h][1] = clampf(e->rpy_hist[h][1] + 0.65f * dp, -1.45f, 1.45f);
            e->rpy_hist[h][2] = ekf_wrap_pi(e->rpy_hist[h][2] + 0.65f * dy);
        }
    }

    // 3. Nominal thrust-to-weight ratio from cmd[0] (identical formula to ctbr_motor_rpms).
    float t_hover = prof->mass * BASE_GRAVITY;
    float t_max = 4.0f * prof->k_thrust * prof->max_rpm * prof->max_rpm;
    if (ctbr_max_thrust > 0.0f && ctbr_max_thrust * t_hover < t_max)
        t_max = ctbr_max_thrust * t_hover;
    float thrust = cmd[0] >= 0.0f ? t_hover + cmd[0] * (t_max - t_hover)
                                  : t_hover * (1.0f + cmd[0]);
    float f_nom = thrust / prof->mass; // m/s^2 specific thrust along body +z

    float R[9];
    float yaw_e = ekf_wrap_pi(e->rpy_cur[2] - e->x[6]);
    ekf_rpy_to_R(e->rpy_cur[0], e->rpy_cur[1], yaw_e, R, NULL);
    float zx = R[2], zy = R[5], zz = R[8];
    float drag_k = prof->b_drag / prof->mass;

    float ax = zx * f_nom * e->x[7] - drag_k * e->x[3];
    float ay = zy * f_nom * e->x[7] - drag_k * e->x[4];
    float az = zz * f_nom * e->x[7] - BASE_GRAVITY - drag_k * e->x[5];

    e->x[0] = clampf(e->x[0] + e->x[3] * dt + 0.5f * ax * dt * dt, -10.0f, 10.0f);
    e->x[1] = clampf(e->x[1] + e->x[4] * dt + 0.5f * ay * dt * dt, -10.0f, 10.0f);
    e->x[2] = clampf(e->x[2] + e->x[5] * dt + 0.5f * az * dt * dt, -2.0f, 6.0f);
    e->x[3] = clampf(e->x[3] + ax * dt, -prof->max_vel, prof->max_vel);
    e->x[4] = clampf(e->x[4] + ay * dt, -prof->max_vel, prof->max_vel);
    e->x[5] = clampf(e->x[5] + az * dt, -prof->max_vel, prof->max_vel);

    // 4. Covariance propagation P = F P F^T + Q (sparse F: only pos+=vel*dt and vel+=z*f_nom*dt*b).
    float fx = zx * f_nom * dt, fy = zy * f_nom * dt, fz = zz * f_nom * dt;
    float FP[EKF_DIM][EKF_DIM];
    for (int j = 0; j < EKF_DIM; j++) {
        FP[0][j] = e->P[0][j] + dt * e->P[3][j];
        FP[1][j] = e->P[1][j] + dt * e->P[4][j];
        FP[2][j] = e->P[2][j] + dt * e->P[5][j];
        FP[3][j] = e->P[3][j] + fx * e->P[7][j];
        FP[4][j] = e->P[4][j] + fy * e->P[7][j];
        FP[5][j] = e->P[5][j] + fz * e->P[7][j];
        FP[6][j] = e->P[6][j];
        FP[7][j] = e->P[7][j];
    }
    const float q_diag[EKF_DIM] = {
        0.002f * 0.002f, 0.002f * 0.002f, 0.002f * 0.002f,
        0.09f * 0.09f,   0.09f * 0.09f,   0.09f * 0.09f,
        0.0025f * 0.0025f, 0.004f * 0.004f,
    };
    for (int i = 0; i < EKF_DIM; i++) {
        e->P[i][0] = FP[i][0] + dt * FP[i][3];
        e->P[i][1] = FP[i][1] + dt * FP[i][4];
        e->P[i][2] = FP[i][2] + dt * FP[i][5];
        e->P[i][3] = FP[i][3] + fx * FP[i][7];
        e->P[i][4] = FP[i][4] + fy * FP[i][7];
        e->P[i][5] = FP[i][5] + fz * FP[i][7];
        e->P[i][6] = FP[i][6];
        e->P[i][7] = FP[i][7];
        e->P[i][i] += q_diag[i];
        if (e->P[i][i] > 4.0f) e->P[i][i] = 4.0f;
    }

    memcpy(e->x_hist[head], e->x, sizeof(e->x));
    memcpy(e->rpy_hist[head], e->rpy_cur, sizeof(e->rpy_cur));
}

// Delayed scalar reprojection EKF update from the camera frame captured obs_latency ago.
static inline void ekf_update_cam(FpvEkf* e, const Target* gates, int num_gates,
        float cam_pitch_nom_rad, int obs_latency_true, int obs_latency_nom) {
    int cidx = (e->ring_head - obs_latency_true + DRONE_HIST) % DRONE_HIST;
    const EkfCamFrame* cf = &e->cam_ring[cidx];
    if (cf->count <= 0) {
        e->blind_steps++;
        return;
    }

    int hidx = (e->ring_head - obs_latency_nom + DRONE_HIST) % DRONE_HIST;
    float r_old = e->rpy_hist[hidx][0];
    float p_old_a = e->rpy_hist[hidx][1];
    float yaw_raw_old = e->rpy_hist[hidx][2];
    float cp = cosf(cam_pitch_nom_rad), sp = sinf(cam_pitch_nom_rad);

    // Body -> cam matrix R_bc: row0=(0,-1,0), row1=(sp,0,-cp), row2=(cp,0,sp)
    float dx_tot[EKF_DIM] = {0};
    const float R_var = 0.055f * 0.055f; // covers ~4-5 px noise + 2-3 deg mount/roll/pitch err
    int used = 0;

    for (int g = 0; g < cf->count; g++) {
        int gid = cf->gate_id[g];
        if (gid < 0 || gid >= num_gates) continue;
        const Target* gate = &gates[gid];
        Vec3 right, up;
        // Orthonormal gate axes (matches fpv_gate_axes)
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
        right = rvec; up = uvec;

        float gr = gate->radius;
        Vec3 corners[4] = {
            add3(sub3(gate->pos, scalmul3(right, gr)), scalmul3(up, gr)),
            add3(add3(gate->pos, scalmul3(right, gr)), scalmul3(up, gr)),
            sub3(add3(gate->pos, scalmul3(right, gr)), scalmul3(up, gr)),
            sub3(sub3(gate->pos, scalmul3(right, gr)), scalmul3(up, gr)),
        };

        for (int k = 0; k < 4; k++) {
            // Only fuse corners genuinely inside the camera image (never out-of-frame clamped values).
            float um = cf->uv[g][2 * k];
            float vm = cf->uv[g][2 * k + 1];
            if (fabsf(um) > 0.98f || fabsf(vm) > 0.98f) continue;

            float px = e->x_hist[hidx][0] + dx_tot[0];
            float py = e->x_hist[hidx][1] + dx_tot[1];
            float pz = e->x_hist[hidx][2] + dx_tot[2];
            float yb = e->x_hist[hidx][6] + dx_tot[6];
            float yaw_old = ekf_wrap_pi(yaw_raw_old - yb);

            float R[9], dR[9];
            ekf_rpy_to_R(r_old, p_old_a, yaw_old, R, dR);

            // R_cw = R_bc * R^T (world -> cam)
            // Row 0 of R_bc is (0, -1, 0) -> -col1(R) = (-R[1], -R[4], -R[7])
            // Row 1 of R_bc is (sp, 0, -cp) -> sp*col0(R) - cp*col2(R)
            // Row 2 of R_bc is (cp, 0, sp)  -> cp*col0(R) + sp*col2(R)
            float Rcw[9] = {
                -R[1], -R[4], -R[7],
                sp * R[0] - cp * R[2], sp * R[3] - cp * R[5], sp * R[6] - cp * R[8],
                cp * R[0] + sp * R[2], cp * R[3] + sp * R[5], cp * R[6] + sp * R[8],
            };
            float dpx = corners[k].x - px;
            float dpy = corners[k].y - py;
            float dpz = corners[k].z - pz;
            float pcx = Rcw[0] * dpx + Rcw[1] * dpy + Rcw[2] * dpz;
            float pcy = Rcw[3] * dpx + Rcw[4] * dpy + Rcw[5] * dpz;
            float pcz = Rcw[6] * dpx + Rcw[7] * dpy + Rcw[8] * dpz;
            if (pcz < 0.15f) continue;

            float inv_z = 1.0f / pcz;
            float up_p = (pcx * inv_z) / EKF_TAN_HFOV2;
            float vp_p = (pcy * inv_z) / EKF_TAN_VFOV2;
            float ru = um - up_p;
            float rv = vm - vp_p;
            float gate_lim = e->blind_steps > 15 ? 1.5f : 0.65f;
            if (fabsf(ru) > gate_lim || fabsf(rv) > gate_lim) continue;

            // d(pc)/d(yaw_bias) = -(R_bc * dR^T * dp)
            float dRcw[9] = {
                -dR[1], -dR[4], -dR[7],
                sp * dR[0] - cp * dR[2], sp * dR[3] - cp * dR[5], sp * dR[6] - cp * dR[8],
                cp * dR[0] + sp * dR[2], cp * dR[3] + sp * dR[5], cp * dR[6] + sp * dR[8],
            };
            float dpc_yb[3] = {
                -(dRcw[0] * dpx + dRcw[1] * dpy + dRcw[2] * dpz),
                -(dRcw[3] * dpx + dRcw[4] * dpy + dRcw[5] * dpz),
                -(dRcw[6] * dpx + dRcw[7] * dpy + dRcw[8] * dpz),
            };

            float ju0 = inv_z / EKF_TAN_HFOV2, ju2 = -(pcx * inv_z * inv_z) / EKF_TAN_HFOV2;
            float jv1 = inv_z / EKF_TAN_VFOV2, jv2 = -(pcy * inv_z * inv_z) / EKF_TAN_VFOV2;

            float h_rows[2][EKF_DIM];
            memset(h_rows, 0, sizeof(h_rows));
            for (int c = 0; c < 3; c++) {
                h_rows[0][c] = -(ju0 * Rcw[c] + ju2 * Rcw[6 + c]);
                h_rows[1][c] = -(jv1 * Rcw[3 + c] + jv2 * Rcw[6 + c]);
            }
            h_rows[0][6] = ju0 * dpc_yb[0] + ju2 * dpc_yb[2];
            h_rows[1][6] = jv1 * dpc_yb[1] + jv2 * dpc_yb[2];

            float res_v[2] = {ru, rv};
            for (int r = 0; r < 2; r++) {
                float Ph[EKF_DIM];
                float S = R_var;
                for (int i = 0; i < EKF_DIM; i++) {
                    float sum = 0.0f;
                    // Only cols 0,1,2,6 of h_rows are nonzero!
                    sum = e->P[i][0] * h_rows[r][0] + e->P[i][1] * h_rows[r][1] +
                          e->P[i][2] * h_rows[r][2] + e->P[i][6] * h_rows[r][6];
                    Ph[i] = sum;
                }
                S += h_rows[r][0] * Ph[0] + h_rows[r][1] * Ph[1] +
                     h_rows[r][2] * Ph[2] + h_rows[r][6] * Ph[6];
                if (S < 1e-8f) continue;
                float invS = 1.0f / S;
                for (int i = 0; i < EKF_DIM; i++) {
                    float Ki = Ph[i] * invS;
                    dx_tot[i] += Ki * res_v[r];
                    for (int j = 0; j < EKF_DIM; j++) {
                        e->P[i][j] -= Ki * Ph[j];
                    }
                }
            }
            used++;
        }
    }

    if (used > 0) {
        // Clamp per-frame innovation step so outlier frames never shock the policy.
        for (int i = 0; i < 3; i++) dx_tot[i] = clampf(dx_tot[i], -0.4f, 0.4f);
        for (int i = 3; i < 6; i++) dx_tot[i] = clampf(dx_tot[i], -1.5f, 1.5f);
        dx_tot[6] = clampf(dx_tot[6], -0.25f, 0.25f);
        dx_tot[7] = clampf(dx_tot[7], -0.15f, 0.15f);

        for (int i = 0; i < EKF_DIM; i++) {
            e->x[i] += dx_tot[i];
            if (e->P[i][i] < 1e-5f) e->P[i][i] = 1e-5f;
            if (e->P[i][i] > 4.0f) e->P[i][i] = 4.0f;
            for (int j = i + 1; j < EKF_DIM; j++) {
                float sym = 0.5f * (e->P[i][j] + e->P[j][i]);
                e->P[i][j] = e->P[j][i] = sym;
            }
        }
        e->x[0] = clampf(e->x[0], -10.0f, 10.0f);
        e->x[1] = clampf(e->x[1], -10.0f, 10.0f);
        e->x[2] = clampf(e->x[2], -2.0f, 6.0f);
        e->x[6] = ekf_wrap_pi(e->x[6]);
        e->x[7] = clampf(e->x[7], 0.65f, 1.45f);
        // Fixed-lag history shift so subsequent delayed updates don't double-count!
        for (int h = 0; h < DRONE_HIST; h++) {
            e->x_hist[h][0] += dx_tot[0];
            e->x_hist[h][1] += dx_tot[1];
            e->x_hist[h][2] += dx_tot[2];
            e->x_hist[h][6] = ekf_wrap_pi(e->x_hist[h][6] + dx_tot[6]);
        }
        e->blind_steps = 0;
    } else {
        e->blind_steps++;
    }
}
