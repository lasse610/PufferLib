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

#define EKF_MAX_GATES 6
#define EKF_DRAG 11  // online quadratic aerodynamic drag cd2 (N/(m/s)^2)
#define EKF_GATE0 12 // first gate-offset state: gate g offset at EKF_GATE0 + 3 g (x, y, z)
#ifndef EKF_MAP_REFINE
#define EKF_MAP_REFINE 1 // estimate gate map position offsets online
#endif
#define EKF_DIM (EKF_MAP_REFINE ? (EKF_GATE0 + 3 * EKF_MAX_GATES) : EKF_GATE0)
        // pos3, vel3, yaw_bias, thrust_scale, cam mount3, quad_drag1 [, gate map 3*6]
#define EKF_MAP_SIGMA0 0.03f // m, prior std of the measured gate map (per axis)
#ifndef EKF_MOUNT_CAL
#define EKF_MOUNT_CAL 1 // estimate the camera mount offsets (states 8-10) online
#endif
#ifndef EKF_DRAG_CAL
#define EKF_DRAG_CAL 1 // estimate quadratic duct drag (state 11) online
#endif
#define EKF_DRAG_INIT 0.0015f  // N/(m/s)^2 gentle prior mean (realistic 65 mm frontal drag)
#define EKF_DRAG_SIGMA0 0.004f // N/(m/s)^2 prior std (smoothly adapts to 0..0.015 without destabilizing!)
#define EKF_Q_DRAG 0.00003f    // slow random walk per tick
#define EKF_MOUNT_SIGMA0 0.035f // rad, mounting tolerance prior (~2 deg)
#define EKF_Q_MOUNT 0.00002f    // rad per tick (mount is rigid; allows slow settling)
#define EKF_PITCH_LIM 1.50f // rad; ZYX Euler pitch kept off +-90 deg (roll wraps freely)
#ifndef EKF_CRSF_GAIN
#define EKF_CRSF_GAIN 0.65f // blend gain for delayed CRSF attitude packets
#endif
#ifndef EKF_DPOS_CLAMP
#define EKF_DPOS_CLAMP 0.4f  // max position correction from one camera frame (m)
#endif
#ifndef EKF_QUAD_R_STD
#define EKF_QUAD_R_STD 0.055f // quad-mode measurement std (normalized image units)
#endif
#ifndef EKF_THR_SIGMA0
#define EKF_THR_SIGMA0 0.06f // initial thrust-scale std (airframe thrust/mass spread ~ +-6%)
#endif
#ifndef EKF_Q_THR
#define EKF_Q_THR 0.001f  // per-step thrust-scale random walk (battery sag is slow)
#endif
#ifndef EKF_Q_VEL
#define EKF_Q_VEL 0.09f   // per-step velocity process noise std (m/s)
#endif
#define EKF_MAX_VIS_GATES 3
#define EKF_TAN_HFOV2 1.7320508f  // tan(60 deg) -> 120 deg HFOV
#define EKF_TAN_VFOV2 1.0913085f  // tan(47.5 deg) -> 95 deg VFOV

#define EKF_MAX_PTS 40
#define EKF_MAX_QUADS 12
#define EKF_MAX_ASSOC_CORNERS 64

typedef struct {
    int count;
    int gate_id[EKF_MAX_VIS_GATES];
    float uv[EKF_MAX_VIS_GATES][8];
    // Unlabeled detector output (fpv_det_mode == 1): bare corner points with no gate
    // identity. pt_truth is simulation ground truth for diagnostics ONLY (gate*4+corner,
    // -1 = clutter false positive, -2 = floor reflection); the EKF never reads it.
    int npts;
    float pts[EKF_MAX_PTS][2];
    int pt_truth[EKF_MAX_PTS];
    // Quad detector output (fpv_det_mode == 2): glowing square outlines, 4 corners in image
    // order (sorted by angle around the centroid), with a per-corner valid mask (clipped by
    // the frame edge or missed). quad_truth is diagnostics only (gate id, -1 clutter, -2 reflection).
    int nquads;
    float quad[EKF_MAX_QUADS][8];
    int qvalid[EKF_MAX_QUADS][4];
    int quad_truth[EKF_MAX_QUADS];
    // Color-coded gates (fpv_color_gates): detector's gate id read from the LED color, or -1
    // if the outline has no recognizable gate color. Flipped (upside-down) color order marks a
    // floor reflection, which the detector drops before this point.
    int quad_color[EKF_MAX_QUADS];
    int quad_ctruth[EKF_MAX_QUADS][4]; // diagnostics: true gate corner index of each slot
    int has_frame;                     // a camera frame was captured on this tick
} EkfCamFrame;

// Data-association diagnostics accumulated by ekf_update_cam_unlabeled.
typedef struct {
    double pts;         // detected points offered to the EKF
    double true_pts;    // of which real gate corners
    double assigned;    // points matched to a map corner and fused
    double correct;     // matched to the right gate corner
    double wrong_gate;  // matched to a corner of the wrong gate / wrong corner
    double clutter;     // false positive or reflection that got fused
    double ambiguous;   // rejected because two map corners fit about equally well
    double wrong_corner; // right gate but wrong corner correspondence (quad mode)
} EkfAssocStats;

// Per-update diagnostics (simulation analysis only; uses ground-truth labels, never fed back).
enum { EKF_Q_NONE = 0, EKF_Q_FEW_CORNERS, EKF_Q_TOO_SMALL, EKF_Q_NO_FIT, EKF_Q_AMBIG, EKF_Q_DECOY,
       EKF_Q_TAKEN, EKF_Q_SCALAR, EKF_Q_UNCONFIRMED, EKF_Q_FUSED_OK, EKF_Q_FUSED_WRONG, EKF_Q_NCODES };
typedef struct {
    int frame;                 // a camera frame was processed this tick
    int true_avail;            // real gate outlines in the frame
    int outcome[EKF_Q_NCODES]; // outcome counts for real gate outlines
    int fused_clutter;         // clutter / reflection outlines that got fused
    float true_fit_ratio;      // min over NO_FIT real outlines of (correct-hyp cost / gate)
    int reloc;                 // re-localization fired this tick
} EkfFrameDiag;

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
    int relocs;               // number of re-localizations (diagnostics)
    int lockout_frames;       // consecutive frames whose solid outlines all failed to fit
    // Shadow actuator: nominal rate controller + mixer + first-order motor lag, driven by the
    // commands we sent, so predicted thrust includes ESC idle, airmode desaturation and lag.
    float sh_rpm[4];
    float sh_ix, sh_iy, sh_iz, sh_pwx, sh_pwy, sh_pwz;
    float sh_fnom;           // last predicted specific thrust (diagnostics)
    float sh_w[3];           // shadow body rates (rotational twin)
    int map_track;           // track id the gate-offset states belong to (map persistence)
    int crsf_age;            // ticks since the last CRSF attitude fusion (diagnostics)
    float cmd_model[4];      // expected applied command (latency-averaged, FC-smoothed); 0 at spawn
    float cand_dx[16][3];     // per-gate pending (unconfirmed) large correction
    int cand_cnt[16], cand_age[16];
    EkfFrameDiag diag;
    float act_prev[4];
    // EKF-triggered gate transitions (fpv_ekf_gate_switch = 1) + realistic AHRS high-G bias
    int ekf_gate_idx;
    int ekf_approached;
    Vec3 ekf_prev_pos;
    Vec3 true_prev_vel;
    Vec3 ahrs_up;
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

static inline void ekf_reset(FpvEkf* e, const State* true_state, unsigned int* rng, float thr_prior) {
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
    e->x[7] = thr_prior > 0.0f ? thr_prior : 1.0f; // hover-calibrated thrust scale, or nominal
    for (int i = 8; i < EKF_DIM; i++) e->x[i] = 0.0f; // mount offsets + drag + gate map offsets
    e->x[EKF_DRAG] = EKF_DRAG_CAL ? EKF_DRAG_INIT : 0.0f;

    float ms2 = EKF_MOUNT_CAL ? EKF_MOUNT_SIGMA0 * EKF_MOUNT_SIGMA0 : 1e-12f;
    float ds2 = EKF_DRAG_CAL ? EKF_DRAG_SIGMA0 * EKF_DRAG_SIGMA0 : 1e-12f;
    float diag[EKF_DIM] = {
        0.08f * 0.08f, 0.08f * 0.08f, 0.08f * 0.08f,
        0.35f * 0.35f, 0.35f * 0.35f, 0.35f * 0.35f,
        0.12f * 0.12f, EKF_THR_SIGMA0 * EKF_THR_SIGMA0,
        ms2, ms2, ms2, ds2,
    };
    for (int i = EKF_GATE0; i < EKF_DIM; i++)
        diag[i] = EKF_MAP_REFINE ? EKF_MAP_SIGMA0 * EKF_MAP_SIGMA0 : 1e-12f;
    if (thr_prior > 0.0f) diag[7] = 0.02f * 0.02f;
    for (int i = 0; i < EKF_DIM; i++) e->P[i][i] = diag[i];

    e->rpy_cur[0] = r;
    e->rpy_cur[1] = p;
    e->rpy_cur[2] = y;
    for (int m = 0; m < 4; m++) e->sh_rpm[m] = -1.0f; // initialized to hover on first predict
    e->crsf_phase = (int)(rand_r(rng) % 4u);
    e->yaw_drift_rate = rndf(-0.045f, 0.045f, rng); // +-2.6 deg/s gyro yaw drift
    e->yaw_drift_acc = 0.0f;
    e->ekf_prev_pos = (Vec3){e->x[0], e->x[1], e->x[2]};
    e->true_prev_vel = true_state->vel;
    e->ahrs_up = (Vec3){0.0f, 0.0f, 1.0f};

    for (int h = 0; h < DRONE_HIST; h++) {
        memcpy(e->x_hist[h], e->x, sizeof(e->x));
        memcpy(e->rpy_hist[h], e->rpy_cur, sizeof(e->rpy_cur));
        memcpy(e->crsf_ring[h], e->rpy_cur, sizeof(e->rpy_cur));
        e->crsf_valid[h] = 1;
        e->cam_ring[h].count = 0;
    }
}

// Predict 1 step (ACTION_DT = 10 ms) using nominal physics + 25 Hz delayed CRSF attitude.
#ifndef EKF_ROT_TWIN
#define EKF_ROT_TWIN 0
#endif
#ifndef EKF_SHADOW_THRUST
#define EKF_SHADOW_THRUST 1
#endif
// Optional CRSF telemetry stress overrides (defaults = 25 Hz, 20 ms delay, no high-G AHRS bias).
static __thread int g_crsf_div = 4;
static __thread int g_crsf_delay = 2;
static __thread float g_crsf_acc_bias = 0.0f;

static inline void ekf_predict(FpvEkf* e, const DroneProfile* prof, float ctbr_max_thrust,
        int action_mode, float max_rate, float angle_limit_rad, float angle_kp,
        const float cmd[4], const State* true_state, int step_idx, unsigned int* rng,
        const CtbrConfig* ccfg_nom) {
    const float dt = ACTION_DT;

    // 1. Sample CRSF ATTITUDE telemetry into delayed ring (default 25 Hz, 20 ms delay).
    // When g_crsf_acc_bias > 0, simulate Betaflight's complementary/Mahony AHRS drifting
    // its gravity estimate toward specific force (a_world + g) during sustained high-G turns.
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
    int head = e->ring_head;
    if (g_crsf_div > 0 && ((step_idx + e->crsf_phase) % g_crsf_div) == 0) {
        float r, p, y;
        ekf_quat_to_rpy(true_state->quat, &r, &p, &y);
        if (g_crsf_acc_bias > 0.0f) {
            Vec3 ub = quat_rotate(quat_inverse(true_state->quat), e->ahrs_up);
            p = -asinf(clampf(ub.x, -1.0f, 1.0f));
            r = atan2f(ub.y, ub.z);
        }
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
    // Shadow actuator (nominal rate controller + mixer + motor lag [+ rigid-body rotation]).
    float f_shadow = -1.0f;
    if (EKF_SHADOW_THRUST && ccfg_nom != NULL && action_mode != 0) {
        if (e->sh_rpm[0] < 0.0f) {
            float hover = sqrtf(prof->mass * BASE_GRAVITY / (4.0f * ccfg_nom->k_thrust));
            for (int m = 0; m < 4; m++) e->sh_rpm[m] = hover;
            e->sh_ix = e->sh_iy = e->sh_iz = 0.0f;
            e->sh_pwx = e->omega_est[0]; e->sh_pwy = e->omega_est[1]; e->sh_pwz = e->omega_est[2];
            for (int k = 0; k < 3; k++) e->sh_w[k] = e->omega_est[k];
        }
        float a[4] = {cmd[0], wx_cmd / max_rate, wy_cmd / max_rate, wz_cmd / max_rate};
        float tsum = 0.0f;
        float inv_tau = 1.0f / fmaxf(prof->k_mot, 1e-4f);
        for (int sub = 0; sub < ACTION_SUBSTEPS; sub++) {
            float tgt[4];
            const float* wm = EKF_ROT_TWIN ? e->sh_w : e->omega_est;
            ctbr_motor_rpms(ccfg_nom, a, wm[0], wm[1], wm[2],
                &e->sh_ix, &e->sh_iy, &e->sh_iz, &e->sh_pwx, &e->sh_pwy, &e->sh_pwz, tgt);
            float th = 0.0f, T[4];
            for (int m = 0; m < 4; m++) {
                e->sh_rpm[m] += (tgt[m] - e->sh_rpm[m]) * fminf(1.0f, DT * inv_tau);
                T[m] = ccfg_nom->k_thrust * e->sh_rpm[m] * e->sh_rpm[m];
                th += T[m];
            }
            tsum += th;
            if (EKF_ROT_TWIN) { // nominal rigid-body rotation (same equations as physics.h)
                float af = prof->arm_len * 0.70710678f;
                float w0 = e->sh_w[0], w1 = e->sh_w[1], w2 = e->sh_w[2];
                float tx = af * ((T[2] + T[3]) - (T[0] + T[1])) - prof->k_ang_damp * w0 + (prof->iyy - prof->izz) * w1 * w2;
                float ty = af * ((T[1] + T[2]) - (T[0] + T[3])) - prof->k_ang_damp * w1 + (prof->izz - prof->ixx) * w2 * w0;
                float tz = prof->k_drag * (-T[0] + T[1] - T[2] + T[3]) - prof->k_ang_damp * w2 + (prof->ixx - prof->iyy) * w0 * w1;
                e->sh_w[0] += DT * tx / prof->ixx;
                e->sh_w[1] += DT * ty / prof->iyy;
                e->sh_w[2] += DT * tz / prof->izz;
            }
        }
        f_shadow = (tsum / (float)ACTION_SUBSTEPS) / prof->mass;
    }
    if (EKF_ROT_TWIN && f_shadow > 0.0f) {
        for (int k = 0; k < 3; k++) e->omega_est[k] = e->sh_w[k];
    } else {
        const float alpha_w = 0.28f; // ~30 ms rate loop rise time
        e->omega_est[0] += alpha_w * (wx_cmd - e->omega_est[0]);
        e->omega_est[1] += alpha_w * (wy_cmd - e->omega_est[1]);
        e->omega_est[2] += alpha_w * (wz_cmd - e->omega_est[2]);
    }
#ifndef EKF_EULER_KINEMATICS
#define EKF_EULER_KINEMATICS 1
#endif
    if (EKF_EULER_KINEMATICS) {
        // Body rates (p, q, r) -> ZYX Euler-angle rates. Treating body rates as Euler rates is
        // only valid near level; at 30-50 deg tilt with yaw rate it leaks yaw into roll/pitch.
        float ph = e->rpy_cur[0], th = e->rpy_cur[1];
        float sph = sinf(ph), cph = cosf(ph), cth = fmaxf(cosf(th), 0.15f), tth = sinf(th) / cth;
        float p_ = e->omega_est[0], q_ = e->omega_est[1], r_ = e->omega_est[2];
        float dph = p_ + (q_ * sph + r_ * cph) * tth;
        float dth = q_ * cph - r_ * sph;
        float dps = (q_ * sph + r_ * cph) / cth;
        // Roll wraps (FPV quads bank past 90 deg in tight turns); pitch stays off the ZYX
        // singularity at +-90 deg.
        e->rpy_cur[0] = ekf_wrap_pi(ph + dph * dt);
        e->rpy_cur[1] = clampf(th + dth * dt, -EKF_PITCH_LIM, EKF_PITCH_LIM);
        e->rpy_cur[2] = ekf_wrap_pi(e->rpy_cur[2] + dps * dt);
    } else {
        e->rpy_cur[0] = ekf_wrap_pi(e->rpy_cur[0] + e->omega_est[0] * dt);
        e->rpy_cur[1] = clampf(e->rpy_cur[1] + e->omega_est[1] * dt, -EKF_PITCH_LIM, EKF_PITCH_LIM);
        e->rpy_cur[2] = ekf_wrap_pi(e->rpy_cur[2] + e->omega_est[2] * dt);
    }

    // Fuse delayed CRSF ATTITUDE packet (default 2 ticks = 20 ms after FC sampled it).
    int cdel = g_crsf_delay < 0 ? 0 : (g_crsf_delay >= DRONE_HIST ? DRONE_HIST - 1 : g_crsf_delay);
    int csrc = (head - cdel + DRONE_HIST) % DRONE_HIST;
    e->crsf_age++;
    if (g_crsf_div > 0 && e->crsf_valid[csrc]) {
        e->crsf_age = 0;
        // Blend toward CRSF attitude (compensates roll/pitch drift completely; yaw drift
        // is tracked by x[6] = yaw_bias during camera updates).
        float dr = ekf_wrap_pi(e->crsf_ring[csrc][0] - e->rpy_hist[csrc][0]);
        float dp = e->crsf_ring[csrc][1] - e->rpy_hist[csrc][1];
        float dy = ekf_wrap_pi(e->crsf_ring[csrc][2] - e->rpy_hist[csrc][2]);
        e->rpy_cur[0] = ekf_wrap_pi(e->rpy_cur[0] + EKF_CRSF_GAIN * dr);
        e->rpy_cur[1] = clampf(e->rpy_cur[1] + EKF_CRSF_GAIN * dp, -EKF_PITCH_LIM, EKF_PITCH_LIM);
        e->rpy_cur[2] = ekf_wrap_pi(e->rpy_cur[2] + EKF_CRSF_GAIN * dy);
        for (int h = 0; h < DRONE_HIST; h++) {
            e->rpy_hist[h][0] = ekf_wrap_pi(e->rpy_hist[h][0] + EKF_CRSF_GAIN * dr);
            e->rpy_hist[h][1] = clampf(e->rpy_hist[h][1] + EKF_CRSF_GAIN * dp, -EKF_PITCH_LIM, EKF_PITCH_LIM);
            e->rpy_hist[h][2] = ekf_wrap_pi(e->rpy_hist[h][2] + EKF_CRSF_GAIN * dy);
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
    if (f_shadow > 0.0f) f_nom = f_shadow;

    float R[9];
    float yaw_e = ekf_wrap_pi(e->rpy_cur[2] - e->x[6]);
    ekf_rpy_to_R(e->rpy_cur[0], e->rpy_cur[1], yaw_e, R, NULL);
    float zx = R[2], zy = R[5], zz = R[8];
    float drag_k = prof->b_drag / prof->mass;
    float vmag = sqrtf(e->x[3] * e->x[3] + e->x[4] * e->x[4] + e->x[5] * e->x[5]);
    float drag2_k = (EKF_DRAG_CAL ? e->x[EKF_DRAG] : 0.0f) / prof->mass;
    float d_tot = drag_k + drag2_k * vmag;

    e->sh_fnom = f_nom;
    float ax = zx * f_nom * e->x[7] - d_tot * e->x[3];
    float ay = zy * f_nom * e->x[7] - d_tot * e->x[4];
    float az = zz * f_nom * e->x[7] - BASE_GRAVITY - d_tot * e->x[5];

    // Sparse Jacobian coefficients for F[3..5, 7] (thrust_scale) and F[3..5, EKF_DRAG] (cd2).
    float dv_dcx = EKF_DRAG_CAL ? -(vmag * e->x[3] / prof->mass) * dt : 0.0f;
    float dv_dcy = EKF_DRAG_CAL ? -(vmag * e->x[4] / prof->mass) * dt : 0.0f;
    float dv_dcz = EKF_DRAG_CAL ? -(vmag * e->x[5] / prof->mass) * dt : 0.0f;

    e->x[0] = clampf(e->x[0] + e->x[3] * dt + 0.5f * ax * dt * dt, -10.0f, 10.0f);
    e->x[1] = clampf(e->x[1] + e->x[4] * dt + 0.5f * ay * dt * dt, -10.0f, 10.0f);
    e->x[2] = clampf(e->x[2] + e->x[5] * dt + 0.5f * az * dt * dt, -2.0f, 6.0f);
    e->x[3] = clampf(e->x[3] + ax * dt, -prof->max_vel, prof->max_vel);
    e->x[4] = clampf(e->x[4] + ay * dt, -prof->max_vel, prof->max_vel);
    e->x[5] = clampf(e->x[5] + az * dt, -prof->max_vel, prof->max_vel);

    // 4. Covariance propagation P = F P F^T + Q (sparse F: pos+=vel*dt, vel+=z*f_nom*dt*b - v*|v|/m*dt*cd2).
    float fx = zx * f_nom * dt, fy = zy * f_nom * dt, fz = zz * f_nom * dt;
    float FP[EKF_DIM][EKF_DIM];
    for (int j = 0; j < EKF_DIM; j++) {
        FP[0][j] = e->P[0][j] + dt * e->P[3][j];
        FP[1][j] = e->P[1][j] + dt * e->P[4][j];
        FP[2][j] = e->P[2][j] + dt * e->P[5][j];
        FP[3][j] = e->P[3][j] + fx * e->P[7][j] + dv_dcx * e->P[EKF_DRAG][j];
        FP[4][j] = e->P[4][j] + fy * e->P[7][j] + dv_dcy * e->P[EKF_DRAG][j];
        FP[5][j] = e->P[5][j] + fz * e->P[7][j] + dv_dcz * e->P[EKF_DRAG][j];
        FP[6][j] = e->P[6][j];
        FP[7][j] = e->P[7][j];
        for (int k = 8; k < EKF_DIM; k++) FP[k][j] = e->P[k][j];
    }
    const float q_diag[EKF_DIM] = {
        0.002f * 0.002f, 0.002f * 0.002f, 0.002f * 0.002f,
        EKF_Q_VEL * EKF_Q_VEL, EKF_Q_VEL * EKF_Q_VEL, EKF_Q_VEL * EKF_Q_VEL,
        0.0025f * 0.0025f, EKF_Q_THR * EKF_Q_THR,
        EKF_MOUNT_CAL ? EKF_Q_MOUNT * EKF_Q_MOUNT : 0.0f,
        EKF_MOUNT_CAL ? EKF_Q_MOUNT * EKF_Q_MOUNT : 0.0f,
        EKF_MOUNT_CAL ? EKF_Q_MOUNT * EKF_Q_MOUNT : 0.0f,
        EKF_DRAG_CAL ? EKF_Q_DRAG * EKF_Q_DRAG : 0.0f,
    };
    for (int i = 0; i < EKF_DIM; i++) {
        e->P[i][0] = FP[i][0] + dt * FP[i][3];
        e->P[i][1] = FP[i][1] + dt * FP[i][4];
        e->P[i][2] = FP[i][2] + dt * FP[i][5];
        e->P[i][3] = FP[i][3] + fx * FP[i][7] + dv_dcx * FP[i][EKF_DRAG];
        e->P[i][4] = FP[i][4] + fy * FP[i][7] + dv_dcy * FP[i][EKF_DRAG];
        e->P[i][5] = FP[i][5] + fz * FP[i][7] + dv_dcz * FP[i][EKF_DRAG];
        e->P[i][6] = FP[i][6];
        e->P[i][7] = FP[i][7];
        for (int k = 8; k < EKF_DIM; k++) e->P[i][k] = FP[i][k];
        e->P[i][i] += q_diag[i];
        if (e->P[i][i] > 4.0f) e->P[i][i] = 4.0f;
    }

#ifdef EKF_THR_FREEZE
    for (int i = 0; i < EKF_DIM; i++) { e->P[7][i] = 0.0f; e->P[i][7] = 0.0f; }
    e->P[7][7] = 1e-8f;
#endif
    memcpy(e->x_hist[head], e->x, sizeof(e->x));
    memcpy(e->rpy_hist[head], e->rpy_cur, sizeof(e->rpy_cur));
}

// Apply an accumulated camera correction with per-frame clamps and fixed-lag history shift.
static inline void ekf_apply_dx(FpvEkf* e, float dx_tot[EKF_DIM]) {
    // Clamp per-frame innovation step so outlier frames never shock the policy.
    for (int i = 0; i < 3; i++) dx_tot[i] = clampf(dx_tot[i], -EKF_DPOS_CLAMP, EKF_DPOS_CLAMP);
    for (int i = 3; i < 6; i++) dx_tot[i] = clampf(dx_tot[i], -1.5f, 1.5f);
    dx_tot[6] = clampf(dx_tot[6], -0.25f, 0.25f);
    dx_tot[7] = clampf(dx_tot[7], -0.15f, 0.15f);
    for (int i = 8; i < 11; i++) dx_tot[i] = clampf(dx_tot[i], -0.01f, 0.01f);
    dx_tot[EKF_DRAG] = clampf(dx_tot[EKF_DRAG], -0.0008f, 0.0008f);
    for (int i = EKF_GATE0; i < EKF_DIM; i++) dx_tot[i] = clampf(dx_tot[i], -0.03f, 0.03f);

    for (int i = 0; i < EKF_DIM; i++) {
        e->x[i] += dx_tot[i];
        if (e->P[i][i] < 1e-6f && (i < 8 || (i < 11 && EKF_MOUNT_CAL) || (i == EKF_DRAG && EKF_DRAG_CAL) || (i >= EKF_GATE0 && EKF_MAP_REFINE))) e->P[i][i] = 1e-6f;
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
    for (int i = 8; i < 11; i++) e->x[i] = clampf(e->x[i], -0.12f, 0.12f);
    e->x[EKF_DRAG] = clampf(e->x[EKF_DRAG], 0.0f, 0.025f);
    for (int i = EKF_GATE0; i < EKF_DIM; i++) e->x[i] = clampf(e->x[i], -0.25f, 0.25f);
    // Fixed-lag history shift so subsequent delayed updates don't double-count!
    for (int h = 0; h < DRONE_HIST; h++) {
        e->x_hist[h][0] += dx_tot[0];
        e->x_hist[h][1] += dx_tot[1];
        e->x_hist[h][2] += dx_tot[2];
        e->x_hist[h][6] = ekf_wrap_pi(e->x_hist[h][6] + dx_tot[6]);
    }
}


// ---------------------------------------------------------------------------------------
// Unlabeled detections: a real gate detector outputs bare bright corner points. It does not
// know which gate (or which corner) each point is, it misses corners, and it fires on
// clutter (lamps, windows) and on floor reflections of the glowing gates. The EKF therefore
// associates every point to the known 3D gate map itself, using its own prior.
// ---------------------------------------------------------------------------------------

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
    if (gate->roll != 0.0f) { // gate leaning sideways: rotate its axes about the normal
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

// Predicted normalized pixel (u, v) of world point c from the delayed state (px, py, pz,
// yaw_bias) and delayed attitude, plus the two measurement Jacobian rows (cols 0,1,2,6).
// Returns 0 if the point is behind / too close to the camera.
// Camera mount offsets used by ekf_corner_model (thread-local; set from the EKF state at the
// start of every camera update): yaw about body z, extra pitch, roll about the optical axis.
// Same convention as the simulator's mount error in fpv_project_point.
static __thread float g_mount[3];

static inline int ekf_cam_point(const float R[9], float sp, float cp, const float m[3],
        float dpx, float dpy, float dpz, float* u, float* v) {
    float bx = R[0] * dpx + R[3] * dpy + R[6] * dpz; // body frame: R^T * dp
    float by = R[1] * dpx + R[4] * dpy + R[7] * dpz;
    float bz = R[2] * dpx + R[5] * dpy + R[8] * dpz;
    if (m[0] != 0.0f) {
        float c = cosf(m[0]), s_ = sinf(m[0]);
        float nx = c * bx - s_ * by, ny = s_ * bx + c * by;
        bx = nx; by = ny;
    }
    float spm = sp, cpm = cp;
    if (m[1] != 0.0f) {
        float c = cosf(m[1]), s_ = sinf(m[1]);
        spm = sp * c + cp * s_;
        cpm = cp * c - sp * s_;
    }
    float pcz = bx * cpm + bz * spm;
    if (pcz < 0.15f) return 0;
    float pcx = -by, pcy = bx * spm - bz * cpm;
    if (m[2] != 0.0f) {
        float c = cosf(m[2]), s_ = sinf(m[2]);
        float nx = c * pcx - s_ * pcy, ny = s_ * pcx + c * pcy;
        pcx = nx; pcy = ny;
    }
    *u = (pcx / pcz) / EKF_TAN_HFOV2;
    *v = (pcy / pcz) / EKF_TAN_VFOV2;
    return 1;
}

// Predicted normalized pixel (u, v) of world point c from the delayed state (px, py, pz,
// yaw_bias), delayed attitude and the current mount offsets, plus the measurement Jacobian
// rows by central finite differences (states 0,1,2 position, 6 yaw bias, 8-10 mount).
// Returns 0 if the point is behind / too close to the camera.
static inline int ekf_corner_model(float px, float py, float pz, float yb,
        float r_old, float p_old, float yaw_raw_old, float sp, float cp, Vec3 c,
        float* u_out, float* v_out, float h[2][EKF_DIM]) {
    float R[9];
    ekf_rpy_to_R(r_old, p_old, ekf_wrap_pi(yaw_raw_old - yb), R, NULL);
    float m[3] = {g_mount[0], g_mount[1], g_mount[2]};
    float dpx = c.x - px, dpy = c.y - py, dpz = c.z - pz;
    if (!ekf_cam_point(R, sp, cp, m, dpx, dpy, dpz, u_out, v_out)) return 0;
    memset(h, 0, 2 * EKF_DIM * sizeof(float));
    const float ep = 1e-3f, ea = 3e-4f;
    float up, vp, um, vm;
    // position: state +e moves the camera, i.e. dp -e
    for (int k = 0; k < 3; k++) {
        float d1[3] = {dpx, dpy, dpz}, d2[3] = {dpx, dpy, dpz};
        d1[k] -= ep; d2[k] += ep;
        if (!ekf_cam_point(R, sp, cp, m, d1[0], d1[1], d1[2], &up, &vp) ||
            !ekf_cam_point(R, sp, cp, m, d2[0], d2[1], d2[2], &um, &vm)) return 0;
        h[0][k] = (up - um) / (2.0f * ep);
        h[1][k] = (vp - vm) / (2.0f * ep);
    }
    {   // yaw bias: yaw = yaw_raw - yb
        float Rp[9], Rm[9];
        ekf_rpy_to_R(r_old, p_old, ekf_wrap_pi(yaw_raw_old - (yb + ea)), Rp, NULL);
        ekf_rpy_to_R(r_old, p_old, ekf_wrap_pi(yaw_raw_old - (yb - ea)), Rm, NULL);
        if (!ekf_cam_point(Rp, sp, cp, m, dpx, dpy, dpz, &up, &vp) ||
            !ekf_cam_point(Rm, sp, cp, m, dpx, dpy, dpz, &um, &vm)) return 0;
        h[0][6] = (up - um) / (2.0f * ea);
        h[1][6] = (vp - vm) / (2.0f * ea);
    }
    if (EKF_MOUNT_CAL) {
        for (int k = 0; k < 3; k++) {
            float m1[3] = {m[0], m[1], m[2]}, m2[3] = {m[0], m[1], m[2]};
            m1[k] += ea; m2[k] -= ea;
            if (!ekf_cam_point(R, sp, cp, m1, dpx, dpy, dpz, &up, &vp) ||
                !ekf_cam_point(R, sp, cp, m2, dpx, dpy, dpz, &um, &vm)) return 0;
            h[0][8 + k] = (up - um) / (2.0f * ea);
            h[1][8 + k] = (vp - vm) / (2.0f * ea);
        }
    }
    return 1;
}

// Gate map offset Jacobian: moving gate g by +d moves every corner by +d, which for the
// camera is the same as moving the camera by -d.
static inline void ekf_add_gate_jac(float h[2][EKF_DIM], int g) {
#if EKF_MAP_REFINE
    if (g < 0 || g >= EKF_MAX_GATES) return;
    for (int r = 0; r < 2; r++)
        for (int k = 0; k < 3; k++) h[r][EKF_GATE0 + 3 * g + k] = -h[r][k];
#else
    (void)h; (void)g;
#endif
}

// Dense scalar Kalman helpers (all states).
static inline void ekf_Ph(float P[EKF_DIM][EKF_DIM], const float h[EKF_DIM], float Ph[EKF_DIM]) {
    int nz[EKF_DIM], n = 0; // a corner touches ~10 of the states: use only those columns
    for (int j = 0; j < EKF_DIM; j++) if (h[j] != 0.0f) nz[n++] = j;
    for (int i = 0; i < EKF_DIM; i++) {
        float acc = 0.0f;
        for (int a = 0; a < n; a++) acc += P[i][nz[a]] * h[nz[a]];
        Ph[i] = acc;
    }
}
// P -= Ph Ph^T / S (symmetric: compute the upper triangle and mirror).
static inline void ekf_cov_update(float P[EKF_DIM][EKF_DIM], const float Ph[EKF_DIM], float invS) {
    for (int i = 0; i < EKF_DIM; i++) {
        float ki = Ph[i] * invS;
        if (ki == 0.0f) continue;
        for (int j = i; j < EKF_DIM; j++) {
            float v = P[i][j] - ki * Ph[j];
            P[i][j] = v;
            P[j][i] = v;
        }
    }
}
static inline float ekf_hPh(const float h[EKF_DIM], const float Ph[EKF_DIM]) {
    float acc = 0.0f;
    for (int i = 0; i < EKF_DIM; i++) acc += h[i] * Ph[i];
    return acc;
}

static inline float ekf_innov_var(const FpvEkf* e, const float h[EKF_DIM], float R_var) {
    float Ph[EKF_DIM];
    ekf_Ph((float (*)[EKF_DIM])e->P, h, Ph);
    return R_var + ekf_hPh(h, Ph);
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

    for (int k = 0; k < 3; k++) g_mount[k] = EKF_MOUNT_CAL ? e->x[8 + k] : 0.0f;
    for (int g = 0; g < cf->count; g++) {
        int gid = cf->gate_id[g];
        if (gid < 0 || gid >= num_gates) continue;
        Vec3 corners[4];
        ekf_gate_corners(&gates[gid], corners);
        for (int k = 0; k < 4; k++) {
            // Only fuse corners genuinely inside the camera image (never out-of-frame clamped values).
            float um = cf->uv[g][2 * k];
            float vm = cf->uv[g][2 * k + 1];
            if (fabsf(um) > 0.98f || fabsf(vm) > 0.98f) continue;
            const float* xh = e->x_hist[hidx];
            float up_p, vp_p, h_rows[2][EKF_DIM];
            if (!ekf_corner_model(xh[0] + dx_tot[0], xh[1] + dx_tot[1], xh[2] + dx_tot[2],
                    xh[6] + dx_tot[6], r_old, p_old_a, yaw_raw_old, sp, cp, corners[k],
                    &up_p, &vp_p, h_rows)) continue;
            ekf_add_gate_jac(h_rows, gid);
            float ru = um - up_p;
            float rv = vm - vp_p;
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
        ekf_apply_dx(e, dx_tot);
        e->blind_steps = 0;
    } else {
        e->blind_steps++;
    }
}

#define EKF_ASSOC_CHI2 9.21f      // 2-dof 99% gate for a point-to-corner match
#define EKF_ASSOC_CHI2_LOST 40.0f // widened gate after a long blind spell (re-acquire)
#define EKF_ASSOC_AMBIG 4.0f      // second-best match must be this much worse (chi2 units)
#ifndef EKF_SCALAR_CHI2
#define EKF_SCALAR_CHI2 9.0f      // per-axis innovation gate during the sequential update
#endif
#ifndef EKF_ASSOC_INFL
#define EKF_ASSOC_INFL 1.0f       // inflate innovation variance during association (model mismatch)
#endif
#ifndef EKF_MIN_GATE_CORNERS
#define EKF_MIN_GATE_CORNERS 1    // a gate is trusted only if >= this many of its corners match
#endif

static inline void ekf_update_cam_unlabeled(FpvEkf* e, const Target* gates, int num_gates,
        float cam_pitch_nom_rad, int obs_latency_true, int obs_latency_nom, EkfAssocStats* st) {
    for (int k = 0; k < 3; k++) g_mount[k] = EKF_MOUNT_CAL ? e->x[8 + k] : 0.0f;
    int cidx = (e->ring_head - obs_latency_true + DRONE_HIST) % DRONE_HIST;
    const EkfCamFrame* cf = &e->cam_ring[cidx];
    if (cf->npts <= 0) {
        e->blind_steps++;
        return;
    }
    int hidx = (e->ring_head - obs_latency_nom + DRONE_HIST) % DRONE_HIST;
    float r_old = e->rpy_hist[hidx][0];
    float p_old = e->rpy_hist[hidx][1];
    float yaw_raw_old = e->rpy_hist[hidx][2];
    float cp = cosf(cam_pitch_nom_rad), sp = sinf(cam_pitch_nom_rad);
    const float R_var = 0.055f * 0.055f;
    const float* xh = e->x_hist[hidx];

    // 1. Predict every map corner once from the delayed prior.
    int nc = 0;
    Vec3 cw[EKF_MAX_ASSOC_CORNERS];
    int cid[EKF_MAX_ASSOC_CORNERS];
    float cu[EKF_MAX_ASSOC_CORNERS], cv[EKF_MAX_ASSOC_CORNERS];
    float su[EKF_MAX_ASSOC_CORNERS], sv[EKF_MAX_ASSOC_CORNERS];
    for (int g = 0; g < num_gates && nc + 4 <= EKF_MAX_ASSOC_CORNERS; g++) {
        Vec3 corners[4];
        ekf_gate_corners(&gates[g], corners);
        for (int k = 0; k < 4; k++) {
            float u, v, h[2][EKF_DIM];
            if (!ekf_corner_model(xh[0], xh[1], xh[2], xh[6], r_old, p_old, yaw_raw_old,
                    sp, cp, corners[k], &u, &v, h)) continue;
            if (fabsf(u) > 1.3f || fabsf(v) > 1.3f) continue;
            cw[nc] = corners[k];
            cid[nc] = 4 * g + k;
            cu[nc] = u;
            cv[nc] = v;
            su[nc] = ekf_innov_var(e, h[0], R_var);
            sv[nc] = ekf_innov_var(e, h[1], R_var);
            nc++;
        }
    }

    // 2. Gated nearest-neighbour association with an ambiguity test, then greedy 1-to-1.
    float gate_chi2 = e->blind_steps > 15 ? EKF_ASSOC_CHI2_LOST : EKF_ASSOC_CHI2;
    int best_c[EKF_MAX_PTS];
    float best_d[EKF_MAX_PTS];
    for (int p = 0; p < cf->npts; p++) {
        if (st) {
            st->pts += 1.0;
            if (cf->pt_truth[p] >= 0) st->true_pts += 1.0;
        }
        float d1 = 1e30f, d2 = 1e30f;
        int c1 = -1;
        for (int c = 0; c < nc; c++) {
            float du = cf->pts[p][0] - cu[c], dv = cf->pts[p][1] - cv[c];
            float d = du * du / su[c] + dv * dv / sv[c];
            if (d < d1) { d2 = d1; d1 = d; c1 = c; }
            else if (d < d2) { d2 = d; }
        }
        best_c[p] = -1;
        best_d[p] = d1;
        if (c1 < 0 || d1 > gate_chi2) continue;
        if (d2 - d1 < EKF_ASSOC_AMBIG) {
            if (st) st->ambiguous += 1.0;
            continue;
        }
        best_c[p] = c1;
    }
    // Gate-level consensus: a lone clutter point can match one corner, but rarely 2+ corners
    // of the same gate at once. Drop matches whose gate lacks enough distinct corner support.
    int gate_support[EKF_MAX_ASSOC_CORNERS / 4] = {0};
    int corner_seen[EKF_MAX_ASSOC_CORNERS] = {0};
    for (int p = 0; p < cf->npts; p++) {
        int c = best_c[p];
        if (c < 0 || corner_seen[c]) continue;
        corner_seen[c] = 1;
        gate_support[cid[c] / 4]++;
    }
    for (int p = 0; p < cf->npts; p++)
        if (best_c[p] >= 0 && gate_support[cid[best_c[p]] / 4] < EKF_MIN_GATE_CORNERS) best_c[p] = -1;
    int corner_taken[EKF_MAX_ASSOC_CORNERS] = {0};
    int order[EKF_MAX_PTS];
    int no = 0;
    for (int p = 0; p < cf->npts; p++) if (best_c[p] >= 0) order[no++] = p;
    for (int a = 1; a < no; a++) { // insertion sort by match cost (best first)
        int t = order[a], b = a - 1;
        while (b >= 0 && best_d[order[b]] > best_d[t]) { order[b + 1] = order[b]; b--; }
        order[b + 1] = t;
    }

    // 3. Sequential scalar updates on the accepted matches (re-linearized each point).
    float dx_tot[EKF_DIM] = {0};
    int used = 0;
    for (int a = 0; a < no; a++) {
        int p = order[a];
        int c = best_c[p];
        if (corner_taken[c]) continue;
        corner_taken[c] = 1;
        float u, v, h[2][EKF_DIM];
        if (!ekf_corner_model(xh[0] + dx_tot[0], xh[1] + dx_tot[1], xh[2] + dx_tot[2],
                xh[6] + dx_tot[6], r_old, p_old, yaw_raw_old, sp, cp, cw[c], &u, &v, h)) continue;
        ekf_add_gate_jac(h, cid[c] / 4);
        float res_v[2] = {cf->pts[p][0] - u, cf->pts[p][1] - v};
        int fused = 0;
        for (int r = 0; r < 2; r++) {
            float Ph[EKF_DIM];
            ekf_Ph(e->P, h[r], Ph);
            float S = R_var + ekf_hPh(h[r], Ph);
            if (S < 1e-8f) continue;
            if (res_v[r] * res_v[r] / S > (e->blind_steps > 15 ? 25.0f : EKF_SCALAR_CHI2)) continue;
            float invS = 1.0f / S;
            for (int i = 0; i < EKF_DIM; i++) dx_tot[i] += Ph[i] * invS * res_v[r];
            ekf_cov_update(e->P, Ph, invS);
            fused = 1;
        }
        if (!fused) continue;
        used++;
        if (st) {
            st->assigned += 1.0;
            int truth = cf->pt_truth[p];
            if (truth == cid[c]) st->correct += 1.0;
            else if (truth >= 0) st->wrong_gate += 1.0;
            else st->clutter += 1.0;
        }
    }

    if (used > 0) {
        ekf_apply_dx(e, dx_tot);
        e->blind_steps = 0;
    } else {
        e->blind_steps++;
    }
}

// ---------------------------------------------------------------------------------------
// Quad-level association (fpv_det_mode == 2). Each detected outline is matched as a whole
// to a predicted gate outline: all its valid corners must fit simultaneously, which random
// clutter almost never does. Both detected and predicted corners are put in the same image
// order (angle around centroid) and all 4 cyclic shifts are tried, so front/back views and
// large roll angles need no labeling.
// ---------------------------------------------------------------------------------------

static inline void ekf_image_order(const float uv[8], int order[4]) {
#ifdef EKF_QUAD_TRUE_ORDER
    for (int k = 0; k < 4; k++) order[k] = k; (void)uv; return;
#endif
    float uc = 0.25f * (uv[0] + uv[2] + uv[4] + uv[6]);
    float vc = 0.25f * (uv[1] + uv[3] + uv[5] + uv[7]);
    float ang[4];
    for (int k = 0; k < 4; k++) { order[k] = k; ang[k] = atan2f(uv[2 * k + 1] - vc, uv[2 * k] - uc); }
    for (int a = 1; a < 4; a++) {
        int t = order[a], b = a - 1;
        while (b >= 0 && ang[order[b]] > ang[t]) { order[b + 1] = order[b]; b--; }
        order[b + 1] = t;
    }
}

static inline float ekf_chi2_99(int dof) {
    static const float tab[9] = {0.0f, 6.63f, 9.21f, 11.34f, 13.28f, 15.09f, 16.81f, 18.48f, 20.09f};
    return dof >= 1 && dof <= 8 ? tab[dof] : 20.09f;
}

#define EKF_QUAD_AMBIG 6.0f
#ifndef EKF_LOCKOUT_FRAMES
#define EKF_LOCKOUT_FRAMES 0      // consecutive frames of solid-but-unfit outlines before inflating P (0=off)
#endif
#ifndef EKF_LOCKOUT_INFL
#define EKF_LOCKOUT_INFL 0.10f    // position std added per lock-out frame (m); velocity gets 2x
#endif
#ifndef EKF_QUAD_MIN_EXTENT
#define EKF_QUAD_MIN_EXTENT 0.06f // ignore outlines smaller than ~19 px (corners drown in noise)
#endif
#ifndef EKF_QUAD_MIN_SIDE
#define EKF_QUAD_MIN_SIDE 0.04f  // min distance between any two detected corners (~13 px)
#endif
#ifndef EKF_QUAD_MIN_NV
#define EKF_QUAD_MIN_NV 2
#endif
#ifdef EKF_DEBUG
static const void* ekf_dbg_target = 0;
#endif


// Re-localization when lost: with roll/pitch from CRSF and the current yaw estimate, one
// detected outline matched to gate g with cyclic shift sh pins the camera position by linear
// least squares (each corner ray gives cross(X - p, d) = 0). Every (quad, gate, shift)
// hypothesis is scored by how many detected corners the resulting pose explains; the best
// unambiguous hypothesis (prefer near the old estimate) resets the position.
#ifndef EKF_RELOC_BLIND
#define EKF_RELOC_BLIND 15
#endif
static inline int ekf_solve3(float A[3][3], const float b[3], float x[3]) {
    float det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
              - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
              + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    if (fabsf(det) < 1e-9f) return 0;
    for (int c = 0; c < 3; c++) {
        float M[3][3];
        memcpy(M, A, sizeof(M));
        for (int r = 0; r < 3; r++) M[r][c] = b[r];
        x[c] = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
              - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
              + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / det;
    }
    return 1;
}

static inline int ekf_try_relocalize(FpvEkf* e, const Target* gates, int num_gates,
        float cam_pitch_nom_rad, const EkfCamFrame* cf, int hidx) {
    float r_old = e->rpy_hist[hidx][0], p_old = e->rpy_hist[hidx][1];
    float yb = e->x_hist[hidx][6];
    float yaw_old = ekf_wrap_pi(e->rpy_hist[hidx][2] - yb);
    float cp = cosf(cam_pitch_nom_rad), sp = sinf(cam_pitch_nom_rad);
    float R[9];
    ekf_rpy_to_R(r_old, p_old, yaw_old, R, NULL);
    float Rcw[9] = {
        -R[1], -R[4], -R[7],
        sp * R[0] - cp * R[2], sp * R[3] - cp * R[5], sp * R[6] - cp * R[8],
        cp * R[0] + sp * R[2], cp * R[3] + sp * R[5], cp * R[6] + sp * R[8],
    };
    int ng = num_gates < EKF_MAX_ASSOC_CORNERS / 8 ? num_gates : EKF_MAX_ASSOC_CORNERS / 8;
    float lo[3] = {1e9f, 1e9f, 0.05f}, hi[3] = {-1e9f, -1e9f, 3.0f};
    for (int g = 0; g < ng; g++) {
        lo[0] = fminf(lo[0], gates[g].pos.x - 1.5f); hi[0] = fmaxf(hi[0], gates[g].pos.x + 1.5f);
        lo[1] = fminf(lo[1], gates[g].pos.y - 1.5f); hi[1] = fmaxf(hi[1], gates[g].pos.y + 1.5f);
    }
    Vec3 gc[EKF_MAX_ASSOC_CORNERS / 8][4];
    for (int g = 0; g < ng; g++) ekf_gate_corners(&gates[g], gc[g]);

    float best_score = -1e9f, second_score = -1e9f;
    float best_p[3] = {0};
    const float sig2 = 0.04f * 0.04f;
    for (int q = 0; q < cf->nquads; q++) {
        int nv = 0;
        for (int k = 0; k < 4; k++) nv += cf->qvalid[q][k];
        if (nv < 3) continue;
        for (int g = 0; g < ng; g++) {
            if (cf->quad_color[q] >= 0 && g != cf->quad_color[q]) continue;
            float pu[4], pv[4];
            int ord[4];
            // Image order of the gate's corners as seen from roughly in front: we try all
            // 4 shifts AND both winding directions (front / back view) below.
            for (int wind = 0; wind < 2; wind++) {
                for (int sh = 0; sh < 4; sh++) {
                    float A[3][3] = {{0}}, b[3] = {0};
                    for (int k = 0; k < 4; k++) {
                        if (!cf->qvalid[q][k]) continue;
                        int j = wind == 0 ? (k + sh) & 3 : (sh - k + 8) & 3;
                        Vec3 X = gc[g][j];
                        float dc[3] = {cf->quad[q][2 * k] * EKF_TAN_HFOV2, cf->quad[q][2 * k + 1] * EKF_TAN_VFOV2, 1.0f};
                        float d[3] = { // world ray = Rcw^T dc
                            Rcw[0] * dc[0] + Rcw[3] * dc[1] + Rcw[6] * dc[2],
                            Rcw[1] * dc[0] + Rcw[4] * dc[1] + Rcw[7] * dc[2],
                            Rcw[2] * dc[0] + Rcw[5] * dc[1] + Rcw[8] * dc[2],
                        };
                        float dn = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                        for (int c = 0; c < 3; c++) d[c] /= dn;
                        // (I - d d^T)(p - X) = 0  ->  accumulate normal equations
                        float x[3] = {X.x, X.y, X.z};
                        for (int r = 0; r < 3; r++)
                            for (int c = 0; c < 3; c++) {
                                float m = (r == c ? 1.0f : 0.0f) - d[r] * d[c];
                                A[r][c] += m;
                                b[r] += m * x[c];
                            }
                    }
                    float pos[3];
                    if (!ekf_solve3(A, b, pos)) continue;
                    if (pos[0] < lo[0] || pos[0] > hi[0] || pos[1] < lo[1] || pos[1] > hi[1] ||
                        pos[2] < lo[2] || pos[2] > hi[2]) continue;
                    // Score: corners of ALL detected quads explained by some map corner.
                    float score = 0.0f;
                    for (int g2 = 0; g2 < ng; g2++) {
                        for (int k2 = 0; k2 < 4; k2++) {
                            Vec3 X = gc[g2][k2];
                            float dpx = X.x - pos[0], dpy = X.y - pos[1], dpz = X.z - pos[2];
                            float pcz = Rcw[6] * dpx + Rcw[7] * dpy + Rcw[8] * dpz;
                            if (pcz < 0.15f) { pu[k2] = 9.0f; pv[k2] = 9.0f; continue; }
                            pu[k2] = ((Rcw[0] * dpx + Rcw[1] * dpy + Rcw[2] * dpz) / pcz) / EKF_TAN_HFOV2;
                            pv[k2] = ((Rcw[3] * dpx + Rcw[4] * dpy + Rcw[5] * dpz) / pcz) / EKF_TAN_VFOV2;
                        }
                        for (int q2 = 0; q2 < cf->nquads; q2++)
                            for (int k = 0; k < 4; k++) {
                                if (!cf->qvalid[q2][k]) continue;
                                float bd = 1e9f;
                                for (int k2 = 0; k2 < 4; k2++) {
                                    float du = cf->quad[q2][2 * k] - pu[k2], dv = cf->quad[q2][2 * k + 1] - pv[k2];
                                    bd = fminf(bd, du * du + dv * dv);
                                }
                                if (bd < 9.0f * sig2) score += 1.0f;
                            }
                    }
                    float dpx = pos[0] - e->x_hist[hidx][0], dpy = pos[1] - e->x_hist[hidx][1], dpz = pos[2] - e->x_hist[hidx][2];
                    score -= 0.5f * sqrtf(dpx * dpx + dpy * dpy + dpz * dpz); // weak prior
                    if (score > best_score) {
                        if (fabsf(best_p[0] - pos[0]) + fabsf(best_p[1] - pos[1]) + fabsf(best_p[2] - pos[2]) > 0.3f)
                            second_score = best_score;
                        best_score = score;
                        memcpy(best_p, pos, sizeof(best_p));
                    } else if (score > second_score &&
                            fabsf(best_p[0] - pos[0]) + fabsf(best_p[1] - pos[1]) + fabsf(best_p[2] - pos[2]) > 0.3f) {
                        second_score = score;
                    }
                    (void)ord;
                }
            }
        }
    }
    if (best_score < 3.0f || best_score - second_score < 1.0f) return 0;
    float dx[3] = {best_p[0] - e->x_hist[hidx][0], best_p[1] - e->x_hist[hidx][1], best_p[2] - e->x_hist[hidx][2]};
    for (int c = 0; c < 3; c++) {
        e->x[c] += dx[c];
        for (int h = 0; h < DRONE_HIST; h++) e->x_hist[h][c] += dx[c];
    }
    for (int i = 0; i < EKF_DIM; i++)
        for (int c = 0; c < 6; c++) { e->P[i][c] = 0.0f; e->P[c][i] = 0.0f; }
    for (int c = 0; c < 3; c++) e->P[c][c] = 0.15f * 0.15f;
    for (int c = 3; c < 6; c++) e->P[c][c] = 0.6f * 0.6f;
    e->blind_steps = 0;
    e->relocs++;
    return 1;
}

// Sequential scalar fusion of one matched outline into (P, dx_tot), re-linearized at the
// running correction. Used both for the real update and, on copies, to measure the
// correction an outline would cause on its own. Returns 1 if any corner axis was fused.
static inline int ekf_fuse_quad(float P[EKF_DIM][EKF_DIM], float dx_tot[EKF_DIM], const float* xh,
        float r_old, float p_old, float yaw_raw_old, float sp, float cp, const float quad[8],
        const int qvalid[4], int shift, const Vec3 pwg[4], float R_var, float scalar_gate, int gid) {
    int fused_any = 0;
    for (int k = 0; k < 4; k++) {
        if (!qvalid[k]) continue;
        int j = (k + shift) & 3;
        float u, v, h[2][EKF_DIM];
        if (!ekf_corner_model(xh[0] + dx_tot[0], xh[1] + dx_tot[1], xh[2] + dx_tot[2],
                xh[6] + dx_tot[6], r_old, p_old, yaw_raw_old, sp, cp, pwg[j], &u, &v, h)) continue;
        ekf_add_gate_jac(h, gid);
        float res_v[2] = {quad[2 * k] - u, quad[2 * k + 1] - v};
        for (int r = 0; r < 2; r++) {
            float Ph[EKF_DIM];
            ekf_Ph(P, h[r], Ph);
            float S = R_var + ekf_hPh(h[r], Ph);
            if (S < 1e-8f) continue;
            if (res_v[r] * res_v[r] / S > scalar_gate) continue;
            float invS = 1.0f / S;
            for (int i = 0; i < EKF_DIM; i++) dx_tot[i] += Ph[i] * invS * res_v[r];
            ekf_cov_update(P, Ph, invS);
            fused_any = 1;
        }
    }
    return fused_any;
}

// Corroboration (robustness against clutter): a correction larger than EKF_TRUST_DX is only
// fused when another gate in the same frame implies the same correction (spatial) or the same
// gate implied it consistently over EKF_CONFIRM_FRAMES frames (temporal). 0 disables.
#ifndef EKF_CONFIRM_FRAMES
#define EKF_CONFIRM_FRAMES 0
#endif
#ifndef EKF_TRUST_DX
#define EKF_TRUST_DX 0.08f
#endif
#ifndef EKF_AGREE_DX
#define EKF_AGREE_DX 0.08f
#endif
#ifndef EKF_CAND_MAXAGE
#define EKF_CAND_MAXAGE 6
#endif
#ifndef EKF_LOST_CHI2_MULT
#define EKF_LOST_CHI2_MULT 4.0f
#endif

static inline void ekf_update_cam_quads(FpvEkf* e, const Target* gates, int num_gates,
        float cam_pitch_nom_rad, int obs_latency_true, int obs_latency_nom, EkfAssocStats* st) {
    for (int k = 0; k < 3; k++) g_mount[k] = EKF_MOUNT_CAL ? e->x[8 + k] : 0.0f;
    int cidx = (e->ring_head - obs_latency_true + DRONE_HIST) % DRONE_HIST;
    const EkfCamFrame* cf = &e->cam_ring[cidx];
    memset(&e->diag, 0, sizeof(e->diag));
    e->diag.frame = cf->has_frame;
    e->diag.true_fit_ratio = -1.0f;
    for (int q = 0; q < cf->nquads; q++) e->diag.true_avail += cf->quad_truth[q] >= 0;
    if (cf->nquads <= 0) { e->blind_steps++; return; }
    int qout[EKF_MAX_QUADS];
    for (int q = 0; q < cf->nquads; q++) qout[q] = EKF_Q_NONE;
    int hidx = (e->ring_head - obs_latency_nom + DRONE_HIST) % DRONE_HIST;
    float r_old = e->rpy_hist[hidx][0], p_old = e->rpy_hist[hidx][1], yaw_raw_old = e->rpy_hist[hidx][2];
    float cp = cosf(cam_pitch_nom_rad), sp = sinf(cam_pitch_nom_rad);
    const float R_var = EKF_QUAD_R_STD * EKF_QUAD_R_STD;
    const float* xh = e->x_hist[hidx];

    // 1. Predicted outline (image-ordered) of every gate fully in front of the camera, plus
    //    each gate's floor reflection (mirror through z = 0) as an explicit decoy: an outline
    //    that is better explained by a reflection is discarded instead of corrupting the fix.
    enum { MG = EKF_MAX_ASSOC_CORNERS / 4 };
    int ng = num_gates < MG / 2 ? num_gates : MG / 2;
    int nh = 2 * ng; // hypotheses: [0, ng) real gates, [ng, 2ng) reflections
    int pred_ok[MG] = {0};
    Vec3 pw[MG][4];
    float pu[MG][4], pv[MG][4], psu[MG][4], psv[MG][4];
    int pord[MG][4];
    for (int hg = 0; hg < nh; hg++) {
        Vec3 corners[4];
        ekf_gate_corners(&gates[hg % ng], corners);
        if (hg >= ng) for (int k = 0; k < 4; k++) corners[k].z = -corners[k].z;
        float uv[8], su[4], sv[4];
        int ok = 1;
        for (int k = 0; k < 4 && ok; k++) {
            float h[2][EKF_DIM];
            ok = ekf_corner_model(xh[0], xh[1], xh[2], xh[6], r_old, p_old, yaw_raw_old,
                sp, cp, corners[k], &uv[2 * k], &uv[2 * k + 1], h);
            if (ok) { su[k] = EKF_ASSOC_INFL * ekf_innov_var(e, h[0], R_var); sv[k] = EKF_ASSOC_INFL * ekf_innov_var(e, h[1], R_var); }
        }
        if (!ok) continue;
        float uc = 0.25f * (uv[0] + uv[2] + uv[4] + uv[6]), vc = 0.25f * (uv[1] + uv[3] + uv[5] + uv[7]);
        if (fabsf(uc) > 2.0f || fabsf(vc) > 2.0f) continue;
        int ord[4];
        ekf_image_order(uv, ord);
        for (int k = 0; k < 4; k++) {
            int o = ord[k];
            pw[hg][k] = corners[o];
            pord[hg][k] = o;
            pu[hg][k] = uv[2 * o]; pv[hg][k] = uv[2 * o + 1];
            psu[hg][k] = su[o]; psv[hg][k] = sv[o];
        }
        pred_ok[hg] = 1;
    }

    // 2. Match each detected quad to the best (gate, cyclic shift).
    int lost = e->blind_steps > 15 || (EKF_CONFIRM_FRAMES > 0 && e->lockout_frames >= 2);
    float lost_mult = lost ? EKF_LOST_CHI2_MULT : 1.0f;
    int m_gate[EKF_MAX_QUADS], m_shift[EKF_MAX_QUADS];
    float m_cost[EKF_MAX_QUADS];
    for (int q = 0; q < cf->nquads; q++) {
        if (st) { st->pts += 1.0; if (cf->quad_truth[q] >= 0) st->true_pts += 1.0; }
        m_gate[q] = -1;
        int nv = 0;
        for (int k = 0; k < 4; k++) nv += cf->qvalid[q][k];
        if (nv < EKF_QUAD_MIN_NV) { qout[q] = EKF_Q_FEW_CORNERS; continue; }
        float ext = 0.0f;
        for (int a = 0; a < 4; a++)
            for (int b = a + 1; b < 4; b++) {
                if (!cf->qvalid[q][a] || !cf->qvalid[q][b]) continue;
                float du = cf->quad[q][2 * a] - cf->quad[q][2 * b], dv = cf->quad[q][2 * a + 1] - cf->quad[q][2 * b + 1];
                ext = fmaxf(ext, sqrtf(du * du + dv * dv));
            }
        if (ext < EKF_QUAD_MIN_EXTENT) { qout[q] = EKF_Q_TOO_SMALL; continue; }
        // Degenerate (edge-on) outline: two corners nearly coincide, so the corner order is
        // unrecoverable and the outline carries little information. Skip it.
        float dmin = 1e9f;
        for (int a = 0; a < 4; a++)
            for (int b = a + 1; b < 4; b++) {
                if (!cf->qvalid[q][a] || !cf->qvalid[q][b]) continue;
                float du = cf->quad[q][2 * a] - cf->quad[q][2 * b], dv = cf->quad[q][2 * a + 1] - cf->quad[q][2 * b + 1];
                dmin = fminf(dmin, sqrtf(du * du + dv * dv));
            }
        if (dmin < EKF_QUAD_MIN_SIDE) { qout[q] = EKF_Q_TOO_SMALL; continue; }
        float best = 1e30f, second = 1e30f, ctrue = 1e30f;
        int bg = -1, bs = 0;
        int qc = cf->quad_color[q];
        for (int g = 0; g < nh; g++) {
            if (!pred_ok[g]) continue;
            if (qc >= 0 && g != qc) continue; // color tells us which gate this is
            for (int sh = 0; sh < 4; sh++) {
#ifdef EKF_QUAD_TRUE_ORDER
                if (sh) continue;
#endif
                float cost = 0.0f;
                for (int k = 0; k < 4; k++) {
                    if (!cf->qvalid[q][k]) continue;
                    int j = (k + sh) & 3;
                    float du = cf->quad[q][2 * k] - pu[g][j], dv = cf->quad[q][2 * k + 1] - pv[g][j];
                    cost += du * du / psu[g][j] + dv * dv / psv[g][j];
                }
                if (g == cf->quad_truth[q] && cost < ctrue) ctrue = cost;
                // Ambiguity is only judged between DIFFERENT gates: shifts of the same gate
                // are inherently ambiguous for partial outlines and the best one is used.
                if (cost < best) {
                    if (g != bg) second = best;
                    best = cost; bg = g; bs = sh;
                } else if (g != bg && cost < second) second = cost;
            }
        }
        if (bg < 0 || best > lost_mult * ekf_chi2_99(2 * nv)) {
            qout[q] = EKF_Q_NO_FIT;
            if (cf->quad_truth[q] >= 0) {
                float ratio = ctrue / (lost_mult * ekf_chi2_99(2 * nv));
                if (e->diag.true_fit_ratio < 0.0f || ratio < e->diag.true_fit_ratio) e->diag.true_fit_ratio = ratio;
            }
            continue;
        }
        if (second - best < EKF_QUAD_AMBIG) { qout[q] = EKF_Q_AMBIG; if (st) st->ambiguous += 1.0; continue; }
#ifdef EKF_DEBUG
        if (e == ekf_dbg_target)
            printf("    q%d truth=%d nv=%d best=%d(sh%d) cost=%.1f second=%.1f blind=%d Ppos=%.3f\n", q,
                cf->quad_truth[q], nv, bg, bs, best, second, e->blind_steps, sqrtf(e->P[0][0] + e->P[1][1] + e->P[2][2]));
#endif
        if (bg >= ng) { qout[q] = EKF_Q_DECOY; continue; } // explained by a floor reflection: discard
        m_gate[q] = bg; m_shift[q] = bs; m_cost[q] = best / (float)nv;
    }

    // 3. One quad per gate (best first), then sequential scalar fusion of its corners.
    int order[EKF_MAX_QUADS], no = 0;
    for (int q = 0; q < cf->nquads; q++) if (m_gate[q] >= 0) order[no++] = q;
    for (int a = 1; a < no; a++) {
        int t = order[a], b = a - 1;
        while (b >= 0 && m_cost[order[b]] > m_cost[t]) { order[b + 1] = order[b]; b--; }
        order[b + 1] = t;
    }
    int gate_taken[MG] = {0};
    int sel[EKF_MAX_QUADS], nsel = 0;
    for (int a = 0; a < no; a++) {
        int q = order[a], g = m_gate[q];
        if (gate_taken[g]) { qout[q] = EKF_Q_TAKEN; continue; }
        gate_taken[g] = 1;
        sel[nsel++] = q;
    }
    float scalar_gate = lost_mult * EKF_SCALAR_CHI2;
    int accept[EKF_MAX_QUADS];
    for (int i = 0; i < nsel; i++) accept[i] = 1;
    if (EKF_CONFIRM_FRAMES > 0) {
        float qdx[EKF_MAX_QUADS][3];
        int qfz[EKF_MAX_QUADS];
        for (int i = 0; i < nsel; i++) {
            int q = sel[i], g = m_gate[q];
            float Pl[EKF_DIM][EKF_DIM], dxl[EKF_DIM] = {0};
            memcpy(Pl, e->P, sizeof(Pl));
            qfz[i] = ekf_fuse_quad(Pl, dxl, xh, r_old, p_old, yaw_raw_old, sp, cp, cf->quad[q],
                cf->qvalid[q], m_shift[q], pw[g], R_var, scalar_gate, g < num_gates ? g : -1);
            for (int c = 0; c < 3; c++) qdx[i][c] = dxl[c];
        }
        for (int g = 0; g < 16; g++) if (++e->cand_age[g] > EKF_CAND_MAXAGE) e->cand_cnt[g] = 0;
        for (int i = 0; i < nsel; i++) {
            int q = sel[i], g = m_gate[q];
            accept[i] = 0;
            if (!qfz[i]) continue;
            float mag = sqrtf(qdx[i][0] * qdx[i][0] + qdx[i][1] * qdx[i][1] + qdx[i][2] * qdx[i][2]);
            if (!lost && mag <= EKF_TRUST_DX) { accept[i] = 1; }
            for (int j = 0; j < nsel && !accept[i]; j++) { // spatial: another gate agrees
                if (j == i || !qfz[j]) continue;
                float dd = 0.0f;
                for (int c = 0; c < 3; c++) dd += (qdx[i][c] - qdx[j][c]) * (qdx[i][c] - qdx[j][c]);
                if (sqrtf(dd) < EKF_AGREE_DX) accept[i] = 1;
            }
            if (g < 16) { // temporal: same gate, same correction, several frames in a row
                float dd = 0.0f;
                for (int c = 0; c < 3; c++) dd += (qdx[i][c] - e->cand_dx[g][c]) * (qdx[i][c] - e->cand_dx[g][c]);
                if (e->cand_cnt[g] > 0 && sqrtf(dd) < EKF_AGREE_DX) e->cand_cnt[g]++;
                else e->cand_cnt[g] = 1;
                for (int c = 0; c < 3; c++) e->cand_dx[g][c] = qdx[i][c];
                e->cand_age[g] = 0;
                if (e->cand_cnt[g] >= EKF_CONFIRM_FRAMES) accept[i] = 1;
            }
        }
    }
    float dx_tot[EKF_DIM] = {0};
    int used = 0;
    for (int i = 0; i < nsel; i++) {
        int q = sel[i], g = m_gate[q];
        if (!accept[i]) { qout[q] = EKF_Q_UNCONFIRMED; continue; }
        int fused_any = ekf_fuse_quad(e->P, dx_tot, xh, r_old, p_old, yaw_raw_old, sp, cp,
            cf->quad[q], cf->qvalid[q], m_shift[q], pw[g], R_var, scalar_gate, g < num_gates ? g : -1);
        if (!fused_any) { qout[q] = EKF_Q_SCALAR; continue; }
        used++;
        if (cf->quad_truth[q] == g) qout[q] = EKF_Q_FUSED_OK;
        else if (cf->quad_truth[q] >= 0) qout[q] = EKF_Q_FUSED_WRONG;
        else e->diag.fused_clutter++;
        if (st) {
            st->assigned += 1.0;
            int truth = cf->quad_truth[q];
            if (truth == g) {
                for (int k = 0; k < 4; k++)
                    if (cf->qvalid[q][k] && cf->quad_ctruth[q][k] != pord[g][(k + m_shift[q]) & 3]) {
                        st->wrong_corner += 1.0;
#ifdef EKF_DEBUG2
                        printf("WRONGCORNER nv=%d det_order=%d%d%d%d pred_order=%d%d%d%d shift=%d valid=%d%d%d%d\n  det uv:",
                            cf->qvalid[q][0]+cf->qvalid[q][1]+cf->qvalid[q][2]+cf->qvalid[q][3],
                            cf->quad_ctruth[q][0], cf->quad_ctruth[q][1], cf->quad_ctruth[q][2], cf->quad_ctruth[q][3],
                            pord[g][0], pord[g][1], pord[g][2], pord[g][3], m_shift[q],
                            cf->qvalid[q][0], cf->qvalid[q][1], cf->qvalid[q][2], cf->qvalid[q][3]);
                        for (int kk = 0; kk < 4; kk++) printf(" (%.2f,%.2f)", cf->quad[q][2*kk], cf->quad[q][2*kk+1]);
                        printf("\n  pred uv:");
                        for (int kk = 0; kk < 4; kk++) printf(" (%.2f,%.2f)", pu[g][kk], pv[g][kk]);
                        printf("\n");
#endif
                        break;
                    }
                st->correct += 1.0;
            }
            else if (truth >= 0) st->wrong_gate += 1.0;
            else st->clutter += 1.0;
        }
    }
    for (int q = 0; q < cf->nquads; q++)
        if (cf->quad_truth[q] >= 0) e->diag.outcome[qout[q]]++;
    // Lock-out recovery: solid outlines (3+ corners, passed size checks) that fit NO gate while
    // nothing at all gets fused means the filter is wrong and overconfident. Admit it: grow
    // position/velocity uncertainty each such frame so the real gates can pull it back.
    int solid_unfit = 0;
    for (int q = 0; q < cf->nquads; q++) {
        int nvq = cf->qvalid[q][0] + cf->qvalid[q][1] + cf->qvalid[q][2] + cf->qvalid[q][3];
        if (qout[q] == EKF_Q_NO_FIT && nvq >= 3) solid_unfit++;
    }
    if (used == 0 && solid_unfit > 0) e->lockout_frames++;
    else if (used > 0) e->lockout_frames = 0;
    if (EKF_LOCKOUT_FRAMES > 0 && e->lockout_frames >= EKF_LOCKOUT_FRAMES) {
        float qp = EKF_LOCKOUT_INFL * EKF_LOCKOUT_INFL, qv = 4.0f * qp;
        for (int c = 0; c < 3; c++) {
            e->P[c][c] = fminf(e->P[c][c] + qp, 4.0f);
            e->P[c + 3][c + 3] = fminf(e->P[c + 3][c + 3] + qv, 4.0f);
        }
    }
    if (used > 0) { ekf_apply_dx(e, dx_tot); e->blind_steps = 0; }
    else {
        e->blind_steps++;
        if (EKF_RELOC_BLIND > 0 && e->blind_steps > EKF_RELOC_BLIND)
            e->diag.reloc = ekf_try_relocalize(e, gates, num_gates, cam_pitch_nom_rad, cf, hidx);
    }
}

// ---------------------------------------------------------------------------------------
// Consensus (RANSAC-style) quad update. Every plausible association of an outline to a gate
// proposes a state correction; the "no correction" proposal is always included. Each proposal
// is scored by how many corners of ALL outlines in the frame it explains (each gate used once,
// floor-reflection decoys explain outlines but earn no support). The best-supported proposal
// wins (ties -> smaller correction). A large correction additionally needs >= 2 distinct
// gates in its support, or the same gate proposing it consistently over EKF_CONFIRM_FRAMES.
// Then all inliers of the winner are fused. No ambiguity test: consensus decides.
// ---------------------------------------------------------------------------------------
#ifndef EKF_RANSAC_CAND_PER_Q
#define EKF_RANSAC_CAND_PER_Q 3
#endif
#ifndef EKF_LONE_R_MULT
#define EKF_LONE_R_MULT 1.0f  // measurement variance multiplier when only ONE gate supports the update
#endif
#ifndef EKF_TRUST_SIGMA
#define EKF_TRUST_SIGMA 0.0f  // if > 0: 'small' correction = |dx| <= this * sigma_pos (else EKF_TRUST_DX)
#endif
#ifndef EKF_RANSAC_GEN_NV
#define EKF_RANSAC_GEN_NV 3
#endif
#ifndef EKF_RANSAC_PRUNE
#define EKF_RANSAC_PRUNE 1 // only unexplained outlines propose alternative corrections
#endif
#ifndef EKF_RANSAC_CONFIRM
#define EKF_RANSAC_CONFIRM 3
#endif
#ifndef EKF_INLIER_STD
#define EKF_INLIER_STD 0.055f
#endif
#define EKF_MAX_HYP (1 + EKF_MAX_QUADS * EKF_RANSAC_CAND_PER_Q)

typedef struct { int ok; float u[4], v[4]; Vec3 w[4]; } EkfPredOutline;

// Predict image-ordered outlines of all gates (and their floor reflections) from a state.
static inline void ekf_predict_outlines(const Target* gates, int ng, float px, float py, float pz,
        float yb, float r_old, float p_old, float yaw_raw_old, float sp, float cp,
        EkfPredOutline* out) {
    for (int hg = 0; hg < 2 * ng; hg++) {
        out[hg].ok = 0;
        Vec3 corners[4];
        ekf_gate_corners(&gates[hg % ng], corners);
        if (hg >= ng) for (int k = 0; k < 4; k++) corners[k].z = -corners[k].z;
        float uv[8];
        int ok = 1;
        for (int k = 0; k < 4 && ok; k++) {
            float h[2][EKF_DIM];
            ok = ekf_corner_model(px, py, pz, yb, r_old, p_old, yaw_raw_old, sp, cp, corners[k],
                &uv[2 * k], &uv[2 * k + 1], h);
        }
        if (!ok) continue;
        float uc = 0.25f * (uv[0] + uv[2] + uv[4] + uv[6]), vc = 0.25f * (uv[1] + uv[3] + uv[5] + uv[7]);
        if (fabsf(uc) > 2.0f || fabsf(vc) > 2.0f) continue;
        int ord[4];
        ekf_image_order(uv, ord);
        for (int k = 0; k < 4; k++) {
            out[hg].u[k] = uv[2 * ord[k]];
            out[hg].v[k] = uv[2 * ord[k] + 1];
            out[hg].w[k] = corners[ord[k]];
        }
        out[hg].ok = 1;
    }
}

#ifndef EKF_SHAPE_STD
#define EKF_SHAPE_STD 0.04f // if > 0: split fit into common shift (loose) + shape (this tight std)
#endif
// Attitude error moves all corners of an outline together; a wrong object shows up as a
// wrong SHAPE/SIZE. Common-mode residual uses var_common, the rest var_shape.
static inline float ekf_outline_cost_split(const EkfCamFrame* cf, int q, const EkfPredOutline* po,
        int sh, float var_common, float var_shape) {
    float ru[4], rv[4], mu = 0.0f, mv = 0.0f;
    int n = 0;
    for (int k = 0; k < 4; k++) {
        if (!cf->qvalid[q][k]) continue;
        int j = (k + sh) & 3;
        ru[n] = cf->quad[q][2 * k] - po->u[j];
        rv[n] = cf->quad[q][2 * k + 1] - po->v[j];
        mu += ru[n]; mv += rv[n]; n++;
    }
    if (n == 0) return 1e30f;
    mu /= n; mv /= n;
    float shape = 0.0f;
    for (int k = 0; k < n; k++) shape += (ru[k] - mu) * (ru[k] - mu) + (rv[k] - mv) * (rv[k] - mv);
    // common: n corners share it -> mean has var var_common (attitude) ; scale to n-corner chi2 units
    return (mu * mu + mv * mv) * (float)n / (var_common + var_shape) + shape / var_shape;
}

static inline float ekf_outline_cost(const EkfCamFrame* cf, int q, const EkfPredOutline* po, int sh,
        float inv_var) {
    if (EKF_SHAPE_STD > 0.0f)
        return ekf_outline_cost_split(cf, q, po, sh, 1.0f / inv_var, EKF_SHAPE_STD * EKF_SHAPE_STD);
    float cost = 0.0f;
    for (int k = 0; k < 4; k++) {
        if (!cf->qvalid[q][k]) continue;
        int j = (k + sh) & 3;
        float du = cf->quad[q][2 * k] - po->u[j], dv = cf->quad[q][2 * k + 1] - po->v[j];
        cost += (du * du + dv * dv) * inv_var;
    }
    return cost;
}

// Inliers of a state: greedy best (gate, shift) per outline under a fixed noise model.
// Returns support (sum of valid corners of inlier outlines on REAL gates) and #distinct gates.
static inline int ekf_consensus(const EkfCamFrame* cf, const int* usable, const int* nvq, int ng,
        const EkfPredOutline* po, float inv_var, int* in_gate, int* in_shift, int* ngates_out) {
    int nq = cf->nquads;
    float best_c[EKF_MAX_QUADS];
    for (int q = 0; q < nq; q++) {
        in_gate[q] = -1;
        best_c[q] = 1e30f;
        if (!usable[q]) continue;
        int qc = cf->quad_color[q];
        for (int hg = 0; hg < 2 * ng; hg++) {
            if (!po[hg].ok) continue;
            if (qc >= 0 && hg % ng != qc) continue;
            for (int sh = 0; sh < 4; sh++) {
                float c = ekf_outline_cost(cf, q, &po[hg], sh, inv_var);
                if (c < best_c[q]) { best_c[q] = c; in_gate[q] = hg; in_shift[q] = sh; }
            }
        }
        if (in_gate[q] >= 0 && best_c[q] > ekf_chi2_99(2 * nvq[q])) in_gate[q] = -1;
    }
    // one outline per gate (keep the best fitting)
    int support = 0, ngates = 0;
    for (int q = 0; q < nq; q++) {
        int g = in_gate[q];
        if (g < 0) continue;
        for (int q2 = 0; q2 < nq; q2++)
            if (q2 != q && in_gate[q2] == g && best_c[q2] < best_c[q]) { in_gate[q] = -1; break; }
    }
    for (int q = 0; q < nq; q++) {
        int g = in_gate[q];
        if (g < 0) continue;
        if (g >= ng) { in_gate[q] = -2; continue; } // explained as a reflection: no support
        support += nvq[q];
        ngates++;
    }
    *ngates_out = ngates;
    return support;
}

static inline void ekf_update_cam_ransac(FpvEkf* e, const Target* gates, int num_gates,
        float cam_pitch_nom_rad, int obs_latency_true, int obs_latency_nom, EkfAssocStats* st) {
    for (int k = 0; k < 3; k++) g_mount[k] = EKF_MOUNT_CAL ? e->x[8 + k] : 0.0f;
    int cidx = (e->ring_head - obs_latency_true + DRONE_HIST) % DRONE_HIST;
    const EkfCamFrame* cf = &e->cam_ring[cidx];
    memset(&e->diag, 0, sizeof(e->diag));
    e->diag.frame = cf->has_frame;
    e->diag.true_fit_ratio = -1.0f;
    for (int q = 0; q < cf->nquads; q++) e->diag.true_avail += cf->quad_truth[q] >= 0;
    if (cf->nquads <= 0) { e->blind_steps++; return; }
    int hidx = (e->ring_head - obs_latency_nom + DRONE_HIST) % DRONE_HIST;
    float r_old = e->rpy_hist[hidx][0], p_old = e->rpy_hist[hidx][1], yaw_raw_old = e->rpy_hist[hidx][2];
    float cp = cosf(cam_pitch_nom_rad), sp = sinf(cam_pitch_nom_rad);
    const float R_var = EKF_QUAD_R_STD * EKF_QUAD_R_STD;
    const float inv_in = 1.0f / (EKF_INLIER_STD * EKF_INLIER_STD);
    const float* xh = e->x_hist[hidx];
    enum { MG = EKF_MAX_ASSOC_CORNERS / 4 };
    int ng = num_gates < MG / 2 ? num_gates : MG / 2;
    int nq = cf->nquads;
    int lost = e->blind_steps > 15 || e->lockout_frames >= 2;
    float lost_mult = lost ? EKF_LOST_CHI2_MULT : 1.0f;

    // usable outlines
    int usable[EKF_MAX_QUADS], nvq[EKF_MAX_QUADS], qout[EKF_MAX_QUADS];
    for (int q = 0; q < nq; q++) {
        qout[q] = EKF_Q_NONE;
        int nv = cf->qvalid[q][0] + cf->qvalid[q][1] + cf->qvalid[q][2] + cf->qvalid[q][3];
        nvq[q] = nv;
        usable[q] = 0;
        if (nv < EKF_QUAD_MIN_NV) { qout[q] = EKF_Q_FEW_CORNERS; continue; }
        float ext = 0.0f, dmin = 1e9f;
        for (int a = 0; a < 4; a++)
            for (int b = a + 1; b < 4; b++) {
                if (!cf->qvalid[q][a] || !cf->qvalid[q][b]) continue;
                float du = cf->quad[q][2 * a] - cf->quad[q][2 * b], dv = cf->quad[q][2 * a + 1] - cf->quad[q][2 * b + 1];
                float dd = sqrtf(du * du + dv * dv);
                ext = fmaxf(ext, dd);
                dmin = fminf(dmin, dd);
            }
        if (ext < EKF_QUAD_MIN_EXTENT || dmin < EKF_QUAD_MIN_SIDE) { qout[q] = EKF_Q_TOO_SMALL; continue; }
        usable[q] = 1;
    }

    // 1. Candidate associations from the prior (P-aware gate, widened when lost).
    EkfPredOutline po0[MG];
    ekf_predict_outlines(gates, ng, xh[0], xh[1], xh[2], xh[6], r_old, p_old, yaw_raw_old, sp, cp, po0);
    // per-gate innovation variance (average over corners) for the candidate gate
    float sgate[MG];
    for (int hg = 0; hg < 2 * ng; hg++) {
        sgate[hg] = R_var;
        if (!po0[hg].ok) continue;
        float acc = 0.0f;
        for (int k = 0; k < 4; k++) {
            float u, v, h[2][EKF_DIM];
            if (ekf_corner_model(xh[0], xh[1], xh[2], xh[6], r_old, p_old, yaw_raw_old, sp, cp,
                    po0[hg].w[k], &u, &v, h))
                acc += 0.5f * (ekf_innov_var(e, h[0], R_var) + ekf_innov_var(e, h[1], R_var));
        }
        sgate[hg] = 0.25f * acc;
    }
    int hq[EKF_MAX_HYP], hgate[EKF_MAX_HYP], hsh[EKF_MAX_HYP];
    int nh = 1; // hypothesis 0 = no correction
    hq[0] = -1; hgate[0] = -1; hsh[0] = 0;
    // Fast path (exact): if "no correction" already explains every usable outline, no other
    // proposal can have more support and ties go to the smaller correction -> skip the search.
    static __thread int in_gate_h[EKF_MAX_HYP][EKF_MAX_QUADS], in_shift_h[EKF_MAX_HYP][EKF_MAX_QUADS];
    int null_sup, null_ng, all_explained = 1;
    null_sup = ekf_consensus(cf, usable, nvq, ng, po0, inv_in, in_gate_h[0], in_shift_h[0], &null_ng);
    for (int q = 0; q < nq; q++) if (usable[q] && in_gate_h[0][q] == -1) all_explained = 0;
    for (int q = 0; q < nq && !all_explained; q++) {
        if (!usable[q] || nvq[q] < EKF_RANSAC_GEN_NV) continue; // fragments only support, never propose
        if (EKF_RANSAC_PRUNE && in_gate_h[0][q] != -1) continue; // already explained by "no correction"
        float cbest[EKF_RANSAC_CAND_PER_Q];
        int cg[EKF_RANSAC_CAND_PER_Q], cs[EKF_RANSAC_CAND_PER_Q], nc = 0;
        int qc = cf->quad_color[q];
        for (int g = 0; g < ng; g++) {
            if (!po0[g].ok) continue;
            if (qc >= 0 && g != qc) continue;
            float bs = 1e30f;
            int bsh = 0;
            for (int sh = 0; sh < 4; sh++) {
                float c = ekf_outline_cost(cf, q, &po0[g], sh, 1.0f / sgate[g]);
                if (c < bs) { bs = c; bsh = sh; }
            }
            if (cf->quad_truth[q] == g) {
                float ratio = bs / (lost_mult * ekf_chi2_99(2 * nvq[q]));
                if (ratio > 1.0f && (e->diag.true_fit_ratio < 0.0f || ratio < e->diag.true_fit_ratio))
                    e->diag.true_fit_ratio = ratio;
            }
            if (bs > lost_mult * ekf_chi2_99(2 * nvq[q])) continue;
            // insert into top-K
            int pos;
            if (nc < EKF_RANSAC_CAND_PER_Q) pos = nc++;
            else if (bs < cbest[EKF_RANSAC_CAND_PER_Q - 1]) pos = EKF_RANSAC_CAND_PER_Q - 1;
            else continue;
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
    (void)null_sup; (void)null_ng;

    // 2. Each hypothesis' correction (standalone fusion of its generating outline) and consensus.
    float hdx[EKF_MAX_HYP][EKF_DIM];
    int hsup[EKF_MAX_HYP], hng[EKF_MAX_HYP];
    int best = 0;
    float best_mag = 0.0f;
    for (int h = 0; h < nh; h++) {
        memset(hdx[h], 0, sizeof(hdx[h]));
        if (h == 0) { hsup[0] = null_sup; hng[0] = null_ng; continue; }
        if (h > 0) {
            float Pl[EKF_DIM][EKF_DIM];
            memcpy(Pl, e->P, sizeof(Pl));
            if (!ekf_fuse_quad(Pl, hdx[h], xh, r_old, p_old, yaw_raw_old, sp, cp, cf->quad[hq[h]],
                    cf->qvalid[hq[h]], hsh[h], po0[hgate[h]].w, R_var, 1e9f, hgate[h])) { hsup[h] = -1; hng[h] = 0; continue; }
        }
        EkfPredOutline po[MG];
        ekf_predict_outlines(gates, ng, xh[0] + hdx[h][0], xh[1] + hdx[h][1], xh[2] + hdx[h][2],
            xh[6] + hdx[h][6], r_old, p_old, yaw_raw_old, sp, cp, po);
        hsup[h] = ekf_consensus(cf, usable, nvq, ng, po, inv_in, in_gate_h[h], in_shift_h[h], &hng[h]);
        // the generating outline must be an inlier of its own hypothesis
        if (h > 0 && in_gate_h[h][hq[h]] != hgate[h]) { hsup[h] = -1; continue; }
        float mag = sqrtf(hdx[h][0] * hdx[h][0] + hdx[h][1] * hdx[h][1] + hdx[h][2] * hdx[h][2]);
        if (hsup[h] > hsup[best] || (hsup[h] == hsup[best] && mag < best_mag)) { best = h; best_mag = mag; }
    }

    // 3. Decision: big corrections need >= 2 agreeing gates or temporal confirmation.
    for (int g = 0; g < 16; g++) if (++e->cand_age[g] > EKF_CAND_MAXAGE) e->cand_cnt[g] = 0;
    int accept = hsup[best] > 0;
    if (accept && best > 0) {
        float trust = EKF_TRUST_DX;
        if (EKF_TRUST_SIGMA > 0.0f)
            trust = fminf(EKF_TRUST_DX, EKF_TRUST_SIGMA * sqrtf(e->P[0][0] + e->P[1][1] + e->P[2][2]));
        int big = lost || best_mag > trust;
        if (big && hng[best] < 2) {
            int g = hgate[best];
            float dd = 0.0f;
            for (int c = 0; c < 3; c++) dd += (hdx[best][c] - e->cand_dx[g][c]) * (hdx[best][c] - e->cand_dx[g][c]);
            if (e->cand_cnt[g] > 0 && sqrtf(dd) < EKF_AGREE_DX) e->cand_cnt[g]++;
            else e->cand_cnt[g] = 1;
            for (int c = 0; c < 3; c++) e->cand_dx[g][c] = hdx[best][c];
            e->cand_age[g] = 0;
            accept = e->cand_cnt[g] >= EKF_RANSAC_CONFIRM;
        }
    }

    // 4. Fuse the winner's inliers.
    float dx_tot[EKF_DIM] = {0};
    int used = 0;
    for (int q = 0; q < nq; q++) {
        if (!usable[q]) continue;
        int g = in_gate_h[best][q];
        if (g == -2) { qout[q] = EKF_Q_DECOY; continue; }
        if (g < 0) { qout[q] = EKF_Q_NO_FIT; continue; }
        if (!accept) { qout[q] = EKF_Q_UNCONFIRMED; continue; }
    }
    if (accept) {
        // fuse inliers best-supported-first: generating outline first
        int order[EKF_MAX_QUADS], no = 0;
        if (best > 0) order[no++] = hq[best];
        for (int q = 0; q < nq; q++)
            if (usable[q] && in_gate_h[best][q] >= 0 && (best == 0 || q != hq[best])) order[no++] = q;
        for (int a = 0; a < no; a++) {
            int q = order[a], g = in_gate_h[best][q];
            // shift relative to the prior prediction ordering (same gate geometry)
            float rv = hng[best] < 2 ? EKF_LONE_R_MULT * R_var : R_var;
            int fz = ekf_fuse_quad(e->P, dx_tot, xh, r_old, p_old, yaw_raw_old, sp, cp, cf->quad[q],
                cf->qvalid[q], in_shift_h[best][q], po0[g].w, rv, lost ? 25.0f : EKF_SCALAR_CHI2, g);
            if (!fz) { qout[q] = EKF_Q_SCALAR; continue; }
            used++;
            if (cf->quad_truth[q] == g) qout[q] = EKF_Q_FUSED_OK;
            else if (cf->quad_truth[q] >= 0) qout[q] = EKF_Q_FUSED_WRONG;
            else e->diag.fused_clutter++;
            if (st) {
                st->assigned += 1.0;
                if (cf->quad_truth[q] == g) st->correct += 1.0;
                else if (cf->quad_truth[q] >= 0) st->wrong_gate += 1.0;
                else st->clutter += 1.0;
            }
        }
    }
    if (st) for (int q = 0; q < nq; q++) { st->pts += 1.0; if (cf->quad_truth[q] >= 0) st->true_pts += 1.0; }
    for (int q = 0; q < nq; q++) if (cf->quad_truth[q] >= 0) e->diag.outcome[qout[q]]++;

    int solid_unfit = 0;
    for (int q = 0; q < nq; q++) if (qout[q] == EKF_Q_NO_FIT && nvq[q] >= 3) solid_unfit++;
    if (used == 0 && solid_unfit > 0) e->lockout_frames++;
    else if (used > 0) e->lockout_frames = 0;
    if (EKF_LOCKOUT_FRAMES > 0 && e->lockout_frames >= EKF_LOCKOUT_FRAMES) {
        float qp = EKF_LOCKOUT_INFL * EKF_LOCKOUT_INFL, qv = 4.0f * qp;
        for (int c = 0; c < 3; c++) {
            e->P[c][c] = fminf(e->P[c][c] + qp, 4.0f);
            e->P[c + 3][c + 3] = fminf(e->P[c + 3][c + 3] + qv, 4.0f);
        }
    }
    if (used > 0) { ekf_apply_dx(e, dx_tot); e->blind_steps = 0; }
    else e->blind_steps++;
}
