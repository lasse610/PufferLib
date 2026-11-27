// Deployable C wrapper around ocean/drone/fpv_ekf.h for both Rendered Analog FPV SITL
// and real-world laptop flight. Compiles to libfpv_ekf.so (zero train/deploy mismatch).

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "dronelib.h"
#include "physics.h"

#define DRONE_MAX_LATENCY 8
#define DRONE_HIST (DRONE_MAX_LATENCY + 1)

#include "fpv_ekf.h"

typedef struct {
    FpvEkf ekf;
    DroneProfile prof;
    CtbrConfig ccfg;
    Target gates_map[EKF_MAX_GATES];
    int num_gates;
    int action_mode;
    float cam_pitch_nom_rad;
    float angle_lim_rad;
    float angle_kp;
    int obs_lag_nom;
    int act_lag_min;
    int act_lag_max;
    float cmd_lag_max;
    float act_ring[DRONE_HIST][4];
    int act_head;
    int step_idx;
    int crsf_delay;
    float latest_crsf[3];
    int has_new_crsf;
    EkfAssocStats stats;
} EkfHandle;

EkfHandle* ekf_api_new(int profile_id, int action_mode, float ctbr_max_thrust, float max_rate,
        float cam_pitch_deg, int obs_lag_nom, int act_lag_min, int act_lag_max,
        float cmd_lag_max, int crsf_delay) {
    EkfHandle* h = (EkfHandle*)calloc(1, sizeof(EkfHandle));
    h->prof = DRONE_PROFILES[profile_id < NUM_DRONE_PROFILES ? profile_id : 1];
    h->action_mode = action_mode;
    float kp = (profile_id == 1) ? 60.0f : 16.0f;
    h->ccfg = (CtbrConfig){
        h->prof.mass, h->prof.ixx, h->prof.iyy, h->prof.izz, h->prof.arm_len,
        h->prof.k_thrust, h->prof.k_drag, h->prof.max_rpm,
        max_rate, kp, 0.0f, 1.0f, 1.0f, 0.05f, ctbr_max_thrust, 1.0f,
    };
    h->cam_pitch_nom_rad = cam_pitch_deg * ((float)M_PI / 180.0f);
    h->angle_lim_rad = 50.0f * ((float)M_PI / 180.0f);
    h->angle_kp = 6.0f;
    h->obs_lag_nom = obs_lag_nom;
    h->act_lag_min = act_lag_min;
    h->act_lag_max = act_lag_max;
    h->cmd_lag_max = cmd_lag_max;
    h->crsf_delay = crsf_delay;
    return h;
}

void ekf_api_free(EkfHandle* h) { free(h); }

void ekf_api_set_map(EkfHandle* h, int num_gates, const float* pos, const float* norm,
        const float* radius) {
    h->num_gates = num_gates < EKF_MAX_GATES ? num_gates : EKF_MAX_GATES;
    for (int g = 0; g < h->num_gates; g++) {
        h->gates_map[g] = (Target){0};
        h->gates_map[g].pos = (Vec3){pos[3 * g], pos[3 * g + 1], pos[3 * g + 2]};
        h->gates_map[g].normal = (Vec3){norm[3 * g], norm[3 * g + 1], norm[3 * g + 2]};
        h->gates_map[g].radius = radius[g];
        h->gates_map[g].roll = 0.0f;
    }
}

void ekf_api_reset(EkfHandle* h, const float init_pos[3], const float init_vel[3],
        const float init_rpy[3], int start_gate_idx) {
    FpvEkf* e = &h->ekf;
    memset(e, 0, sizeof(FpvEkf));
    e->x[0] = init_pos[0]; e->x[1] = init_pos[1]; e->x[2] = init_pos[2];
    e->x[3] = init_vel[0]; e->x[4] = init_vel[1]; e->x[5] = init_vel[2];
    e->x[6] = 0.0f;
    e->x[7] = 1.0f;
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
    for (int i = 0; i < EKF_DIM; i++) e->P[i][i] = diag[i];
    e->rpy_cur[0] = init_rpy[0];
    e->rpy_cur[1] = init_rpy[1];
    e->rpy_cur[2] = init_rpy[2];
    for (int m = 0; m < 4; m++) e->sh_rpm[m] = -1.0f;
    e->ekf_gate_idx = start_gate_idx;
    e->ekf_approached = 0;
    e->ekf_prev_pos = (Vec3){init_pos[0], init_pos[1], init_pos[2]};
    for (int k = 0; k < DRONE_HIST; k++) {
        memcpy(e->x_hist[k], e->x, sizeof(e->x));
        memcpy(e->rpy_hist[k], e->rpy_cur, sizeof(e->rpy_cur));
        e->crsf_valid[k] = 0;
        e->cam_ring[k].count = 0;
        e->cam_ring[k].nquads = 0;
    }
    memset(h->act_ring, 0, sizeof(h->act_ring));
    h->act_head = 0;
    h->step_idx = 0;
    h->has_new_crsf = 0;
    memset(&h->stats, 0, sizeof(h->stats));
}

// Feed an incoming CRSF ATTITUDE telemetry packet (already delayed by real radio link).
void ekf_api_push_crsf(EkfHandle* h, float roll, float pitch, float yaw_raw) {
    h->latest_crsf[0] = roll;
    h->latest_crsf[1] = pitch;
    h->latest_crsf[2] = yaw_raw;
    h->has_new_crsf = 1;
}

static void ekf_api_build_obs(const EkfHandle* h, float obs[23]) {
    const FpvEkf* e = &h->ekf;
    float R[9];
    float yaw_e = ekf_wrap_pi(e->rpy_cur[2] - e->x[6]);
    ekf_rpy_to_R(e->rpy_cur[0], e->rpy_cur[1], yaw_e, R, NULL);

    float vx = e->x[3], vy = e->x[4], vz = e->x[5];
    float vb_x = R[0] * vx + R[3] * vy + R[6] * vz;
    float vb_y = R[1] * vx + R[4] * vy + R[7] * vz;
    float vb_z = R[2] * vx + R[5] * vy + R[8] * vz;

    int gc = e->ekf_gate_idx % h->num_gates;
    int gn = (gc + 1) % h->num_gates;
    Target cur = h->gates_map[gc];
    Target nxt = h->gates_map[gn];
    cur.pos.x += e->x[EKF_GATE0 + 3 * gc]; cur.pos.y += e->x[EKF_GATE0 + 3 * gc + 1]; cur.pos.z += e->x[EKF_GATE0 + 3 * gc + 2];
    nxt.pos.x += e->x[EKF_GATE0 + 3 * gn]; nxt.pos.y += e->x[EKF_GATE0 + 3 * gn + 1]; nxt.pos.z += e->x[EKF_GATE0 + 3 * gn + 2];

    float dcx = cur.pos.x - e->x[0], dcy = cur.pos.y - e->x[1], dcz = cur.pos.z - e->x[2];
    float tcb_x = R[0] * dcx + R[3] * dcy + R[6] * dcz;
    float tcb_y = R[1] * dcx + R[4] * dcy + R[7] * dcz;
    float tcb_z = R[2] * dcx + R[5] * dcy + R[8] * dcz;

    float nx = cur.normal.x, ny = cur.normal.y, nz = cur.normal.z;
    float nb_x = R[0] * nx + R[3] * ny + R[6] * nz;
    float nb_y = R[1] * nx + R[4] * ny + R[7] * nz;
    float nb_z = R[2] * nx + R[5] * ny + R[8] * nz;

    float dnx = nxt.pos.x - e->x[0], dny = nxt.pos.y - e->x[1], dnz = nxt.pos.z - e->x[2];
    float tnb_x = R[0] * dnx + R[3] * dny + R[6] * dnz;
    float tnb_y = R[1] * dnx + R[4] * dny + R[7] * dnz;
    float tnb_z = R[2] * dnx + R[5] * dny + R[8] * dnz;

    float vdenom = h->prof.max_vel * 1.7320508f;
    float wdenom = h->prof.max_omega;
    obs[0] = clampf(vb_x / vdenom, -2.0f, 2.0f);
    obs[1] = clampf(vb_y / vdenom, -2.0f, 2.0f);
    obs[2] = clampf(vb_z / vdenom, -2.0f, 2.0f);
    obs[3] = clampf(e->omega_est[0] / wdenom, -2.0f, 2.0f);
    obs[4] = clampf(e->omega_est[1] / wdenom, -2.0f, 2.0f);
    obs[5] = clampf(e->omega_est[2] / wdenom, -2.0f, 2.0f);
    obs[6] = -R[6]; obs[7] = -R[7]; obs[8] = -R[8];
    obs[9]  = tanhf(tcb_x * 0.2f); obs[10] = tanhf(tcb_y * 0.2f); obs[11] = tanhf(tcb_z * 0.2f);
    obs[12] = tanhf(tcb_x * 2.0f); obs[13] = tanhf(tcb_y * 2.0f); obs[14] = tanhf(tcb_z * 2.0f);
    obs[15] = nb_x; obs[16] = nb_y; obs[17] = nb_z;
    obs[18] = tanhf(tnb_x * 0.2f); obs[19] = tanhf(tnb_y * 0.2f); obs[20] = tanhf(tnb_z * 0.2f);
    obs[21] = tanhf((float)e->blind_steps * 0.02f);
    obs[22] = e->x[7] - 1.0f;
}

void ekf_api_get_obs(const EkfHandle* h, float obs_out[23]) {
    ekf_api_build_obs(h, obs_out);
}

// Run one 100 Hz EKF tick with REAL external inputs only (zero true state!):
// - cmd_sent[4]: action sent by the policy on the previous tick
// - has_cam: 1 if a new (already-delayed) camera frame arrived this tick
// - nquads, quads_uv[nquads*8], quads_valid[nquads*4], quads_color[nquads]: real detector output!
void ekf_api_step(EkfHandle* h, const float cmd_sent[4], int has_cam, int nquads,
        const float* quads_uv, const int* quads_valid, const int* quads_color,
        float obs_out[23], float state_out[11], int* gate_idx_out) {
    FpvEkf* e = &h->ekf;
    const float dt = ACTION_DT;

    // Store sent command in act_ring and compute expected FC-applied command (same as drone.h).
    memcpy(h->act_ring[h->act_head], cmd_sent, 4 * sizeof(float));
    float avg[4] = {0, 0, 0, 0};
    int nl = 0;
    for (int L = h->act_lag_min; L <= h->act_lag_max; L++, nl++) {
        int src = (h->act_head - L + DRONE_HIST) % DRONE_HIST;
        for (int k = 0; k < 4; k++) avg[k] += h->act_ring[src][k];
    }
    float tau = 0.5f * h->cmd_lag_max;
    float al = tau > 1e-4f ? 1.0f - expf(-dt / tau) : 1.0f;
    float cmd_nom[4];
    for (int k = 0; k < 4; k++) {
        e->cmd_model[k] += al * (avg[k] / (float)(nl > 0 ? nl : 1) - e->cmd_model[k]);
        cmd_nom[k] = e->cmd_model[k];
    }
    h->act_head = (h->act_head + 1) % DRONE_HIST;

    // Fuse any newly arrived delayed CRSF ATTITUDE packet BEFORE ekf_predict rotates thrust!
    if (h->has_new_crsf) {
        int cdel = h->crsf_delay < 0 ? 0 : (h->crsf_delay >= DRONE_HIST ? DRONE_HIST - 1 : h->crsf_delay);
        int csrc = (e->ring_head - cdel + DRONE_HIST) % DRONE_HIST;
        float dr = ekf_wrap_pi(h->latest_crsf[0] - e->rpy_hist[csrc][0]);
        float dp = h->latest_crsf[1] - e->rpy_hist[csrc][1];
        float dy = ekf_wrap_pi(h->latest_crsf[2] - e->rpy_hist[csrc][2]);
        e->rpy_cur[0] = ekf_wrap_pi(e->rpy_cur[0] + EKF_CRSF_GAIN * dr);
        e->rpy_cur[1] = clampf(e->rpy_cur[1] + EKF_CRSF_GAIN * dp, -EKF_PITCH_LIM, EKF_PITCH_LIM);
        e->rpy_cur[2] = ekf_wrap_pi(e->rpy_cur[2] + EKF_CRSF_GAIN * dy);
        for (int k = 0; k < DRONE_HIST; k++) {
            e->rpy_hist[k][0] = ekf_wrap_pi(e->rpy_hist[k][0] + EKF_CRSF_GAIN * dr);
            e->rpy_hist[k][1] = clampf(e->rpy_hist[k][1] + EKF_CRSF_GAIN * dp, -EKF_PITCH_LIM, EKF_PITCH_LIM);
            e->rpy_hist[k][2] = ekf_wrap_pi(e->rpy_hist[k][2] + EKF_CRSF_GAIN * dy);
        }
        e->crsf_age = 0;
        h->has_new_crsf = 0;
    }

    // Predict using nominal shadow actuator + Euler-rate kinematics (no true_state!).
    // Pass crsf_div=0 so ekf_predict skips internal CRSF sampling; we fused real CRSF above.
    g_crsf_div = 0; g_crsf_delay = 0; g_crsf_acc_bias = 0.0f;
    State dummy_st = {0};
    unsigned int dummy_rng = 1u;
    ekf_predict(e, &h->prof, h->ccfg.max_thrust_ratio, h->action_mode, h->ccfg.max_rate,
        h->angle_lim_rad, h->angle_kp, cmd_nom, &dummy_st, h->step_idx, &dummy_rng, &h->ccfg);
    g_crsf_div = 4; g_crsf_delay = 2;

    // Fuse real incoming (already-delayed!) camera detections via RANSAC consensus!
    // Write incoming detections at ring_head and call ekf_update_cam_ransac with
    // obs_latency_true = 0 (already delayed!) and obs_latency_nom = h->obs_lag_nom!
    EkfCamFrame* cf = &e->cam_ring[e->ring_head];
    memset(cf, 0, sizeof(EkfCamFrame));
    cf->has_frame = has_cam;
    if (has_cam && nquads > 0) {
        int nq = nquads < EKF_MAX_QUADS ? nquads : EKF_MAX_QUADS;
        cf->nquads = nq;
        for (int q = 0; q < nq; q++) {
            memcpy(cf->quad[q], &quads_uv[8 * q], 8 * sizeof(float));
            memcpy(cf->qvalid[q], &quads_valid[4 * q], 4 * sizeof(int));
            cf->quad_color[q] = quads_color[q];
            cf->quad_truth[q] = -1; // unknown in real life!
        }
    }

    Target gref[EKF_MAX_GATES];
    for (int g = 0; g < h->num_gates; g++) {
        gref[g] = h->gates_map[g];
        gref[g].pos.x += e->x[EKF_GATE0 + 3 * g + 0];
        gref[g].pos.y += e->x[EKF_GATE0 + 3 * g + 1];
        gref[g].pos.z += e->x[EKF_GATE0 + 3 * g + 2];
    }
    if (has_cam) {
        ekf_update_cam_ransac(e, gref, h->num_gates, h->cam_pitch_nom_rad,
            0, h->obs_lag_nom, &h->stats);
    } else {
        e->blind_steps++;
    }

    // Advance EKF's own target gate index purely from EKF position estimate!
    int gi = e->ekf_gate_idx % h->num_gates;
    const Target* gg = &gref[gi];
    Vec3 p_now = (Vec3){e->x[0], e->x[1], e->x[2]};
    float pd = dot3(sub3(e->ekf_prev_pos, gg->pos), gg->normal);
    float nd = dot3(sub3(p_now, gg->pos), gg->normal);
    float dist = norm3(sub3(p_now, gg->pos));
    if (pd < 0.0f && dist < 1.3f) e->ekf_approached = 1;
    if ((pd < 0.0f && nd >= 0.0f && dist < gg->radius + 0.45f) ||
            (e->ekf_approached && nd > 0.20f && dist < 1.2f)) {
        e->ekf_gate_idx = (gi + 1) % h->num_gates;
        e->ekf_approached = 0;
    }
    e->ekf_prev_pos = p_now;

    e->ring_head = (e->ring_head + 1) % DRONE_HIST;
    h->step_idx++;

    ekf_api_build_obs(h, obs_out);
    if (state_out != NULL) {
        for (int k = 0; k < 8; k++) state_out[k] = e->x[k];
        state_out[8] = e->rpy_cur[0];
        state_out[9] = e->rpy_cur[1];
        state_out[10] = ekf_wrap_pi(e->rpy_cur[2] - e->x[6]);
    }
    if (gate_idx_out != NULL) *gate_idx_out = e->ekf_gate_idx;
}
