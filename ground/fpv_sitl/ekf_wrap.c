// Deployable C wrapper around ocean/drone/fpv_ekf.h (16-state Error-State Quaternion VIO EKF)
// for rendered SITL, MuJoCo, PyBullet, and real-world laptop flight.
// Compiles to libfpv_ekf.so (bit-for-bit identical filter to PufferLib training).

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "dronelib.h"
#include "physics.h"

#define DRONE_MAX_LATENCY 16
#define DRONE_HIST (DRONE_MAX_LATENCY + 1)

#include "fpv_ekf.h"

typedef struct {
    FpvEkf ekf;
    DroneProfile prof;
    CtbrConfig ccfg;
    Target gates_map[EKF_MAX_GATES];
    int num_gates;
    FpvBox obstacles[FPV_MAX_OBSTACLES];
    int n_obstacles;
    float room_bounds[6]; // x_min, x_max, y_min, y_max, z_min, z_max
    int action_mode;
    int on_ground;
    float floor_z;
    float mount_init[3];
    int dyn_gate_init;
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
    h->prof = DRONE_PROFILES[(profile_id >= 0 && profile_id < NUM_DRONE_PROFILES) ? profile_id : 1];
    h->action_mode = action_mode;
    float kp = (profile_id == 2) ? 65.0f : ((profile_id >= 1) ? 60.0f : 16.0f);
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
    h->dyn_gate_init = -1;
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

void ekf_api_set_obstacles(EkfHandle* h, int n_obs, const float* boxes_flat) {
    h->n_obstacles = n_obs < FPV_MAX_OBSTACLES ? (n_obs > 0 ? n_obs : 0) : FPV_MAX_OBSTACLES;
    for (int i = 0; i < h->n_obstacles; i++) {
        h->obstacles[i] = (FpvBox){
            boxes_flat[6 * i + 0], boxes_flat[6 * i + 1], boxes_flat[6 * i + 2],
            boxes_flat[6 * i + 3], boxes_flat[6 * i + 4], boxes_flat[6 * i + 5],
        };
    }
}

void ekf_api_set_room(EkfHandle* h, float x_min, float x_max, float y_min, float y_max,
        float z_min, float z_max) {
    h->room_bounds[0] = x_min; h->room_bounds[1] = x_max;
    h->room_bounds[2] = y_min; h->room_bounds[3] = y_max;
    h->room_bounds[4] = z_min; h->room_bounds[5] = z_max;
}

void ekf_api_get_prox6(const EkfHandle* h, float out6[6]) {
    const FpvEkf* e = &h->ekf;
    float R[9];
    ekf_quat_to_R(e->quat, R);
    fpv_compute_prox6(e->pos, R, h->obstacles, h->n_obstacles,
        h->room_bounds[0], h->room_bounds[1],
        h->room_bounds[2], h->room_bounds[3],
        h->room_bounds[4], h->room_bounds[5], out6);
}

float ekf_api_get_slot_narrow(const EkfHandle* h) {
    if (h->num_gates <= 0) return 0.0f;
    int gc = h->ekf.ekf_gate_idx % h->num_gates;
    return fpv_gate_slot_narrow(&h->gates_map[gc], h->obstacles, h->n_obstacles);
}

void ekf_api_set_obs_lag(EkfHandle* h, int obs_lag_nom) {
    if (obs_lag_nom < 0) obs_lag_nom = 0;
    if (obs_lag_nom >= DRONE_HIST) obs_lag_nom = DRONE_HIST - 1;
    h->obs_lag_nom = obs_lag_nom;
}

void ekf_api_set_dyn_gate(EkfHandle* h, int dyn_idx) {
    h->dyn_gate_init = dyn_idx;
    if (dyn_idx >= 0 && dyn_idx < h->num_gates) {
        ekf_init_dyn_gate(&h->ekf, dyn_idx, h->gates_map[dyn_idx].pos);
    } else {
        h->ekf.dyn_gate_idx = -1;
    }
}

void ekf_api_get_dyn_pos(const EkfHandle* h, float out3[3]) {
    out3[0] = h->ekf.dyn_pos.x;
    out3[1] = h->ekf.dyn_pos.y;
    out3[2] = h->ekf.dyn_pos.z;
}

void ekf_api_get_dyn_vel_body(const EkfHandle* h, float out3[3]) {
    const FpvEkf* e = &h->ekf;
    if (h->num_gates <= 0 || e->dyn_gate_idx < 0 || (e->ekf_gate_idx % h->num_gates) != e->dyn_gate_idx) {
        out3[0] = out3[1] = out3[2] = 0.0f;
        return;
    }
    float R[9];
    ekf_quat_to_R(e->quat, R);
    float vx = e->dyn_vel.x, vy = e->dyn_vel.y, vz = e->dyn_vel.z;
    out3[0] = clampf((R[0] * vx + R[3] * vy + R[6] * vz) * 0.5f, -2.0f, 2.0f);
    out3[1] = clampf((R[1] * vx + R[4] * vy + R[7] * vz) * 0.5f, -2.0f, 2.0f);
    out3[2] = clampf((R[2] * vx + R[5] * vy + R[8] * vz) * 0.5f, -2.0f, 2.0f);
}

void ekf_api_set_on_ground(EkfHandle* h, int on_ground, float floor_z) {
    h->on_ground = on_ground ? 1 : 0;
    h->floor_z = floor_z;
    if (h->on_ground) {
        h->ekf.pos.z = floor_z;
        h->ekf.vel = (Vec3){0.0f, 0.0f, 0.0f};
        for (int m = 0; m < 4; m++) h->ekf.sh_rpm[m] = 0.0f;
        for (int k = 0; k < DRONE_HIST; k++) {
            h->act_ring[k][0] = -1.0f;
            h->act_ring[k][1] = h->act_ring[k][2] = h->act_ring[k][3] = 0.0f;
        }
        h->ekf.cmd_model[0] = -1.0f;
        h->ekf.cmd_model[1] = h->ekf.cmd_model[2] = h->ekf.cmd_model[3] = 0.0f;
    }
}

void ekf_api_set_mount(EkfHandle* h, float myaw, float mpitch, float mroll) {
    h->mount_init[0] = myaw;
    h->mount_init[1] = mpitch;
    h->mount_init[2] = mroll;
    h->ekf.mount[0] = myaw;
    h->ekf.mount[1] = mpitch;
    h->ekf.mount[2] = mroll;
    for (int k = 0; k < DRONE_HIST; k++) {
        h->ekf.mount_hist[k][0] = myaw;
        h->ekf.mount_hist[k][1] = mpitch;
        h->ekf.mount_hist[k][2] = mroll;
    }
}

void ekf_api_get_mount(const EkfHandle* h, float out3[3]) {
    out3[0] = h->ekf.mount[0];
    out3[1] = h->ekf.mount[1];
    out3[2] = h->ekf.mount[2];
}

void ekf_api_set_action_mode(EkfHandle* h, int action_mode) {
    h->action_mode = action_mode;
}

void ekf_api_reset(EkfHandle* h, const float init_pos[3], const float init_vel[3],
        const float init_rpy[3], int start_gate_idx) {
    Vec3 p0 = {init_pos[0], init_pos[1], init_pos[2]};
    Vec3 v0 = {init_vel[0], init_vel[1], init_vel[2]};
    Quat q0 = ekf_rpy_to_quat(init_rpy[0], init_rpy[1], init_rpy[2]);
    ekf_reset_init(&h->ekf, p0, v0, q0, 0.0f);
    // Preserve calibrated camera mount & dynamic moving-hoop index across reset!
    for (int c = 0; c < 3; c++) h->ekf.mount[c] = h->mount_init[c];
    for (int k = 0; k < DRONE_HIST; k++)
        for (int c = 0; c < 3; c++) h->ekf.mount_hist[k][c] = h->mount_init[c];
    if (h->dyn_gate_init >= 0 && h->dyn_gate_init < h->num_gates) {
        ekf_init_dyn_gate(&h->ekf, h->dyn_gate_init, h->gates_map[h->dyn_gate_init].pos);
    }
    h->ekf.ekf_gate_idx = start_gate_idx;
    h->ekf.ekf_approached = 0;
    for (int k = 0; k < DRONE_HIST; k++) {
        h->act_ring[k][0] = h->on_ground ? -1.0f : 0.0f;
        h->act_ring[k][1] = h->act_ring[k][2] = h->act_ring[k][3] = 0.0f;
    }
    h->ekf.cmd_model[0] = h->on_ground ? -1.0f : 0.0f;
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

// Takeoff interlock telemetry: returns 3D position std (m) from EKF covariance.
float ekf_api_pos_std(const EkfHandle* h) {
    const FpvEkf* e = &h->ekf;
    float tr = e->P[0][0] + e->P[1][1] + e->P[2][2];
    return tr > 0.0f ? sqrtf(tr) : 99.0f;
}

int ekf_api_blind_steps(const EkfHandle* h) {
    return h->ekf.blind_steps;
}

static void ekf_api_build_obs(const EkfHandle* h, float obs[23]) {
    if (h->num_gates <= 0) {
        memset(obs, 0, 23 * sizeof(float));
        return;
    }
    const FpvEkf* e = &h->ekf;
    float R[9];
    ekf_quat_to_R(e->quat, R);

    float vx = e->vel.x, vy = e->vel.y, vz = e->vel.z;
    float vb_x = R[0] * vx + R[3] * vy + R[6] * vz;
    float vb_y = R[1] * vx + R[4] * vy + R[7] * vz;
    float vb_z = R[2] * vx + R[5] * vy + R[8] * vz;

    int gc = e->ekf_gate_idx % h->num_gates;
    int gn = (gc + 1) % h->num_gates;
    const Target* cur = &h->gates_map[gc];
    const Target* nxt = &h->gates_map[gn];
    Vec3 cur_p = (gc == e->dyn_gate_idx) ? e->dyn_pos : cur->pos;
    Vec3 nxt_p = (gn == e->dyn_gate_idx) ? e->dyn_pos : nxt->pos;

    float dcx = cur_p.x - e->pos.x, dcy = cur_p.y - e->pos.y, dcz = cur_p.z - e->pos.z;
    float tcb_x = R[0] * dcx + R[3] * dcy + R[6] * dcz;
    float tcb_y = R[1] * dcx + R[4] * dcy + R[7] * dcz;
    float tcb_z = R[2] * dcx + R[5] * dcy + R[8] * dcz;

    float nx = cur->normal.x, ny = cur->normal.y, nz = cur->normal.z;
    float nb_x = R[0] * nx + R[3] * ny + R[6] * nz;
    float nb_y = R[1] * nx + R[4] * ny + R[7] * nz;
    float nb_z = R[2] * nx + R[5] * ny + R[8] * nz;

    float dnx = nxt_p.x - e->pos.x, dny = nxt_p.y - e->pos.y, dnz = nxt_p.z - e->pos.z;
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
    obs[22] = e->thrust_scale - 1.0f;
}

void ekf_api_get_obs(const EkfHandle* h, float obs_out[23]) {
    ekf_api_build_obs(h, obs_out);
}

// Run one 100 Hz ES-EKF tick with REAL external inputs only (zero true state!):
void ekf_api_step(EkfHandle* h, const float cmd_sent[4], int has_cam, int nquads,
        const float* quads_uv, const int* quads_valid, const int* quads_color,
        float obs_out[23], float state_out[11], int* gate_idx_out) {
    FpvEkf* e = &h->ekf;
    const float dt = ACTION_DT;

    // 1. Nominal delayed FC command model (identical to drone.h)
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

    // 2. Predict on SO(3) + R^3 (or hold stationary on floor while disarmed!)
    if (h->on_ground) {
        ekf_predict_on_ground(e, h->floor_z);
    } else {
        g_crsf_div = 0; g_crsf_delay = 0; g_crsf_acc_bias = 0.0f;
        ekf_predict(e, &h->prof, h->ccfg.max_thrust_ratio, h->action_mode, h->ccfg.max_rate,
            h->angle_lim_rad, h->angle_kp, cmd_nom, NULL, h->step_idx, NULL, &h->ccfg);
        g_crsf_div = 4; g_crsf_delay = 2;
    }

    // 3. Proper Kalman update from real delayed CRSF ATTITUDE packet (if arrived)
    if (h->has_new_crsf) {
        ekf_fuse_crsf(e, h->latest_crsf[0], h->latest_crsf[1], h->latest_crsf[2], h->crsf_delay);
        h->has_new_crsf = 0;
    }

    // 4. Fuse real incoming (already-delayed) camera detections via RANSAC consensus!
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
            cf->quad_truth[q] = -1;
        }
    }
    if (has_cam && h->num_gates > 0) {
        ekf_update_cam_ransac(e, h->gates_map, h->num_gates, h->cam_pitch_nom_rad,
            0, h->obs_lag_nom, &h->stats);
    } else {
        e->blind_steps++;
    }

    // 5. Advance EKF's own target gate index purely from EKF position estimate (with blind-pass recovery)
    if (h->num_gates > 0 && !h->on_ground) {
        int gi = e->ekf_gate_idx % h->num_gates;
        int gn = (gi + 1) % h->num_gates;
        const Target* gg = &h->gates_map[gi];
        const Target* gnext = &h->gates_map[gn];
        Vec3 gg_p = (gi == e->dyn_gate_idx) ? e->dyn_pos : gg->pos;
        Vec3 gn_p = (gn == e->dyn_gate_idx) ? e->dyn_pos : gnext->pos;
        Vec3 p_now = e->pos;
        float pd = dot3(sub3(e->ekf_prev_pos, gg_p), gg->normal);
        float nd = dot3(sub3(p_now, gg_p), gg->normal);
        float dist = norm3(sub3(p_now, gg_p));
        float dist_next = norm3(sub3(p_now, gn_p));
        float nd_next = dot3(sub3(p_now, gn_p), gnext->normal);
        if (pd < 0.0f && dist < 1.3f) e->ekf_approached = 1;
        int crossed = (pd < 0.0f && nd >= 0.0f && dist < gg->radius + 0.35f) ||
                      (e->ekf_approached && nd > 0.20f && dist < 1.05f);
        // Blind-pass recovery: passed gate during RF/vision dropout and already heading into next gate!
        int blind_passed = (nd > 0.45f && nd_next < 0.0f && dist_next < dist && dist_next < 1.35f);
        if (crossed || blind_passed) {
            e->ekf_gate_idx = gn;
            e->ekf_approached = 0;
        }
        e->ekf_prev_pos = p_now;
    } else {
        e->ekf_prev_pos = e->pos;
    }

    e->ring_head = (e->ring_head + 1) % DRONE_HIST;
    h->step_idx++;

    ekf_api_build_obs(h, obs_out);
    if (state_out != NULL) {
        state_out[0] = e->pos.x; state_out[1] = e->pos.y; state_out[2] = e->pos.z;
        state_out[3] = e->vel.x; state_out[4] = e->vel.y; state_out[5] = e->vel.z;
        state_out[6] = e->yaw_bias;
        state_out[7] = e->thrust_scale;
        float r, p, y;
        ekf_quat_to_rpy(e->quat, &r, &p, &y);
        state_out[8] = r; state_out[9] = p; state_out[10] = y;
    }
    if (gate_idx_out != NULL) *gate_idx_out = e->ekf_gate_idx;
}
