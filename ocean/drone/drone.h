// Originally made by Sam Turner and Finlay Sanders, 2025.
// Included in pufferlib under the original project's MIT license.
// https://github.com/tensaur/drone
//
// 5c API port of Fin's multitask drone (PR #599 / FinlaySanders/4.0).

#pragma once

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "dronelib.h"
#include "physics.h"
typedef float obs_t;
#include "pufferenv.h"

// 5c API surface (pufferl / puffercpu)
#define OBS_SIZE DRONE_OBS_SIZE
#define NUM_ATNS 4
#define ACT_SIZES {1, 1, 1, 1}
#define MAX_DRONES 256
// Train is 100 Hz. Eval is 60 fps, so puffercpu emits 5 steps per 3 frames.
#define PUF_STEPS_PER_SEC 100

typedef Env DroneEnv;

typedef enum {
    TASK_HOVER = 0,
    TASK_RACE = 1,
    TASK_SPHERE = 2,
    TASK_CUBE = 3,
    TASK_FLAG = 4,
    TASK_ROOM = 5,
    TASK_FPV_RACE = 6,
} TaskType;

#define NUM_TASKS 7

typedef enum {
    ACTION_MOTOR = 0, // 4 direct motor commands (upstream default)
    ACTION_CTBR = 1,  // collective thrust + body rates through a rate controller
    ACTION_ANGLE = 2, // collective thrust + roll/pitch angles + yaw rate (Betaflight ANGLE)
} ActionMode;

// Observation/action delay ring size: up to DRONE_MAX_LATENCY policy steps (10 ms each).
#define DRONE_MAX_LATENCY 8
#define DRONE_HIST (DRONE_MAX_LATENCY + 1)

#include "fpv_ekf.h"

// Default rate-controller gains per profile (see physics.h CTBR); tuned on step
// responses: whoop ~60 ms to 90% with ~3% overshoot, Crazyflie ~240 ms (slow motors).
static const float CTBR_DEFAULT_KP[NUM_DRONE_PROFILES] = {16.0f, 60.0f};
static const float CTBR_DEFAULT_KD[NUM_DRONE_PROFILES] = {1.0f, 1.0f};

typedef struct {
    float dist;
    float prev_dist;
    float vel;
    float omega;
} StepCache;

typedef struct {
    float n;
    float perf;
    float score;
    float keys[4];
} TaskLog;

typedef struct Log Log;
struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    TaskLog task[NUM_TASKS];
    float n;
};

typedef struct Client Client;

struct Env {
    Client* client;
    Agent agents[MAX_DRONES];
    int num_agents;
    int tag;
    int boundary_reached;
    unsigned int rng;

    Drone* drones;
    // Host-only SIMD kernel. void* so Env stays CUDA-device-safe (no GCC vectors).
    void* physics;
    Log log;

    TaskType task;
    void* task_config;
    void* task_state;

    // Shared reward shaping
    float alpha_vel;
    float alpha_omega;
    float alpha_action;

    // Domain randomisation
    float dr;
    float oob_penalty; // subtracted from the task reward on the step that ends an episode out of bounds

    // Physics integrator (0=RK4, 1=RK2)
    int integrator;

    // Airframe, action interface, and sensing realism. Defaults (crazyflie, motor,
    // no latency, no noise) reproduce the upstream env exactly.
    int profile_id;
    DroneProfile profile;
    int action_mode;
    CtbrConfig ctbr;
    void* ctbr_state;       // CtbrStatev*, host-only (GCC vectors)
    int obs_latency_min, obs_latency_max;  // policy steps, sampled per episode
    int act_latency_min, act_latency_max;
    float obs_noise_pos;    // m, std on the drone position (target offset)
    float obs_noise_vel;    // m/s
    float obs_noise_att;    // rad, std of a random small rotation
    float obs_noise_omega;  // rad/s
    int* obs_latency;       // [num_agents]
    int* act_latency;
    int* hist_head;
    int* hist_fresh;        // 1 after reset: fill the rings with the first sample
    float* obs_hist;        // [num_agents][DRONE_HIST][OBS_SIZE]
    float* act_hist;        // [num_agents][DRONE_HIST][4]
    float* act_cmd;         // [num_agents][4] actions actually applied this tick

    // Heavy domain randomization, sampled per drone per episode. All off by default; rng
    // draws only happen for enabled keys, so the default behaviour is unchanged.
    float thrust_scale_min, thrust_scale_max;  // extra k_thrust scale on top of dr
    float thrust_drift;      // max fractional k_thrust change over an episode (battery sag)
    float thrust_curve_min, thrust_curve_max;  // CTBR thrust curve exponent (1 = exact)
    float rate_gain_dr;      // +- fraction on the rate loop kp and kd
    float rate_scale_dr;     // +- fraction on max_rate (the FC's rates differ from the sim's)
    float cmd_lag_max;       // s, command smoothing time constant ~ U(0, max)
    float ext_force_dr;      // constant world force per axis ~ U(-x, x) * m g
    float com_offset_max;    // m, centre of mass offset per body axis -> torque m g * offset
    float obs_freeze_prob;   // per step: a tracking dropout starts ...
    int obs_freeze_max;      // ... and freezes the observation for U(1, max) steps
    CtbrConfig* ctbr_drone;  // [num_agents] per-drone rate loop / thrust model
    float* k_thrust0;        // [num_agents] k_thrust at episode start
    float* thrust_drift_rate;// [num_agents] fractional k_thrust change per step
    float* cmd_alpha;        // [num_agents] smoothing factor per step (1 = no lag)
    float* cmd_filt;         // [num_agents][4]
    int* obs_frozen;         // [num_agents] frozen observation steps left

    // Cached task configs so TAB can switch hover/race/sphere/cube/flag.
    float hover_target_dist;
    float alpha_hover;
    float hover_alpha_dist;
    float sphere_radius;
    int hover_horizon;
    int max_rings;
    float ring_reward;
    float race_alpha_dist;
    int race_horizon;
    float room_x, room_y, room_z;
    float room_wall_margin;
    float room_step_max;
    int room_hold_steps;
    float room_crash_penalty;
    int room_horizon;

    // Onboard FPV racing + Betaflight ANGLE mode (all opt-in, neutral by default).
    int obs_mode;            // 0 = state obs (default), 1 = onboard FPV gate corners
    int fpv_use_att;         // 1 = include noisy CRSF gravity vector in obs[18..20]
    float fpv_cam_pitch;     // deg upward camera tilt
    float fpv_corner_noise;  // normalized [-1, 1] detector corner std
    float fpv_drop_prob;     // per-camera-frame gate detector miss probability
    float fpv_cam_hz;        // camera frame rate (e.g. 60 Hz; <=0 = every 100 Hz tick)
    float angle_limit_deg;   // Betaflight ANGLE mode max tilt (deg)
    float angle_kp;          // Betaflight ANGLE mode P gain (rad/s per rad)
    float fpv_room_x, fpv_room_y, fpv_room_z;
    float fpv_gate_radius;
    float fpv_drone_radius;
    float fpv_center_weight;
    float fpv_vel_cap;
    int fpv_num_gates;
    float fpv_gate_reward;
    int fpv_horizon;
    float* fpv_cam_pitch_rad; // [num_agents] per-episode camera mount pitch (rad)
    float* fpv_cam_phase;     // [num_agents] random camera frame phase in [0, 1)
    int* fpv_last_frame;      // [num_agents] last sampled camera frame index
    float* fpv_cam_obs;       // [num_agents * 14] held camera features between frames
    FpvEkf* ekf;              // [num_agents] visual-inertial EKF (obs_mode == 2)
    // Realistic gate detector for the EKF (obs_mode == 2). fpv_det_mode 0 = labeled corners
    // of the next gates (default, legacy); 1 = unlabeled corner points of ALL gates in view
    // (either side), with per-corner misses, clutter false positives and floor reflections;
    // the EKF must associate them to the gate map itself.
    int fpv_det_mode;
    float fpv_corner_drop;    // per-corner miss probability (mode 1)
    float fpv_fp_rate;        // mean clutter false-positive points per frame (Poisson, mode 1)
    float fpv_reflect_prob;   // per-gate per-frame chance its floor reflection is detected (mode 1)
    float fpv_min_gate_size;  // min apparent gate width in normalized u units to detect (mode 1)
    float fpv_max_oblique_deg; // mode 2: gates viewed more edge-on than this are not detected
    int fpv_color_gates;      // mode 2: gates carry unique RGB colors, top bar != bottom bar
    float fpv_color_err;      // prob. a gate outline's color is misread as another gate's
    float fpv_reflect_reject; // prob. the flipped color order of a reflection is recognized
    // Static clutter (mode 2): bright square-ish things fixed in the room for the whole track:
    // windows/screens on walls, lamps in the room, and adversarial gate-sized "fake gates".
    float fpv_map_pos_err;    // gate map position error std (m), per axis per gate
    float fpv_map_ang_err;    // gate map orientation error std (deg), yaw and tilt
    float fpv_gate_roll_err;  // true gates lean sideways by N(0, this) deg; map assumes level
    float fpv_mount_err;      // camera mount yaw/roll error std (deg), per episode
    float fpv_lens_k_err;     // residual radial distortion after calibration, std of k
    float* fpv_cam_err;       // [num_agents * 3] mount yaw, mount roll (rad), lens k
    int fpv_map_persist;      // 1 = refined gate map carries over across episodes on a track
    int fpv_hover_calib;      // 1 = EKF starts with a hover-calibrated thrust scale
    int fpv_spawn_mode;       // 0 = legacy spawn, 1 = safe (no wall-clamped oblique starts)
    int fpv_obs_truth;        // ABLATION: bitmask of estimate parts replaced by truth in obs
    int fpv_ekf_gate_switch;  // 1 = advance target gate from EKF pos (zero truth in target selection)
    int fpv_crsf_div;         // CRSF ATTITUDE divisor (4=25Hz, 8=12.5Hz, 10=10Hz, 0=off)
    int fpv_crsf_delay;       // CRSF ATTITUDE delay in 10ms ticks (default 2=20ms)
    float fpv_crsf_acc_bias;  // Betaflight high-G Mahony AHRS bias strength (0=off, 1=harsh)
    float drag2_min;          // quadratic aerodynamic drag min N/(m/s)^2
    float drag2_max;          // quadratic aerodynamic drag max N/(m/s)^2
    float gust_std;           // OU turbulence gust force std in units of m*g
    int fpv_obs_lag_err;      // random +-N tick mismatch between true obs_latency and EKF nominal lag
    float* gust_f;            // [num_agents * 3] current OU gust force (N)
    int* obs_lag_nom_err;     // [num_agents] per-episode EKF nominal lag error (ticks)
    int fpv_static_clutter;   // wall + interior objects per track
    int fpv_fake_gates;       // gate-sized bright squares per track (worst case)
    int fpv_n_clutter;
    Target fpv_clutter[32];
    EkfAssocStats assoc_stats;
};

// Task sampling fractions (set in puf_init for puf_log episode_frac keys)
static float task_fracs[NUM_TASKS];

// Forward decls used by tasks / render before includes
void reset_agent(DroneEnv* env, int idx);
void puf_close(DroneEnv* env);
void close_client(Client* client);

#include "tasklib.h"

void init(DroneEnv* env) {
    assert(env->num_agents > 0 && env->num_agents <= MAX_DRONES);
    env->drones = (Drone*)calloc(env->num_agents, sizeof(Drone));
    for (int i = 0; i < env->num_agents; i++)
        env->drones[i].target = (Target*)calloc(1, sizeof(Target));

    env->physics = calloc(1, sizeof(Physics));
    physics_init((Physics*)env->physics, env->num_agents, env->integrator);
    env->log = (Log){0};

    int n = env->num_agents;
    env->ctbr_state = ctbr_alloc(n);
    env->obs_latency = (int*)calloc(n, sizeof(int));
    env->act_latency = (int*)calloc(n, sizeof(int));
    env->hist_head = (int*)calloc(n, sizeof(int));
    env->hist_fresh = (int*)calloc(n, sizeof(int));
    env->obs_hist = (float*)calloc((size_t)n * DRONE_HIST * OBS_SIZE, sizeof(float));
    env->act_hist = (float*)calloc((size_t)n * DRONE_HIST * 4, sizeof(float));
    env->act_cmd = (float*)calloc((size_t)n * 4, sizeof(float));
    env->ctbr_drone = (CtbrConfig*)calloc(n, sizeof(CtbrConfig));
    env->k_thrust0 = (float*)calloc(n, sizeof(float));
    env->thrust_drift_rate = (float*)calloc(n, sizeof(float));
    env->cmd_alpha = (float*)calloc(n, sizeof(float));
    env->cmd_filt = (float*)calloc((size_t)n * 4, sizeof(float));
    env->obs_frozen = (int*)calloc(n, sizeof(int));
    env->fpv_cam_pitch_rad = (float*)calloc(n, sizeof(float));
    env->fpv_cam_phase = (float*)calloc(n, sizeof(float));
    env->fpv_last_frame = (int*)calloc(n, sizeof(int));
    env->fpv_cam_obs = (float*)calloc((size_t)n * 14, sizeof(float));
    env->fpv_cam_err = (float*)calloc((size_t)n * 3, sizeof(float));
    env->gust_f = (float*)calloc((size_t)n * 3, sizeof(float));
    env->obs_lag_nom_err = (int*)calloc(n, sizeof(int));
    env->ekf = (FpvEkf*)calloc(n, sizeof(FpvEkf));
    for (int i = 0; i < n; i++) {
        env->ctbr_drone[i] = env->ctbr;
        env->cmd_alpha[i] = 1.0f;
        env->fpv_cam_pitch_rad[i] = env->fpv_cam_pitch * ((float)M_PI / 180.0f);
        env->fpv_last_frame[i] = -1;
    }
}

// Per-episode domain randomization of one drone (keys in config/drone.ini).
static void drone_randomize(DroneEnv* env, int idx) {
    Drone* agent = &env->drones[idx];
    Params* p = &agent->params;
    unsigned int* rng = &env->rng;
    float mg = p->mass * p->gravity;
    if (env->thrust_scale_min != 1.0f || env->thrust_scale_max != 1.0f)
        p->k_thrust *= rndf(env->thrust_scale_min, env->thrust_scale_max, rng);
    env->k_thrust0[idx] = p->k_thrust;
    // Battery sag mostly lowers thrust over a flight; allow a little upward drift too.
    env->thrust_drift_rate[idx] = env->thrust_drift > 0.0f
        ? rndf(-env->thrust_drift, 0.3f * env->thrust_drift, rng) / (float)task_horizon(env) : 0.0f;
    if (env->ext_force_dr > 0.0f) {
        p->ext_fx = mg * rndf(-env->ext_force_dr, env->ext_force_dr, rng);
        p->ext_fy = mg * rndf(-env->ext_force_dr, env->ext_force_dr, rng);
        p->ext_fz = mg * rndf(-env->ext_force_dr, env->ext_force_dr, rng);
    }
    if (env->com_offset_max > 0.0f) {
        // Thrust m g along body z applied at the centre of mass offset (ox, oy).
        float ox = rndf(-env->com_offset_max, env->com_offset_max, rng);
        float oy = rndf(-env->com_offset_max, env->com_offset_max, rng);
        p->ext_tx = oy * mg;
        p->ext_ty = -ox * mg;
    }
    if (env->drag2_max > 0.0f) {
        p->b_drag2 = rndf(env->drag2_min, env->drag2_max, rng);
    } else {
        p->b_drag2 = 0.0f;
    }
    env->gust_f[3 * idx + 0] = env->gust_f[3 * idx + 1] = env->gust_f[3 * idx + 2] = 0.0f;
    if (env->fpv_obs_lag_err > 0) {
        int span = 2 * env->fpv_obs_lag_err + 1;
        env->obs_lag_nom_err[idx] = (int)(rand_r(rng) % (unsigned int)span) - env->fpv_obs_lag_err;
    } else {
        env->obs_lag_nom_err[idx] = 0;
    }
    CtbrConfig* c = &env->ctbr_drone[idx];
    *c = env->ctbr;
    if (env->rate_gain_dr > 0.0f) {
        c->kp *= rndf(1.0f - env->rate_gain_dr, 1.0f + env->rate_gain_dr, rng);
        c->kd *= rndf(1.0f - env->rate_gain_dr, 1.0f + env->rate_gain_dr, rng);
    }
    if (env->rate_scale_dr > 0.0f)
        c->max_rate *= rndf(1.0f - env->rate_scale_dr, 1.0f + env->rate_scale_dr, rng);
    if (env->thrust_curve_min != 1.0f || env->thrust_curve_max != 1.0f)
        c->thrust_curve = rndf(env->thrust_curve_min, env->thrust_curve_max, rng);
    env->cmd_alpha[idx] = 1.0f;
    if (env->cmd_lag_max > 0.0f) {
        float tau = rndf(0.0f, env->cmd_lag_max, rng);
        env->cmd_alpha[idx] = tau > 1e-4f ? 1.0f - expf(-ACTION_DT / tau) : 1.0f;
    }
    memset(&env->cmd_filt[4 * idx], 0, 4 * sizeof(float));
    env->obs_frozen[idx] = 0;
}

static inline int drone_sample_latency(DroneEnv* env, int lo, int hi) {
    if (hi <= lo) return lo;
    return lo + (int)(rand_r(&env->rng) % (unsigned int)(hi - lo + 1));
}

// Sensing pipeline is idealized (upstream behaviour) when there is no delay and no noise.
static inline bool drone_ideal_obs(const DroneEnv* env) {
    return env->obs_mode == 0 && env->obs_latency_max == 0 && env->obs_noise_pos == 0.0f &&
        env->obs_noise_vel == 0.0f && env->obs_noise_att == 0.0f &&
        env->obs_noise_omega == 0.0f && env->obs_freeze_prob == 0.0f;
}

void add_log(DroneEnv* env, int idx, StepCache* cache) {
    Drone* agent = &env->drones[idx];
    env->log.episode_return += agent->episode_return;
    env->log.episode_length += agent->episode_length;
    env->log.n += 1.0f;
    task_log(env, agent, idx, &env->log, cache);
}

void reset_agent(DroneEnv* env, int idx) {
    Drone* agent = &env->drones[idx];
    Target* target = agent->target;
    memset(agent, 0, sizeof(Drone));
    agent->target = target;

    init_drone(agent, &env->rng, env->dr, &env->profile);
    drone_randomize(env, idx);
    task_reset(env, agent, idx);
    physics_set_drone((Physics*)env->physics, idx, &agent->params, &agent->state);
    agent->prev_pos = agent->state.pos;

    ctbr_reset_drone((CtbrStatev*)env->ctbr_state, idx, agent->state.omega);
    env->obs_latency[idx] = drone_sample_latency(env, env->obs_latency_min, env->obs_latency_max);
    env->act_latency[idx] = drone_sample_latency(env, env->act_latency_min, env->act_latency_max);
    env->hist_fresh[idx] = 1;  // observation ring is refilled with the first sample
    // Before its first command arrives the FC holds the neutral command (hover/centered).
    memset(&env->act_hist[(size_t)idx * DRONE_HIST * 4], 0, DRONE_HIST * 4 * sizeof(float));
    if (env->obs_mode != 0) {
        float pitch_deg = env->fpv_cam_pitch;
        if (env->dr > 0.0f) pitch_deg += rndf(-3.0f, 3.0f, &env->rng);
        env->fpv_cam_pitch_rad[idx] = pitch_deg * ((float)M_PI / 180.0f);
        float* ce = &env->fpv_cam_err[3 * idx];
        ce[0] = ce[1] = ce[2] = 0.0f;
        if (env->fpv_mount_err > 0.0f) {
            ce[0] = env->fpv_mount_err * ((float)M_PI / 180.0f) * rndn(&env->rng);
            ce[1] = env->fpv_mount_err * ((float)M_PI / 180.0f) * rndn(&env->rng);
        }
        if (env->fpv_lens_k_err > 0.0f) ce[2] = env->fpv_lens_k_err * rndn(&env->rng);
        env->fpv_cam_phase[idx] = rndf(0.0f, 1.0f, &env->rng);
        env->fpv_last_frame[idx] = -1;
        memset(&env->fpv_cam_obs[(size_t)idx * 14], 0, 14 * sizeof(float));
        if (env->obs_mode == 2) {
            // fpv_hover_calib: the race starts after a takeoff hover, during which the hover
            // throttle reveals the thrust scale to ~2% (emulated from the true airframe).
            float thr_prior = -1.0f;
            if (env->fpv_hover_calib) {
                float s_true = (agent->params.k_thrust / env->profile.k_thrust) * (env->profile.mass / agent->params.mass);
                thr_prior = s_true * (1.0f + 0.02f * rndn(&env->rng));
            }
            // fpv_map_persist: the refined gate map survives the reset (later laps / flights on
            // the same track start from what earlier ones learned); drone states start fresh.
            FpvEkf* ek = &env->ekf[idx];
#if EKF_MAP_REFINE
            enum { NG3 = 3 * EKF_MAX_GATES };
            float keep_x[NG3], keep_P[NG3][NG3];
            int keep = 0, track = 0;
            if (env->task == TASK_FPV_RACE) track = ((const FpvRaceState*)env->task_state)->track_id;
            if (env->fpv_map_persist && track > 0 && ek->map_track == track) {
                keep = 1;
                for (int a = 0; a < NG3; a++) {
                    keep_x[a] = ek->x[EKF_GATE0 + a];
                    for (int b = 0; b < NG3; b++) keep_P[a][b] = ek->P[EKF_GATE0 + a][EKF_GATE0 + b];
                }
            }
#endif
            ekf_reset(ek, &agent->state, &env->rng, thr_prior);
            if (env->task == TASK_FPV_RACE) {
                ek->ekf_gate_idx = ((const FpvRaceState*)env->task_state)->gate_idx[idx];
                ek->ekf_approached = 0;
            }
#if EKF_MAP_REFINE
            if (keep) {
                for (int a = 0; a < NG3; a++) {
                    ek->x[EKF_GATE0 + a] = keep_x[a];
                    for (int b = 0; b < NG3; b++) ek->P[EKF_GATE0 + a][EKF_GATE0 + b] = keep_P[a][b];
                }
            }
            ek->map_track = track;
#endif
        }
    }
}

// What an external tracker + flight controller would report: the true state plus
// position/velocity/attitude/gyro noise. Only used when noise is configured.
static Drone drone_sensed(DroneEnv* env, const Drone* d) {
    Drone s = *d;
    // Draw only for configured noise: a latency-only setup then leaves the rng stream (and
    // so every later reset) as without noise.
    if (env->obs_noise_pos > 0.0f) {
        s.state.pos.x += env->obs_noise_pos * rndn(&env->rng);
        s.state.pos.y += env->obs_noise_pos * rndn(&env->rng);
        s.state.pos.z += env->obs_noise_pos * rndn(&env->rng);
    }
    if (env->obs_noise_vel > 0.0f) {
        s.state.vel.x += env->obs_noise_vel * rndn(&env->rng);
        s.state.vel.y += env->obs_noise_vel * rndn(&env->rng);
        s.state.vel.z += env->obs_noise_vel * rndn(&env->rng);
    }
    if (env->obs_noise_omega > 0.0f) {
        s.state.omega.x += env->obs_noise_omega * rndn(&env->rng);
        s.state.omega.y += env->obs_noise_omega * rndn(&env->rng);
        s.state.omega.z += env->obs_noise_omega * rndn(&env->rng);
    }
    if (env->obs_noise_att > 0.0f) {
        Quat dq = {1.0f,
            0.5f * env->obs_noise_att * rndn(&env->rng),
            0.5f * env->obs_noise_att * rndn(&env->rng),
            0.5f * env->obs_noise_att * rndn(&env->rng)};
        float n = sqrtf(dq.w * dq.w + dq.x * dq.x + dq.y * dq.y + dq.z * dq.z);
        dq = (Quat){dq.w / n, dq.x / n, dq.y / n, dq.z / n};
        s.state.quat = quat_mul(s.state.quat, dq);
    }
    return s;
}

// Unmodelled camera errors of the agent currently being rendered (thread-local: set by
// compute_ekf_observations before running the detector): mount yaw, mount roll, lens k.
static __thread float g_cam_err[3];

static inline int fpv_project_point(const Drone* d, Quat q_inv, float cp, float sp, Vec3 p,
        float* u, float* v, float* cz_out) {
    Vec3 b = quat_rotate(q_inv, sub3(p, d->state.pos));
    if (g_cam_err[0] != 0.0f) { // mount yaw error: rotate about body z
        float c = cosf(g_cam_err[0]), s_ = sinf(g_cam_err[0]);
        b = (Vec3){c * b.x - s_ * b.y, s_ * b.x + c * b.y, b.z};
    }
    float cz = b.x * cp + b.z * sp;
    if (cz <= 0.08f) return 0;
    float cx = -b.y, cy = b.x * sp - b.z * cp;
    if (g_cam_err[1] != 0.0f) { // mount roll error: rotate about the optical axis
        float c = cosf(g_cam_err[1]), s_ = sinf(g_cam_err[1]);
        float nx = c * cx - s_ * cy, ny = s_ * cx + c * cy;
        cx = nx; cy = ny;
    }
    *u = (cx / cz) / EKF_TAN_HFOV2;
    *v = (cy / cz) / EKF_TAN_VFOV2;
    if (g_cam_err[2] != 0.0f) { // residual radial distortion after lens calibration
        float r2 = (*u) * (*u) + (*v) * (*v);
        float f = 1.0f + g_cam_err[2] * r2;
        *u *= f; *v *= f;
    }
    *cz_out = cz;
    return 1;
}

// Project one upright square gate into an onboard wide-angle analog FPV camera
// (120 deg HFOV x 95 deg VFOV, pitched upward by cam_pitch_rad). Returns 1 if detected.
static int fpv_project_gate(const Drone* d, const Target* gate, float cam_pitch_rad,
        float noise_std, float drop_prob, unsigned int* rng, float out_uv[8]) {
    // 120 deg HFOV x 95 deg VFOV (EKF_TAN_HFOV2 / EKF_TAN_VFOV2), via fpv_project_point
    // so mount / lens errors and gate roll apply to every detector mode.
    if (drop_prob > 0.0f && rndf(0.0f, 1.0f, rng) < drop_prob) {
        memset(out_uv, 0, 8 * sizeof(float));
        return 0;
    }

    Vec3 corners[4]; // TL, TR, BR, BL (includes the physical gate's roll)
    ekf_gate_corners(gate, corners);

    Quat q_inv = quat_inverse(d->state.quat);
    float cp = cosf(cam_pitch_rad), sp = sinf(cam_pitch_rad);
    int in_view = 0;
    float uv[8];
    for (int k = 0; k < 4; k++) {
        float u, v, cz;
        if (!fpv_project_point(d, q_inv, cp, sp, corners[k], &u, &v, &cz)) {
            memset(out_uv, 0, 8 * sizeof(float));
            return 0;
        }
        if (fabsf(u) <= 1.05f && fabsf(v) <= 1.05f) in_view++;
        if (noise_std > 0.0f) {
            u += noise_std * rndn(rng);
            v += noise_std * rndn(rng);
        }
        uv[2 * k] = clampf(u, -1.5f, 1.5f);
        uv[2 * k + 1] = clampf(v, -1.5f, 1.5f);
    }
    if (in_view < 2) {
        memset(out_uv, 0, 8 * sizeof(float));
        return 0;
    }
    memcpy(out_uv, uv, 8 * sizeof(float));
    return 1;
}

static void compute_fpv_observations(DroneEnv* env) {
    for (int i = 0; i < env->num_agents; i++) {
        Drone* d = &env->drones[i];
        float* cam_obs = &env->fpv_cam_obs[(size_t)i * 14];
        bool sample_cam = env->hist_fresh[i] || env->fpv_cam_hz <= 0.0f;
        if (!sample_cam) {
            int fidx = (int)floorf(((float)d->episode_length + env->fpv_cam_phase[i]) *
                (env->fpv_cam_hz / 100.0f));
            if (fidx != env->fpv_last_frame[i]) {
                env->fpv_last_frame[i] = fidx;
                sample_cam = true;
            }
        } else if (env->fpv_cam_hz > 0.0f) {
            env->fpv_last_frame[i] = (int)floorf(((float)d->episode_length + env->fpv_cam_phase[i]) *
                (env->fpv_cam_hz / 100.0f));
        }

        if (sample_cam) {
            const Target* cur_gate = d->target;
            const Target* next_gate = NULL;
            if (env->task == TASK_FPV_RACE) {
                fpv_race_get_gates(env, i, &cur_gate, &next_gate);
            }
            float uv[8];
            int vis = fpv_project_gate(d, cur_gate, env->fpv_cam_pitch_rad[i],
                env->fpv_corner_noise, env->fpv_drop_prob, &env->rng, uv);
            memcpy(&cam_obs[0], uv, 8 * sizeof(float));
            cam_obs[8] = (float)vis;

            if (next_gate != NULL) {
                float nuv[8];
                int nvis = fpv_project_gate(d, next_gate, env->fpv_cam_pitch_rad[i],
                    env->fpv_corner_noise, env->fpv_drop_prob, &env->rng, nuv);
                if (nvis) {
                    float cu = 0.25f * (nuv[0] + nuv[2] + nuv[4] + nuv[6]);
                    float cv = 0.25f * (nuv[1] + nuv[3] + nuv[5] + nuv[7]);
                    float umin = nuv[0], umax = nuv[0], vmin = nuv[1], vmax = nuv[1];
                    for (int k = 1; k < 4; k++) {
                        if (nuv[2 * k] < umin) umin = nuv[2 * k];
                        if (nuv[2 * k] > umax) umax = nuv[2 * k];
                        if (nuv[2 * k + 1] < vmin) vmin = nuv[2 * k + 1];
                        if (nuv[2 * k + 1] > vmax) vmax = nuv[2 * k + 1];
                    }
                    cam_obs[9] = cu;
                    cam_obs[10] = cv;
                    cam_obs[11] = 0.5f * (umax - umin);
                    cam_obs[12] = 0.5f * (vmax - vmin);
                    cam_obs[13] = 1.0f;
                } else {
                    memset(&cam_obs[9], 0, 5 * sizeof(float));
                }
            } else {
                memset(&cam_obs[9], 0, 5 * sizeof(float));
            }
        }

        float* ring = &env->obs_hist[(size_t)i * DRONE_HIST * OBS_SIZE];
        int head = env->hist_head[i];
        float* dst = &ring[head * OBS_SIZE];
        memset(dst, 0, OBS_SIZE * sizeof(float));
        memcpy(&dst[0], cam_obs, 14 * sizeof(float));
        if (env->fpv_use_att) {
            Quat q = d->state.quat;
            if (env->obs_noise_att > 0.0f) {
                Quat dq = {1.0f,
                    0.5f * env->obs_noise_att * rndn(&env->rng),
                    0.5f * env->obs_noise_att * rndn(&env->rng),
                    0.5f * env->obs_noise_att * rndn(&env->rng)};
                float n = sqrtf(dq.w * dq.w + dq.x * dq.x + dq.y * dq.y + dq.z * dq.z);
                dq = (Quat){dq.w / n, dq.x / n, dq.y / n, dq.z / n};
                q = quat_mul(q, dq);
            }
            Vec3 down_body = quat_rotate(quat_inverse(q), (Vec3){0.0f, 0.0f, -1.0f});
            dst[18] = down_body.x;
            dst[19] = down_body.y;
            dst[20] = down_body.z;
        }
        if (env->hist_fresh[i]) {
            for (int h = 0; h < DRONE_HIST; h++)
                if (h != head) memcpy(&ring[h * OBS_SIZE], dst, OBS_SIZE * sizeof(float));
        }
        bool frozen = false;
        if (!env->hist_fresh[i]) {
            if (env->obs_frozen[i] > 0) {
                env->obs_frozen[i]--;
                frozen = true;
            } else if (env->obs_freeze_prob > 0.0f && rndf(0.0f, 1.0f, &env->rng) < env->obs_freeze_prob) {
                env->obs_frozen[i] = env->obs_freeze_max > 1
                    ? (int)(rand_r(&env->rng) % (unsigned int)env->obs_freeze_max) : 0;
                frozen = true;
            }
        }
        if (!frozen) {
            int src = (head - env->obs_latency[i] + DRONE_HIST) % DRONE_HIST;
            memcpy(env->agents[i].observations, &ring[src * OBS_SIZE], OBS_SIZE * sizeof(float));
        }
        // Laptop knows its own previous command with zero delay.
        float* obs = env->agents[i].observations;
        for (int k = 0; k < 4; k++)
            obs[14 + k] = d->episode_length > 0 ? d->prev_action[k] : 0.0f;
    }
}

// Normalized pixel of a world point in the drone's true onboard camera. Returns 0 if the
// point is behind the camera.
static inline int fpv_poisson(float lambda, unsigned int* rng) {
    if (lambda <= 0.0f) return 0;
    float L = expf(-lambda), p = 1.0f;
    int k = 0;
    do { k++; p *= rndf(0.0f, 1.0f, rng); } while (p > L && k < 64);
    return k - 1;
}

// Unlabeled detector: bright corner points of every gate in view (LED gates glow from both
// sides), floor reflections (mirror through z = 0) and random clutter, with no identities.
static void fpv_detect_points(DroneEnv* env, const Drone* d, float cam_pitch_rad,
        const Target* gates, int num_gates, EkfCamFrame* cf) {
    cf->npts = 0;
    if (env->fpv_drop_prob > 0.0f && rndf(0.0f, 1.0f, &env->rng) < env->fpv_drop_prob) return;
    Quat q_inv = quat_inverse(d->state.quat);
    float cp = cosf(cam_pitch_rad), sp = sinf(cam_pitch_rad);
    for (int g = 0; g < num_gates; g++) {
        float uc, vc, czc;
        if (!fpv_project_point(d, q_inv, cp, sp, gates[g].pos, &uc, &vc, &czc)) continue;
        if (2.0f * gates[g].radius / (czc * EKF_TAN_HFOV2) < env->fpv_min_gate_size) continue;
        Vec3 corners[4];
        ekf_gate_corners(&gates[g], corners);
        int reflect = env->fpv_reflect_prob > 0.0f && rndf(0.0f, 1.0f, &env->rng) < env->fpv_reflect_prob;
        for (int pass = 0; pass < 1 + reflect; pass++) {
            for (int k = 0; k < 4 && cf->npts < EKF_MAX_PTS; k++) {
                Vec3 c = corners[k];
                if (pass == 1) c.z = -c.z;
                float u, v, cz;
                if (!fpv_project_point(d, q_inv, cp, sp, c, &u, &v, &cz)) continue;
                if (fabsf(u) > 1.0f || fabsf(v) > 1.0f) continue;
                if (env->fpv_corner_drop > 0.0f && rndf(0.0f, 1.0f, &env->rng) < env->fpv_corner_drop) continue;
                int n = cf->npts++;
                cf->pts[n][0] = u + env->fpv_corner_noise * rndn(&env->rng);
                cf->pts[n][1] = v + env->fpv_corner_noise * rndn(&env->rng);
                cf->pt_truth[n] = pass == 0 ? 4 * g + k : -2;
            }
        }
    }
    int nfp = fpv_poisson(env->fpv_fp_rate, &env->rng);
    for (int f = 0; f < nfp && cf->npts < EKF_MAX_PTS; f++) {
        int n = cf->npts++;
        cf->pts[n][0] = rndf(-1.0f, 1.0f, &env->rng);
        cf->pts[n][1] = rndf(-1.0f, 1.0f, &env->rng);
        cf->pt_truth[n] = -1;
    }
}

// Quad detector: one outline per gate in view (front or back) with clipped/missed corners,
// gate-shaped floor reflections, and rectangular clutter (windows, screens, door frames).
static void fpv_detect_quads(DroneEnv* env, const Drone* d, float cam_pitch_rad,
        const Target* gates, int num_gates, EkfCamFrame* cf) {
    cf->nquads = 0;
    if (env->fpv_drop_prob > 0.0f && rndf(0.0f, 1.0f, &env->rng) < env->fpv_drop_prob) return;
    Quat q_inv = quat_inverse(d->state.quat);
    float cp = cosf(cam_pitch_rad), sp = sinf(cam_pitch_rad);
    for (int g = 0; g < num_gates; g++) {
        float uc, vc, czc;
        if (!fpv_project_point(d, q_inv, cp, sp, gates[g].pos, &uc, &vc, &czc)) continue;
        if (2.0f * gates[g].radius / (czc * EKF_TAN_HFOV2) < env->fpv_min_gate_size) continue;
        if (env->fpv_max_oblique_deg < 89.0f) {
            Vec3 los = sub3(gates[g].pos, d->state.pos);
            float c = fabsf(dot3(los, gates[g].normal)) / fmaxf(norm3(los), 1e-3f);
            if (c < cosf(env->fpv_max_oblique_deg * ((float)M_PI / 180.0f))) continue;
        }
        Vec3 corners[4];
        ekf_gate_corners(&gates[g], corners);
        int reflect = env->fpv_reflect_prob > 0.0f && rndf(0.0f, 1.0f, &env->rng) < env->fpv_reflect_prob;
        for (int pass = 0; pass < 1 + reflect && cf->nquads < EKF_MAX_QUADS; pass++) {
            float uv[8];
            int ok = 1;
            for (int k = 0; k < 4 && ok; k++) {
                Vec3 c = corners[k];
                if (pass == 1) c.z = -c.z;
                float cz;
                ok = fpv_project_point(d, q_inv, cp, sp, c, &uv[2 * k], &uv[2 * k + 1], &cz);
            }
            if (!ok) continue; // outline crosses behind the camera: not a closed contour
            int ord[4], nv = 0, n = cf->nquads;
            ekf_image_order(uv, ord);
            for (int k = 0; k < 4; k++) {
                float u = uv[2 * ord[k]], v = uv[2 * ord[k] + 1];
                int valid = fabsf(u) <= 1.0f && fabsf(v) <= 1.0f;
                if (valid && env->fpv_corner_drop > 0.0f && rndf(0.0f, 1.0f, &env->rng) < env->fpv_corner_drop) valid = 0;
                cf->quad[n][2 * k] = u + env->fpv_corner_noise * rndn(&env->rng);
                cf->quad[n][2 * k + 1] = v + env->fpv_corner_noise * rndn(&env->rng);
                cf->qvalid[n][k] = valid;
                cf->quad_ctruth[n][k] = ord[k];
                nv += valid;
            }
            if (nv < 2) continue;
            cf->quad_truth[n] = pass == 0 ? g : -2;
            cf->quad_color[n] = -1;
            if (env->fpv_color_gates) {
                if (pass == 1 && rndf(0.0f, 1.0f, &env->rng) < env->fpv_reflect_reject) continue;
                int col = g;
                if (env->fpv_color_err > 0.0f && rndf(0.0f, 1.0f, &env->rng) < env->fpv_color_err)
                    col = (g + 1 + (int)(rand_r(&env->rng) % (unsigned)(num_gates - 1))) % num_gates;
                cf->quad_color[n] = col;
            }
            cf->nquads++;
        }
    }
    for (int o = 0; o < env->fpv_n_clutter && cf->nquads < EKF_MAX_QUADS; o++) {
        const Target* ob = &env->fpv_clutter[o];
        float uc, vc, czc;
        if (!fpv_project_point(d, q_inv, cp, sp, ob->pos, &uc, &vc, &czc)) continue;
        if (2.0f * ob->radius / (czc * EKF_TAN_HFOV2) < env->fpv_min_gate_size) continue;
        Vec3 corners[4];
        ekf_gate_corners(ob, corners);
        float uv[8];
        int ok = 1;
        for (int k = 0; k < 4 && ok; k++) {
            float cz;
            ok = fpv_project_point(d, q_inv, cp, sp, corners[k], &uv[2 * k], &uv[2 * k + 1], &cz);
        }
        if (!ok) continue;
        int ord[4], nv = 0, n = cf->nquads;
        ekf_image_order(uv, ord);
        for (int k = 0; k < 4; k++) {
            float u = uv[2 * ord[k]], v = uv[2 * ord[k] + 1];
            int valid = fabsf(u) <= 1.0f && fabsf(v) <= 1.0f;
            if (valid && env->fpv_corner_drop > 0.0f && rndf(0.0f, 1.0f, &env->rng) < env->fpv_corner_drop) valid = 0;
            cf->quad[n][2 * k] = u + env->fpv_corner_noise * rndn(&env->rng);
            cf->quad[n][2 * k + 1] = v + env->fpv_corner_noise * rndn(&env->rng);
            cf->qvalid[n][k] = valid;
            cf->quad_ctruth[n][k] = -1;
            nv += valid;
        }
        if (nv < 2) continue;
        cf->quad_truth[n] = -1;
        cf->quad_color[n] = -1;
        if (env->fpv_color_gates) {
            if (rndf(0.0f, 1.0f, &env->rng) >= 0.2f) continue; // not gate-colored: filtered
            cf->quad_color[n] = (int)(rand_r(&env->rng) % (unsigned)num_gates);
        }
        cf->nquads++;
    }
    int nfp = fpv_poisson(env->fpv_fp_rate, &env->rng);
    for (int f = 0; f < nfp && cf->nquads < EKF_MAX_QUADS; f++) {
        int n = cf->nquads++;
        float cu = rndf(-1.0f, 1.0f, &env->rng), cv = rndf(-1.0f, 1.0f, &env->rng);
        float hw = rndf(0.03f, 0.35f, &env->rng), hh = hw * rndf(0.6f, 1.6f, &env->rng) * (EKF_TAN_HFOV2 / EKF_TAN_VFOV2);
        float rot = rndf(-0.4f, 0.4f, &env->rng), cr = cosf(rot), sr = sinf(rot);
        const float sx[4] = {-1, 1, 1, -1}, sy[4] = {-1, -1, 1, 1};
        for (int k = 0; k < 4; k++) {
            float u = cu + cr * sx[k] * hw - sr * sy[k] * hh;
            float v = cv + sr * sx[k] * hw + cr * sy[k] * hh;
            cf->quad[n][2 * k] = u;
            cf->quad[n][2 * k + 1] = v;
            cf->qvalid[n][k] = fabsf(u) <= 1.0f && fabsf(v) <= 1.0f;
        }
        cf->quad_truth[n] = -1;
        // Clutter (lamps, windows) is mostly white/warm: only occasionally a gate color.
        cf->quad_color[n] = env->fpv_color_gates && rndf(0.0f, 1.0f, &env->rng) < 0.2f
            ? (int)(rand_r(&env->rng) % (unsigned)num_gates) : -1;
        if (env->fpv_color_gates && cf->quad_color[n] < 0) cf->nquads--; // color filter drops it
    }
}

static void compute_ekf_observations(DroneEnv* env) {
    const Target* gates = NULL;     // true gates: what the camera sees
    const Target* gates_map = NULL; // measured map: what the EKF and policy use
    int num_gates = 0;
    if (env->task == TASK_FPV_RACE) {
        const FpvRaceConfig* fc = (const FpvRaceConfig*)env->task_config;
        const FpvRaceState* fs = (const FpvRaceState*)env->task_state;
        gates = fs->gates;
        gates_map = fs->gates_map;
        num_gates = fc->num_gates;
    }

    int obs_lat_nom = (env->obs_latency_min + env->obs_latency_max) / 2;
    int act_lat_nom = (env->act_latency_min + env->act_latency_max) / 2;
    float cam_pitch_nom_rad = env->fpv_cam_pitch * ((float)M_PI / 180.0f);
    float angle_lim_rad = env->angle_limit_deg * ((float)M_PI / 180.0f);

    for (int i = 0; i < env->num_agents; i++) {
        Drone* d = &env->drones[i];
        FpvEkf* e = &env->ekf[i];

        if (!env->hist_fresh[i]) {
            // 1. Capture 60 Hz onboard FPV corners of all visible gates into delayed cam_ring.
            EkfCamFrame* cf = &e->cam_ring[e->ring_head];
            cf->count = 0;
            cf->npts = 0;
            cf->nquads = 0;
            cf->has_frame = 0;
            bool sample_cam = env->fpv_cam_hz <= 0.0f;
            if (!sample_cam) {
                int fidx = (int)floorf(((float)d->episode_length + env->fpv_cam_phase[i]) *
                    (env->fpv_cam_hz / 100.0f));
                if (fidx != env->fpv_last_frame[i]) {
                    env->fpv_last_frame[i] = fidx;
                    sample_cam = true;
                }
            }
            cf->has_frame = sample_cam;
            for (int k = 0; k < 3; k++) g_cam_err[k] = env->fpv_cam_err[3 * i + k];
            if (sample_cam && gates != NULL && num_gates > 0 && env->fpv_det_mode >= 2) {
                fpv_detect_quads(env, d, env->fpv_cam_pitch_rad[i], gates, num_gates, cf);
            } else if (sample_cam && gates != NULL && num_gates > 0 && env->fpv_det_mode == 1) {
                fpv_detect_points(env, d, env->fpv_cam_pitch_rad[i], gates, num_gates, cf);
            } else if (sample_cam && gates != NULL && num_gates > 0) {
                const FpvRaceState* fs = (const FpvRaceState*)env->task_state;
                int start_g = fs->gate_idx[i];
                for (int k = 0; k < num_gates && cf->count < EKF_MAX_VIS_GATES; k++) {
                    int gid = (start_g + k) % num_gates;
                    float uv[8];
                    int vis = fpv_project_gate(d, &gates[gid], env->fpv_cam_pitch_rad[i],
                        env->fpv_corner_noise, env->fpv_drop_prob, &env->rng, uv);
                    if (vis) {
                        int slot = cf->count++;
                        cf->gate_id[slot] = gid;
                        memcpy(cf->uv[slot], uv, 8 * sizeof(float));
                    }
                }
            }

            // 2. Predict EKF using nominal un-randomized physics + nominal delayed command.
            int head = env->hist_head[i];
            int asrc = (head - act_lat_nom + DRONE_HIST) % DRONE_HIST;
            const float* cmd_nom = &env->act_hist[((size_t)i * DRONE_HIST + (size_t)asrc) * 4];
#ifndef EKF_ACT_MODEL
#define EKF_ACT_MODEL 1
#endif
            float cmd_model[4];
            if (EKF_ACT_MODEL) {
                // What the flight controller most likely applies now: the commands we sent,
                // averaged over the possible radio latency, then the expected FC setpoint
                // smoothing (tau ~ U(0, cmd_lag_max) -> mean cmd_lag_max / 2), reset at spawn.
                float avg[4] = {0, 0, 0, 0};
                int nl = 0;
                for (int L = env->act_latency_min; L <= env->act_latency_max; L++, nl++) {
                    int src = (head - L + DRONE_HIST) % DRONE_HIST;
                    const float* c = &env->act_hist[((size_t)i * DRONE_HIST + (size_t)src) * 4];
                    for (int k = 0; k < 4; k++) avg[k] += c[k];
                }
                float tau = 0.5f * env->cmd_lag_max;
                float al = tau > 1e-4f ? 1.0f - expf(-ACTION_DT / tau) : 1.0f;
                for (int k = 0; k < 4; k++) {
                    e->cmd_model[k] += al * (avg[k] / (float)(nl > 0 ? nl : 1) - e->cmd_model[k]);
                    cmd_model[k] = e->cmd_model[k];
                }
                cmd_nom = cmd_model;
            }
            g_crsf_div = env->fpv_crsf_div;
            g_crsf_delay = env->fpv_crsf_delay;
            g_crsf_acc_bias = env->fpv_crsf_acc_bias;
            ekf_predict(e, &env->profile, env->ctbr.max_thrust_ratio, env->action_mode,
                env->ctbr.max_rate, angle_lim_rad, env->angle_kp, cmd_nom,
                &d->state, d->episode_length, &env->rng, &env->ctbr);

            // 3. Delayed direct-reprojection update from camera frame captured obs_latency ago.
            // The EKF works with its refined map: measured gates + estimated offsets.
            Target gref[EKF_MAX_GATES];
            if (gates_map != NULL) {
                for (int g = 0; g < num_gates && g < EKF_MAX_GATES; g++) {
                    gref[g] = gates_map[g];
#if EKF_MAP_REFINE
                    gref[g].pos.x += e->x[EKF_GATE0 + 3 * g + 0];
                    gref[g].pos.y += e->x[EKF_GATE0 + 3 * g + 1];
                    gref[g].pos.z += e->x[EKF_GATE0 + 3 * g + 2];
#endif
                }
            }
            int eff_obs_nom = obs_lat_nom + env->obs_lag_nom_err[i];
            if (eff_obs_nom < 0) eff_obs_nom = 0;
            if (eff_obs_nom >= DRONE_HIST) eff_obs_nom = DRONE_HIST - 1;
            if (gates != NULL && num_gates > 0) {
                if (env->fpv_det_mode == 3)
                    ekf_update_cam_ransac(e, gref, num_gates < EKF_MAX_GATES ? num_gates : EKF_MAX_GATES, cam_pitch_nom_rad,
                        env->obs_latency[i], eff_obs_nom, &env->assoc_stats);
                else if (env->fpv_det_mode == 2)
                    ekf_update_cam_quads(e, gref, num_gates < EKF_MAX_GATES ? num_gates : EKF_MAX_GATES, cam_pitch_nom_rad,
                        env->obs_latency[i], eff_obs_nom, &env->assoc_stats);
                else if (env->fpv_det_mode == 1)
                    ekf_update_cam_unlabeled(e, gref, num_gates < EKF_MAX_GATES ? num_gates : EKF_MAX_GATES, cam_pitch_nom_rad,
                        env->obs_latency[i], eff_obs_nom, &env->assoc_stats);
                else
                    ekf_update_cam(e, gref, num_gates < EKF_MAX_GATES ? num_gates : EKF_MAX_GATES, cam_pitch_nom_rad,
                        env->obs_latency[i], eff_obs_nom);
            }
            if (env->fpv_ekf_gate_switch && gates_map != NULL && num_gates > 0) {
                int gi = e->ekf_gate_idx;
                const Target* gg = &gref[gi < EKF_MAX_GATES ? gi : 0];
                Vec3 p_now = (Vec3){e->x[0], e->x[1], e->x[2]};
                float pd = dot3(sub3(e->ekf_prev_pos, gg->pos), gg->normal);
                float nd = dot3(sub3(p_now, gg->pos), gg->normal);
                float dist = norm3(sub3(p_now, gg->pos));
                if (pd < 0.0f && dist < 1.3f) e->ekf_approached = 1;
                if ((pd < 0.0f && nd >= 0.0f && dist < gg->radius + 0.45f) ||
                        (e->ekf_approached && nd > 0.20f && dist < 1.2f)) {
                    e->ekf_gate_idx = (gi + 1) % num_gates;
                    e->ekf_approached = 0;
                }
                e->ekf_prev_pos = p_now;
            }
            e->ring_head = (e->ring_head + 1) % DRONE_HIST;
            g_cam_err[0] = g_cam_err[1] = g_cam_err[2] = 0.0f;
            g_crsf_div = 4; g_crsf_delay = 2; g_crsf_acc_bias = 0.0f;
        } else if (env->fpv_cam_hz > 0.0f) {
            env->fpv_last_frame[i] = (int)floorf(((float)d->episode_length + env->fpv_cam_phase[i]) *
                (env->fpv_cam_hz / 100.0f));
        }

        // 4. Build 23-float observation strictly from EKF state + known 3D gate map.
        // fpv_obs_truth (ablation only) swaps parts of the estimate for ground truth:
        // 1 = position, 2 = velocity, 4 = attitude, 8 = body rates.
        int tm = env->fpv_obs_truth;
        float R[9];
        float yaw_e = ekf_wrap_pi(e->rpy_cur[2] - e->x[6]);
        if (tm & 4) {
            float tr, tp, ty;
            ekf_quat_to_rpy(d->state.quat, &tr, &tp, &ty);
            ekf_rpy_to_R(tr, tp, ty, R, NULL);
        } else {
            ekf_rpy_to_R(e->rpy_cur[0], e->rpy_cur[1], yaw_e, R, NULL);
        }
        float px = (tm & 1) ? d->state.pos.x : e->x[0];
        float py = (tm & 1) ? d->state.pos.y : e->x[1];
        float pz = (tm & 1) ? d->state.pos.z : e->x[2];
        float om[3] = {e->omega_est[0], e->omega_est[1], e->omega_est[2]};
        if (tm & 8) { om[0] = d->state.omega.x; om[1] = d->state.omega.y; om[2] = d->state.omega.z; }

        // R^T * v rotates world vector v into estimated body frame.
        float vx = (tm & 2) ? d->state.vel.x : e->x[3];
        float vy = (tm & 2) ? d->state.vel.y : e->x[4];
        float vz = (tm & 2) ? d->state.vel.z : e->x[5];
        float vb_x = R[0] * vx + R[3] * vy + R[6] * vz;
        float vb_y = R[1] * vx + R[4] * vy + R[7] * vz;
        float vb_z = R[2] * vx + R[5] * vy + R[8] * vz;

        const Target* cur_gate = d->target;
        const Target* next_gate = d->target;
        Target cur_ref, next_ref;
        if (env->task == TASK_FPV_RACE) {
            const FpvRaceState* fsr = (const FpvRaceState*)env->task_state;
            int ng = ((const FpvRaceConfig*)env->task_config)->num_gates;
            int gc = env->fpv_ekf_gate_switch ? e->ekf_gate_idx : fsr->gate_idx[i];
            int gn = (gc + 1) % ng;
            cur_ref = fsr->gates_map[gc]; next_ref = fsr->gates_map[gn];
#if EKF_MAP_REFINE
            if (gc < EKF_MAX_GATES) { cur_ref.pos.x += e->x[EKF_GATE0 + 3 * gc]; cur_ref.pos.y += e->x[EKF_GATE0 + 3 * gc + 1]; cur_ref.pos.z += e->x[EKF_GATE0 + 3 * gc + 2]; }
            if (gn < EKF_MAX_GATES) { next_ref.pos.x += e->x[EKF_GATE0 + 3 * gn]; next_ref.pos.y += e->x[EKF_GATE0 + 3 * gn + 1]; next_ref.pos.z += e->x[EKF_GATE0 + 3 * gn + 2]; }
#endif
            cur_gate = &cur_ref; next_gate = &next_ref;
        }

        float dcx = cur_gate->pos.x - px;
        float dcy = cur_gate->pos.y - py;
        float dcz = cur_gate->pos.z - pz;
        float tcb_x = R[0] * dcx + R[3] * dcy + R[6] * dcz;
        float tcb_y = R[1] * dcx + R[4] * dcy + R[7] * dcz;
        float tcb_z = R[2] * dcx + R[5] * dcy + R[8] * dcz;

        float nx = cur_gate->normal.x, ny = cur_gate->normal.y, nz = cur_gate->normal.z;
        float nb_x = R[0] * nx + R[3] * ny + R[6] * nz;
        float nb_y = R[1] * nx + R[4] * ny + R[7] * nz;
        float nb_z = R[2] * nx + R[5] * ny + R[8] * nz;

        float dnx = next_gate->pos.x - px;
        float dny = next_gate->pos.y - py;
        float dnz = next_gate->pos.z - pz;
        float tnb_x = R[0] * dnx + R[3] * dny + R[6] * dnz;
        float tnb_y = R[1] * dnx + R[4] * dny + R[7] * dnz;
        float tnb_z = R[2] * dnx + R[5] * dny + R[8] * dnz;

        float* obs = env->agents[i].observations;
        float vdenom = env->profile.max_vel * 1.7320508f;
        float wdenom = env->profile.max_omega;
        obs[0] = clampf(vb_x / vdenom, -2.0f, 2.0f);
        obs[1] = clampf(vb_y / vdenom, -2.0f, 2.0f);
        obs[2] = clampf(vb_z / vdenom, -2.0f, 2.0f);
        obs[3] = clampf(om[0] / wdenom, -2.0f, 2.0f);
        obs[4] = clampf(om[1] / wdenom, -2.0f, 2.0f);
        obs[5] = clampf(om[2] / wdenom, -2.0f, 2.0f);
        obs[6] = -R[6];
        obs[7] = -R[7];
        obs[8] = -R[8];
        obs[9]  = tanhf(tcb_x * 0.2f);
        obs[10] = tanhf(tcb_y * 0.2f);
        obs[11] = tanhf(tcb_z * 0.2f);
        obs[12] = tanhf(tcb_x * 2.0f);
        obs[13] = tanhf(tcb_y * 2.0f);
        obs[14] = tanhf(tcb_z * 2.0f);
        obs[15] = nb_x;
        obs[16] = nb_y;
        obs[17] = nb_z;
        obs[18] = tanhf(tnb_x * 0.2f);
        obs[19] = tanhf(tnb_y * 0.2f);
        obs[20] = tanhf(tnb_z * 0.2f);
        obs[21] = tanhf((float)e->blind_steps * 0.02f);
        obs[22] = e->x[7] - 1.0f;
    }
}

void compute_observations(DroneEnv* env) {
    if (env->obs_mode == 2) {
        compute_ekf_observations(env);
        return;
    }
    if (env->obs_mode != 0) {
        compute_fpv_observations(env);
        return;
    }
    bool is_race = (env->task == TASK_RACE || env->task == TASK_FPV_RACE);
    if (drone_ideal_obs(env)) {
        for (int i = 0; i < env->num_agents; i++)
            compute_drone_observations(&env->drones[i],
                env->agents[i].observations, is_race);
        return;
    }
    for (int i = 0; i < env->num_agents; i++) {
        Drone sensed = drone_sensed(env, &env->drones[i]);
        float* ring = &env->obs_hist[(size_t)i * DRONE_HIST * OBS_SIZE];
        int head = env->hist_head[i];
        compute_drone_observations(&sensed, &ring[head * OBS_SIZE], is_race);
        if (env->hist_fresh[i]) {
            for (int h = 0; h < DRONE_HIST; h++)
                if (h != head) memcpy(&ring[h * OBS_SIZE], &ring[head * OBS_SIZE], OBS_SIZE * sizeof(float));
        }
        // Tracking dropout: the policy keeps seeing its last observation.
        if (!env->hist_fresh[i]) {
            if (env->obs_frozen[i] > 0) {
                env->obs_frozen[i]--;
                continue;
            }
            if (env->obs_freeze_prob > 0.0f && rndf(0.0f, 1.0f, &env->rng) < env->obs_freeze_prob) {
                env->obs_frozen[i] = env->obs_freeze_max > 1
                    ? (int)(rand_r(&env->rng) % (unsigned int)env->obs_freeze_max) : 0;
                continue;
            }
        }
        int src = (head - env->obs_latency[i] + DRONE_HIST) % DRONE_HIST;
        memcpy(env->agents[i].observations, &ring[src * OBS_SIZE], OBS_SIZE * sizeof(float));
    }
}

// The actions the flight controller executes this tick: the policy output from
// act_latency steps ago (radio link + FC delay). Clamps the policy buffer in place
// like physics_step does, so the action-rate penalty sees the same values.
static float* drone_applied_actions(DroneEnv* env) {
    for (int i = 0; i < env->num_agents; i++) {
        float* a = env->agents[i].actions;
        clamp4(a, -1.0f, 1.0f);
        float* ring = &env->act_hist[(size_t)i * DRONE_HIST * 4];
        int head = env->hist_head[i];
        memcpy(&ring[head * 4], a, 4 * sizeof(float));
        int src = (head - env->act_latency[i] + DRONE_HIST) % DRONE_HIST;
        float* cmd = &env->act_cmd[4 * i];
        memcpy(cmd, &ring[src * 4], 4 * sizeof(float));
        if (env->cmd_alpha[i] < 1.0f) {  // FC setpoint smoothing (rates and collective)
            float* f = &env->cmd_filt[4 * i];
            for (int k = 0; k < 4; k++) {
                f[k] += env->cmd_alpha[i] * (cmd[k] - f[k]);
                cmd[k] = f[k];
            }
        }
    }
    return env->act_cmd;
}

// Rings advance once per tick, after both the action and the observation for this
// tick were written at hist_head.
static inline void drone_advance_hist(DroneEnv* env) {
    for (int i = 0; i < env->num_agents; i++) {
        env->hist_head[i] = (env->hist_head[i] + 1) % DRONE_HIST;
        env->hist_fresh[i] = 0;
    }
}

// Contiguous action buffer base (pufferl/puffercpu layout agents[i] stride NUM_ATNS)
static inline float* drone_actions_base(DroneEnv* env) {
    return env->agents[0].actions;
}

void puf_reset(DroneEnv* env) {
    task_env_reset(env);
    for (int i = 0; i < env->num_agents; i++) {
        reset_agent(env, i);
        if (env->agents[i].terminals) env->agents[i].terminals[0] = 0.0f;
        if (env->agents[i].rewards) env->agents[i].rewards[0] = 0.0f;
    }
    compute_observations(env);
    drone_advance_hist(env);
}

// One ACTION_DT (100 Hz) of physics + rewards. Training calls this once.
static void drone_tick(DroneEnv* env) {
    for (int i = 0; i < env->num_agents; i++)
        env->drones[i].prev_pos = env->drones[i].state.pos;

    if (env->thrust_drift > 0.0f) {
        for (int i = 0; i < env->num_agents; i++)
            physics_set_k_thrust((Physics*)env->physics, i, env->k_thrust0[i] *
                (1.0f + env->thrust_drift_rate[i] * (float)env->drones[i].episode_length));
    }
    if (env->gust_std > 0.0f) {
        // Ornstein-Uhlenbeck indoor turbulence / prop-wash gust force (tau = 0.35 s)
        const float a_ou = expf(-ACTION_DT / 0.35f);
        const float b_ou = sqrtf(1.0f - a_ou * a_ou);
        for (int i = 0; i < env->num_agents; i++) {
            Params* p = &env->drones[i].params;
            float sig = env->gust_std * p->mass * p->gravity;
            float* g = &env->gust_f[3 * i];
            for (int k = 0; k < 3; k++) g[k] = a_ou * g[k] + b_ou * sig * rndn(&env->rng);
            physics_set_ext_force((Physics*)env->physics, i, p->ext_fx + g[0], p->ext_fy + g[1], p->ext_fz + g[2]);
        }
    }

    bool ideal_act = env->action_mode == ACTION_MOTOR && env->act_latency_max == 0 &&
        env->cmd_lag_max == 0.0f;
    if (ideal_act) {
        physics_step((Physics*)env->physics, drone_actions_base(env));
    } else {
        float* acts = drone_applied_actions(env);
        if (env->action_mode == ACTION_CTBR) {
            physics_step_ctbr((Physics*)env->physics, acts,
                (CtbrStatev*)env->ctbr_state, env->ctbr_drone);
        } else if (env->action_mode == ACTION_ANGLE) {
            physics_step_angle((Physics*)env->physics, acts,
                (CtbrStatev*)env->ctbr_state, env->ctbr_drone,
                env->angle_limit_deg * ((float)M_PI / 180.0f), env->angle_kp);
        } else {
            physics_step((Physics*)env->physics, acts);
        }
    }

    for (int i = 0; i < env->num_agents; i++) {
        Drone* agent = &env->drones[i];
        float* action = env->agents[i].actions;
        agent->episode_length++;

        agent->state = physics_get_state((Physics*)env->physics, i);
        StepCache cache;
        cache.dist = norm3(sub3(agent->target->pos, agent->state.pos));
        cache.prev_dist = norm3(sub3(agent->target->pos, agent->prev_pos));
        cache.vel = norm3(agent->state.vel);
        cache.omega = norm3(agent->state.omega);

        float reward = task_reward(env, agent, i, &cache);
        reward -= env->alpha_vel * cache.vel;
        reward -= env->alpha_omega * cache.omega;

        if (agent->episode_length > 1) {
            float da = 0.0f;
            for (int k = 0; k < 4; k++) {
                float d = action[k] - agent->prev_action[k];
                da += d * d;
            }
            reward -= env->alpha_action * da;
        }
        for (int k = 0; k < 4; k++) agent->prev_action[k] = action[k];

        bool done = task_done(env, agent, i, &cache);

        agent->episode_return += reward;
        env->agents[i].rewards[0] = reward;
        env->agents[i].terminals[0] = done ? 1.0f : 0.0f;

        if (done) {
            add_log(env, i, &cache);
            reset_agent(env, i);
        }
    }

    compute_observations(env);
    drone_advance_hist(env);
}

void puf_step(DroneEnv* env) {
    drone_tick(env);
}

void puf_close(DroneEnv* env) {
    task_close(env);

    if (env->drones != NULL) {
        for (int i = 0; i < env->num_agents; i++)
            free(env->drones[i].target);
        free(env->drones);
        env->drones = NULL;
    }
    if (env->physics != NULL) {
        physics_close((Physics*)env->physics);
        free(env->physics);
        env->physics = NULL;
    }
    free(env->ctbr_state);
    free(env->obs_latency);
    free(env->act_latency);
    free(env->hist_head);
    free(env->hist_fresh);
    free(env->obs_hist);
    free(env->act_hist);
    free(env->act_cmd);
    free(env->ctbr_drone);
    free(env->k_thrust0);
    free(env->thrust_drift_rate);
    free(env->cmd_alpha);
    free(env->cmd_filt);
    free(env->obs_frozen);
    free(env->fpv_cam_pitch_rad);
    free(env->fpv_cam_phase);
    free(env->fpv_last_frame);
    free(env->fpv_cam_obs);
    free(env->fpv_cam_err);
    free(env->gust_f);
    free(env->obs_lag_nom_err);
    free(env->ekf);
    env->ctbr_drone = NULL;
    env->k_thrust0 = env->thrust_drift_rate = env->cmd_alpha = env->cmd_filt = NULL;
    env->obs_frozen = NULL;
    env->fpv_cam_pitch_rad = env->fpv_cam_phase = env->fpv_cam_obs = NULL;
    env->fpv_last_frame = NULL;
    env->ekf = NULL;
    env->ctbr_state = NULL;
    env->obs_latency = env->act_latency = env->hist_head = env->hist_fresh = NULL;
    env->obs_hist = env->act_hist = env->act_cmd = NULL;

    if (env->client != NULL) {
        close_client(env->client);
        env->client = NULL;
    }
}

static void drone_fill_task_config(DroneEnv* env) {
    if (env->task == TASK_ROOM) {
        RoomConfig* cfg = (RoomConfig*)calloc(1, sizeof(RoomConfig));
        cfg->room_x = env->room_x;
        cfg->room_y = env->room_y;
        cfg->room_z = env->room_z;
        cfg->wall_margin = env->room_wall_margin;
        cfg->step_max = env->room_step_max;
        cfg->hold_steps = env->room_hold_steps;
        cfg->crash_penalty = env->room_crash_penalty;
        cfg->alpha_hover = env->alpha_hover;
        cfg->alpha_dist = env->hover_alpha_dist;
        cfg->horizon = env->room_horizon;
        env->task_config = cfg;
    } else if (env->task == TASK_FPV_RACE) {
        FpvRaceConfig* cfg = (FpvRaceConfig*)calloc(1, sizeof(FpvRaceConfig));
        cfg->room_x = env->fpv_room_x;
        cfg->room_y = env->fpv_room_y;
        cfg->room_z = env->fpv_room_z;
        cfg->gate_radius = env->fpv_gate_radius;
        cfg->drone_radius = env->fpv_drone_radius;
        cfg->center_weight = env->fpv_center_weight;
        cfg->vel_cap = env->fpv_vel_cap;
        cfg->num_gates = env->fpv_num_gates;
        cfg->gate_reward = env->fpv_gate_reward;
        cfg->alpha_dist = env->race_alpha_dist;
        cfg->crash_penalty = env->room_crash_penalty;
        cfg->horizon = env->fpv_horizon;
        env->task_config = cfg;
    } else if (env->task == TASK_RACE) {
        RaceConfig* cfg = (RaceConfig*)calloc(1, sizeof(RaceConfig));
        cfg->max_rings = env->max_rings;
        cfg->ring_reward = env->ring_reward;
        cfg->alpha_dist = env->race_alpha_dist;
        cfg->horizon = env->race_horizon;
        env->task_config = cfg;
    } else {
        HoverConfig* cfg = (HoverConfig*)calloc(1, sizeof(HoverConfig));
        cfg->target_dist = env->hover_target_dist;
        cfg->alpha_hover = env->alpha_hover;
        cfg->alpha_dist = env->hover_alpha_dist;
        cfg->sphere_radius = env->sphere_radius;
        cfg->horizon = env->hover_horizon;
        env->task_config = cfg;
    }
}

static void drone_set_task(DroneEnv* env, TaskType task) {
    if (env->task_config) task_close(env);
    env->task = task;
    drone_fill_task_config(env);
    task_init(env);
    if (env->drones) puf_reset(env);
}

static inline float drone_kw(Dict* kwargs, const char* key, float fallback) {
    DictItem* item = dict_find(kwargs, key);
    return item ? (float)item->value : fallback;
}

static TaskType drone_next_task(TaskType cur) {
    return (TaskType)(((int)cur + 1) % NUM_TASKS);
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = dict_get(kwargs, "num_drones");
    if (env->num_agents <= 0 || env->num_agents > MAX_DRONES) {
        fprintf(stderr, "drone: num_drones=%d out of range (1..%d)\n",
                env->num_agents, MAX_DRONES);
        exit(1);
    }

    env->alpha_vel = dict_get(kwargs, "alpha_vel");
    env->alpha_omega = dict_get(kwargs, "alpha_omega");
    env->alpha_action = dict_get(kwargs, "alpha_action");
    env->dr = dict_get(kwargs, "dr");
    env->oob_penalty = dict_get(kwargs, "oob_penalty");
    env->integrator = dict_get(kwargs, "use_rk2");

    // Optional keys (absent = upstream behaviour).
    env->profile_id = (int)drone_kw(kwargs, "drone_profile", PROFILE_CRAZYFLIE);
    if (env->profile_id < 0 || env->profile_id >= NUM_DRONE_PROFILES) {
        fprintf(stderr, "drone: drone_profile=%d out of range (0..%d)\n",
                env->profile_id, NUM_DRONE_PROFILES - 1);
        exit(1);
    }
    env->profile = DRONE_PROFILES[env->profile_id];
    env->action_mode = (int)drone_kw(kwargs, "action_mode", ACTION_MOTOR);
    const DroneProfile* pr = &env->profile;
    float kp = drone_kw(kwargs, "rate_kp", 0.0f);
    float kd = drone_kw(kwargs, "rate_kd", -1.0f);
    env->ctbr = (CtbrConfig){
        pr->mass, pr->ixx, pr->iyy, pr->izz, pr->arm_len, pr->k_thrust, pr->k_drag, pr->max_rpm,
        drone_kw(kwargs, "max_rate", 10.0f),
        kp > 0.0f ? kp : CTBR_DEFAULT_KP[env->profile_id],
        drone_kw(kwargs, "rate_ki", 0.0f),
        kd >= 0.0f ? kd : CTBR_DEFAULT_KD[env->profile_id],
        drone_kw(kwargs, "rate_i_limit", 1.0f),
        drone_kw(kwargs, "idle_frac", 0.05f),
        drone_kw(kwargs, "ctbr_max_thrust", 0.0f),
        1.0f,
    };
    env->thrust_scale_min = drone_kw(kwargs, "thrust_scale_min", 1.0f);
    env->thrust_scale_max = drone_kw(kwargs, "thrust_scale_max", 1.0f);
    env->thrust_drift = drone_kw(kwargs, "thrust_drift", 0.0f);
    env->thrust_curve_min = drone_kw(kwargs, "thrust_curve_min", 1.0f);
    env->thrust_curve_max = drone_kw(kwargs, "thrust_curve_max", 1.0f);
    env->rate_gain_dr = drone_kw(kwargs, "rate_gain_dr", 0.0f);
    env->rate_scale_dr = drone_kw(kwargs, "rate_scale_dr", 0.0f);
    env->cmd_lag_max = drone_kw(kwargs, "cmd_lag_max", 0.0f);
    env->ext_force_dr = drone_kw(kwargs, "ext_force_dr", 0.0f);
    env->com_offset_max = drone_kw(kwargs, "com_offset_max", 0.0f);
    env->obs_freeze_prob = drone_kw(kwargs, "obs_freeze_prob", 0.0f);
    env->obs_freeze_max = (int)drone_kw(kwargs, "obs_freeze_max", 1.0f);
    env->obs_latency_min = (int)drone_kw(kwargs, "obs_latency_min", 0);
    env->obs_latency_max = (int)drone_kw(kwargs, "obs_latency_max", 0);
    env->act_latency_min = (int)drone_kw(kwargs, "act_latency_min", 0);
    env->act_latency_max = (int)drone_kw(kwargs, "act_latency_max", 0);
    if (env->obs_latency_min < 0 || env->obs_latency_max > DRONE_MAX_LATENCY ||
            env->obs_latency_min > env->obs_latency_max ||
            env->act_latency_min < 0 || env->act_latency_max > DRONE_MAX_LATENCY ||
            env->act_latency_min > env->act_latency_max) {
        fprintf(stderr, "drone: latencies must satisfy 0 <= min <= max <= %d\n", DRONE_MAX_LATENCY);
        exit(1);
    }
    env->obs_noise_pos = drone_kw(kwargs, "obs_noise_pos", 0.0f);
    env->obs_noise_vel = drone_kw(kwargs, "obs_noise_vel", 0.0f);
    env->obs_noise_att = drone_kw(kwargs, "obs_noise_att", 0.0f);
    env->obs_noise_omega = drone_kw(kwargs, "obs_noise_omega", 0.0f);

    task_fracs[TASK_HOVER] = dict_get(kwargs, "hover_frac");
    task_fracs[TASK_RACE] = dict_get(kwargs, "race_frac");
    task_fracs[TASK_SPHERE] = dict_get(kwargs, "sphere_frac");
    task_fracs[TASK_CUBE] = dict_get(kwargs, "cube_frac");
    task_fracs[TASK_FLAG] = dict_get(kwargs, "flag_frac");
    task_fracs[TASK_ROOM] = drone_kw(kwargs, "room_frac", 0.0f);
    task_fracs[TASK_FPV_RACE] = drone_kw(kwargs, "fpv_race_frac", 0.0f);

    float total = 0.0f;
    for (int t = 0; t < NUM_TASKS; t++) total += task_fracs[t];
    if (total <= 0.0f) total = 1.0f;

    // Deterministic per-env task assignment from rng seed index (Fin binding)
    int idx = (int)env->rng;
    float cum = 0.0f;
    env->task = TASK_HOVER;
    for (int t = 0; t < NUM_TASKS; t++) {
        cum += task_fracs[t] / total;
        if ((int)floorf((idx + 1) * cum) > (int)floorf(idx * cum)) {
            env->task = (TaskType)t;
            break;
        }
    }

    env->hover_target_dist = dict_get(kwargs, "hover_target_dist");
    env->alpha_hover = dict_get(kwargs, "alpha_hover");
    env->hover_alpha_dist = dict_get(kwargs, "hover_alpha_dist");
    env->sphere_radius = dict_get(kwargs, "sphere_radius");
    env->hover_horizon = (int)dict_get(kwargs, "hover_horizon");
    env->max_rings = (int)dict_get(kwargs, "max_rings");
    env->ring_reward = dict_get(kwargs, "ring_reward");
    env->race_alpha_dist = dict_get(kwargs, "race_alpha_dist");
    env->race_horizon = (int)dict_get(kwargs, "race_horizon");
    env->room_x = drone_kw(kwargs, "room_x", 3.0f);
    env->room_y = drone_kw(kwargs, "room_y", 3.5f);
    env->room_z = drone_kw(kwargs, "room_z", 2.5f);
    env->room_wall_margin = drone_kw(kwargs, "room_wall_margin", 0.5f);
    env->room_step_max = drone_kw(kwargs, "room_step_max", 1.0f);
    env->room_hold_steps = (int)drone_kw(kwargs, "room_hold_steps", 200.0f);
    env->room_crash_penalty = drone_kw(kwargs, "room_crash_penalty", 10.0f);
    env->room_horizon = (int)drone_kw(kwargs, "room_horizon", 2000.0f);
    env->obs_mode = (int)drone_kw(kwargs, "obs_mode", 0.0f);
    env->fpv_use_att = (int)drone_kw(kwargs, "fpv_use_att", 0.0f);
    env->fpv_cam_pitch = drone_kw(kwargs, "fpv_cam_pitch", 20.0f);
    env->fpv_corner_noise = drone_kw(kwargs, "fpv_corner_noise", 0.015f);
    env->fpv_drop_prob = drone_kw(kwargs, "fpv_drop_prob", 0.05f);
    env->fpv_cam_hz = drone_kw(kwargs, "fpv_cam_hz", 60.0f);
    env->angle_limit_deg = drone_kw(kwargs, "angle_limit_deg", 50.0f);
    env->angle_kp = drone_kw(kwargs, "angle_kp", 6.0f);
    env->fpv_room_x = drone_kw(kwargs, "fpv_room_x", 7.0f);
    env->fpv_room_y = drone_kw(kwargs, "fpv_room_y", 6.0f);
    env->fpv_room_z = drone_kw(kwargs, "fpv_room_z", 2.5f);
    env->fpv_gate_radius = drone_kw(kwargs, "fpv_gate_radius", 0.35f);
    env->fpv_drone_radius = drone_kw(kwargs, "fpv_drone_radius", 0.05f);
    env->fpv_center_weight = drone_kw(kwargs, "fpv_center_weight", 0.0f);
    env->fpv_vel_cap = drone_kw(kwargs, "fpv_vel_cap", 0.0f);
    env->fpv_num_gates = (int)drone_kw(kwargs, "fpv_num_gates", 6.0f);
    env->fpv_gate_reward = drone_kw(kwargs, "fpv_gate_reward", 4.0f);
    env->fpv_horizon = (int)drone_kw(kwargs, "fpv_horizon", 1500.0f);
    env->fpv_det_mode = (int)drone_kw(kwargs, "fpv_det_mode", 0.0f);
    env->fpv_corner_drop = drone_kw(kwargs, "fpv_corner_drop", 0.0f);
    env->fpv_fp_rate = drone_kw(kwargs, "fpv_fp_rate", 0.0f);
    env->fpv_reflect_prob = drone_kw(kwargs, "fpv_reflect_prob", 0.0f);
    env->fpv_min_gate_size = drone_kw(kwargs, "fpv_min_gate_size", 0.0f);
    env->fpv_color_gates = (int)drone_kw(kwargs, "fpv_color_gates", 0.0f);
    env->fpv_max_oblique_deg = drone_kw(kwargs, "fpv_max_oblique_deg", 90.0f);
    env->fpv_static_clutter = (int)drone_kw(kwargs, "fpv_static_clutter", 0.0f);
    env->fpv_obs_truth = (int)drone_kw(kwargs, "fpv_obs_truth", 0.0f);
    env->fpv_spawn_mode = (int)drone_kw(kwargs, "fpv_spawn_mode", 0.0f);
    env->fpv_hover_calib = (int)drone_kw(kwargs, "fpv_hover_calib", 0.0f);
    env->fpv_map_persist = (int)drone_kw(kwargs, "fpv_map_persist", 0.0f);
    env->fpv_map_pos_err = drone_kw(kwargs, "fpv_map_pos_err", 0.0f);
    env->fpv_map_ang_err = drone_kw(kwargs, "fpv_map_ang_err", 0.0f);
    env->fpv_mount_err = drone_kw(kwargs, "fpv_mount_err", 0.0f);
    env->fpv_gate_roll_err = drone_kw(kwargs, "fpv_gate_roll_err", 0.0f);
    env->fpv_lens_k_err = drone_kw(kwargs, "fpv_lens_k_err", 0.0f);
    env->fpv_fake_gates = (int)drone_kw(kwargs, "fpv_fake_gates", 0.0f);
    env->fpv_color_err = drone_kw(kwargs, "fpv_color_err", 0.0f);
    env->fpv_reflect_reject = drone_kw(kwargs, "fpv_reflect_reject", 0.0f);
    env->fpv_ekf_gate_switch = (int)drone_kw(kwargs, "fpv_ekf_gate_switch", 0.0f);
    env->fpv_crsf_div = (int)drone_kw(kwargs, "fpv_crsf_div", 4.0f);
    env->fpv_crsf_delay = (int)drone_kw(kwargs, "fpv_crsf_delay", 2.0f);
    env->fpv_crsf_acc_bias = drone_kw(kwargs, "fpv_crsf_acc_bias", 0.0f);
    env->drag2_min = drone_kw(kwargs, "drag2_min", 0.0f);
    env->drag2_max = drone_kw(kwargs, "drag2_max", 0.0f);
    env->gust_std = drone_kw(kwargs, "gust_std", 0.0f);
    env->fpv_obs_lag_err = (int)drone_kw(kwargs, "fpv_obs_lag_err", 0.0f);

    drone_fill_task_config(env);

    for (int i = 0; i < env->num_agents; i++) {
        env->agents[i].policy = 0;
        env->agents[i].action_mask = NULL;
    }

    task_init(env);
    init(env);
}

static inline float task_avg(float sum, float n) { return n > 0.0f ? sum / n : 0.0f; }

void puf_log(Log* log, Dict* out) {
    static int first = 1;

    float perf = 0.0f, score = 0.0f;
    int active = 0;
    for (int t = 0; t < NUM_TASKS; t++) {
        float n = log->task[t].n;
        if (n <= 0.0f) continue;
        perf += log->task[t].perf / n;
        score += log->task[t].score / n;
        active++;
    }
    dict_set(out, "perf", active > 0 ? perf / active : 0.0f);
    dict_set(out, "score", active > 0 ? score / active : 0.0f);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);

    if (log->task[TASK_HOVER].n > 0.0f || (first && task_fracs[TASK_HOVER] > 0.0f)) {
        TaskLog* h = &log->task[TASK_HOVER];
        dict_set(out, "hover/perf", task_avg(h->perf, h->n));
        dict_set(out, "hover/score", task_avg(h->score, h->n));
        dict_set(out, "hover/ema_dist", task_avg(h->keys[0], h->n));
        dict_set(out, "hover/ema_vel", task_avg(h->keys[1], h->n));
        dict_set(out, "hover/ema_omega", task_avg(h->keys[2], h->n));
        dict_set(out, "hover/oob", task_avg(h->keys[3], h->n));
        dict_set(out, "hover/episode_frac", h->n);
    }
    if (log->task[TASK_RACE].n > 0.0f || (first && task_fracs[TASK_RACE] > 0.0f)) {
        TaskLog* r = &log->task[TASK_RACE];
        dict_set(out, "race/perf", task_avg(r->perf, r->n));
        dict_set(out, "race/score", task_avg(r->score, r->n));
        dict_set(out, "race/rings_passed", task_avg(r->keys[0], r->n));
        dict_set(out, "race/ring_collisions", task_avg(r->keys[1], r->n));
        dict_set(out, "race/completed", task_avg(r->keys[2], r->n));
        dict_set(out, "race/oob", task_avg(r->keys[3], r->n));
        dict_set(out, "race/episode_frac", r->n);
    }
    if (log->task[TASK_SPHERE].n > 0.0f || (first && task_fracs[TASK_SPHERE] > 0.0f)) {
        TaskLog* s = &log->task[TASK_SPHERE];
        dict_set(out, "sphere/perf", task_avg(s->perf, s->n));
        dict_set(out, "sphere/score", task_avg(s->score, s->n));
        dict_set(out, "sphere/ema_dist", task_avg(s->keys[0], s->n));
        dict_set(out, "sphere/ema_vel", task_avg(s->keys[1], s->n));
        dict_set(out, "sphere/ema_omega", task_avg(s->keys[2], s->n));
        dict_set(out, "sphere/oob", task_avg(s->keys[3], s->n));
        dict_set(out, "sphere/episode_frac", s->n);
    }
    if (log->task[TASK_CUBE].n > 0.0f || (first && task_fracs[TASK_CUBE] > 0.0f)) {
        TaskLog* c = &log->task[TASK_CUBE];
        dict_set(out, "cube/perf", task_avg(c->perf, c->n));
        dict_set(out, "cube/score", task_avg(c->score, c->n));
        dict_set(out, "cube/ema_dist", task_avg(c->keys[0], c->n));
        dict_set(out, "cube/ema_vel", task_avg(c->keys[1], c->n));
        dict_set(out, "cube/ema_omega", task_avg(c->keys[2], c->n));
        dict_set(out, "cube/oob", task_avg(c->keys[3], c->n));
        dict_set(out, "cube/episode_frac", c->n);
    }
    if (log->task[TASK_FLAG].n > 0.0f || (first && task_fracs[TASK_FLAG] > 0.0f)) {
        TaskLog* f = &log->task[TASK_FLAG];
        dict_set(out, "flag/perf", task_avg(f->perf, f->n));
        dict_set(out, "flag/score", task_avg(f->score, f->n));
        dict_set(out, "flag/ema_dist", task_avg(f->keys[0], f->n));
        dict_set(out, "flag/ema_vel", task_avg(f->keys[1], f->n));
        dict_set(out, "flag/ema_omega", task_avg(f->keys[2], f->n));
        dict_set(out, "flag/oob", task_avg(f->keys[3], f->n));
        dict_set(out, "flag/episode_frac", f->n);
    }

    if (log->task[TASK_ROOM].n > 0.0f || (first && task_fracs[TASK_ROOM] > 0.0f)) {
        TaskLog* r = &log->task[TASK_ROOM];
        dict_set(out, "room/perf", task_avg(r->perf, r->n));
        dict_set(out, "room/score", task_avg(r->score, r->n));
        dict_set(out, "room/ema_dist", task_avg(r->keys[0], r->n));
        dict_set(out, "room/crash", task_avg(r->keys[1], r->n));
        dict_set(out, "room/near_frac", task_avg(r->keys[2], r->n));
        dict_set(out, "room/waypoints", task_avg(r->keys[3], r->n));
        dict_set(out, "room/episode_frac", r->n);
    }
    if (log->task[TASK_FPV_RACE].n > 0.0f || (first && task_fracs[TASK_FPV_RACE] > 0.0f)) {
        TaskLog* r = &log->task[TASK_FPV_RACE];
        dict_set(out, "fpv/perf", task_avg(r->perf, r->n));
        dict_set(out, "fpv/score", task_avg(r->score, r->n));
        dict_set(out, "fpv/gates", task_avg(r->keys[0], r->n));
        dict_set(out, "fpv/lap", task_avg(r->keys[1], r->n));
        dict_set(out, "fpv/crash", task_avg(r->keys[2], r->n));
        dict_set(out, "fpv/vel", task_avg(r->keys[3], r->n));
        dict_set(out, "fpv/episode_frac", r->n);
    }

    first = 0;
    dict_set(out, "n", log->n);
}

// Rendering (defines Client, puf_render, close_client)
#include "render.h"
