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
} TaskType;

#define NUM_TASKS 6

typedef enum {
    ACTION_MOTOR = 0, // 4 direct motor commands (upstream default)
    ACTION_CTBR = 1,  // collective thrust + body rates through a rate controller
} ActionMode;

// Observation/action delay ring size: up to DRONE_MAX_LATENCY policy steps (10 ms each).
#define DRONE_MAX_LATENCY 8
#define DRONE_HIST (DRONE_MAX_LATENCY + 1)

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
    for (int i = 0; i < n; i++) {
        env->ctbr_drone[i] = env->ctbr;
        env->cmd_alpha[i] = 1.0f;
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
    return env->obs_latency_max == 0 && env->obs_noise_pos == 0.0f &&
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

void compute_observations(DroneEnv* env) {
    bool is_race = (env->task == TASK_RACE);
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

    bool ideal_act = env->action_mode == ACTION_MOTOR && env->act_latency_max == 0 &&
        env->cmd_lag_max == 0.0f;
    if (ideal_act) {
        physics_step((Physics*)env->physics, drone_actions_base(env));
    } else {
        float* acts = drone_applied_actions(env);
        if (env->action_mode == ACTION_CTBR) {
            physics_step_ctbr((Physics*)env->physics, acts,
                (CtbrStatev*)env->ctbr_state, env->ctbr_drone);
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
    env->ctbr_drone = NULL;
    env->k_thrust0 = env->thrust_drift_rate = env->cmd_alpha = env->cmd_filt = NULL;
    env->obs_frozen = NULL;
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

    first = 0;
    dict_set(out, "n", log->n);
}

// Rendering (defines Client, puf_render, close_client)
#include "render.h"
