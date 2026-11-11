#include "drone.h"

// Bedroom flight: hold a waypoint, then move to the next one, inside a small room.
//
// The room spans x in [-room_x/2, room_x/2], y in [-room_y/2, room_y/2], z in [0, room_z]
// (z = 0 is the floor). Touching the floor, a wall or the ceiling (drone radius included)
// is a crash and ends the episode. Take-off is not simulated: on the real drone a scripted
// throttle ramp lifts it off the floor and hands over to the policy, so episodes start at
// handover height with a small tilt and drift.
//
// perf = fraction of steps within ROOM_NEAR of the target, 0 if the episode crashed.

#define ROOM_NEAR 0.10f          // m, "on target" for the perf metric
#define ROOM_DRONE_RADIUS 0.05f  // m, collision radius (65 mm whoop incl. ducts)
#define ROOM_SPAWN_Z_MIN 0.15f   // m, handover height range
#define ROOM_SPAWN_Z_MAX 0.50f
#define ROOM_SPAWN_TILT 0.17f    // rad (~10 deg), max initial tilt per axis
#define ROOM_SPAWN_VEL 0.2f      // m/s, std of initial velocity per axis
#define ROOM_SPAWN_OMEGA 0.5f    // rad/s, std of initial angular rate per axis
#define ROOM_WAYPOINT_TRIES 32

// types

typedef struct {
    float room_x, room_y, room_z;
    float wall_margin;    // m, minimum target distance from walls/floor/ceiling
    float step_max;       // m, maximum distance between consecutive waypoints
    int hold_steps;       // steps on each waypoint before the next one
    float crash_penalty;
    float alpha_hover;
    float alpha_dist;
    int horizon;
} RoomConfig;

typedef struct {
    int* hold;            // steps left on the current waypoint
    int* near_steps;      // steps within ROOM_NEAR
    int* waypoints;       // waypoints visited
    int* crashed;
    float* ema_dist;
} RoomState;

// lifecycle

static void room_init(DroneEnv* env) {
    RoomState* s = (RoomState*)calloc(1, sizeof(RoomState));
    s->hold = (int*)calloc(env->num_agents, sizeof(int));
    s->near_steps = (int*)calloc(env->num_agents, sizeof(int));
    s->waypoints = (int*)calloc(env->num_agents, sizeof(int));
    s->crashed = (int*)calloc(env->num_agents, sizeof(int));
    s->ema_dist = (float*)calloc(env->num_agents, sizeof(float));
    env->task_state = s;
}

static void room_close(DroneEnv* env) {
    RoomState* s = (RoomState*)env->task_state;
    if (s != NULL) {
        free(s->hold);
        free(s->near_steps);
        free(s->waypoints);
        free(s->crashed);
        free(s->ema_dist);
        free(s);
    }
    free(env->task_config);
}

// helpers

static inline Vec3 room_random_point(const RoomConfig* c, unsigned int* rng, float margin,
                                     float z_lo, float z_hi) {
    return (Vec3){
        rndf(-0.5f * c->room_x + margin, 0.5f * c->room_x - margin, rng),
        rndf(-0.5f * c->room_y + margin, 0.5f * c->room_y - margin, rng),
        rndf(z_lo, z_hi, rng),
    };
}

static inline Vec3 room_next_waypoint(const RoomConfig* c, unsigned int* rng, Vec3 from) {
    Vec3 p = from;
    for (int i = 0; i < ROOM_WAYPOINT_TRIES; i++) {
        p = room_random_point(c, rng, c->wall_margin, c->wall_margin, c->room_z - c->wall_margin);
        if (norm3(sub3(p, from)) <= c->step_max) return p;
    }
    // No point within step_max: move step_max toward the last sample instead.
    Vec3 d = sub3(p, from);
    float n = norm3(d);
    return n > c->step_max ? add3(from, scalmul3(d, c->step_max / n)) : p;
}

static inline bool room_crashed(const RoomConfig* c, Vec3 p) {
    float r = ROOM_DRONE_RADIUS;
    return p.z < r || p.z > c->room_z - r ||
        fabsf(p.x) > 0.5f * c->room_x - r || fabsf(p.y) > 0.5f * c->room_y - r;
}

static inline Quat room_small_tilt(unsigned int* rng) {
    float rx = rndf(-ROOM_SPAWN_TILT, ROOM_SPAWN_TILT, rng);
    float ry = rndf(-ROOM_SPAWN_TILT, ROOM_SPAWN_TILT, rng);
    float yaw = rndf(-(float)M_PI, (float)M_PI, rng);
    Quat qz = {cosf(0.5f * yaw), 0.0f, 0.0f, sinf(0.5f * yaw)};
    Quat qx = {cosf(0.5f * rx), sinf(0.5f * rx), 0.0f, 0.0f};
    Quat qy = {cosf(0.5f * ry), 0.0f, sinf(0.5f * ry), 0.0f};
    return quat_mul(qz, quat_mul(qy, qx));
}

// callbacks

static void room_reset(DroneEnv* env, Drone* agent, int idx) {
    RoomConfig* c = (RoomConfig*)env->task_config;
    RoomState* s = (RoomState*)env->task_state;

    agent->state.pos = room_random_point(c, &env->rng, 0.4f, ROOM_SPAWN_Z_MIN, ROOM_SPAWN_Z_MAX);
    agent->state.vel = (Vec3){ROOM_SPAWN_VEL * rndn(&env->rng), ROOM_SPAWN_VEL * rndn(&env->rng),
                              ROOM_SPAWN_VEL * rndn(&env->rng)};
    agent->state.omega = (Vec3){ROOM_SPAWN_OMEGA * rndn(&env->rng),
                                ROOM_SPAWN_OMEGA * rndn(&env->rng),
                                ROOM_SPAWN_OMEGA * rndn(&env->rng)};
    agent->state.quat = room_small_tilt(&env->rng);

    // First waypoint: climb to working height near the spawn point.
    Vec3 above = agent->state.pos;
    above.z = c->wall_margin + 0.3f;
    agent->target->pos = room_next_waypoint(c, &env->rng, above);
    agent->target->vel = (Vec3){0.0f, 0.0f, 0.0f};
    agent->target->normal = (Vec3){0.0f, 0.0f, 0.0f};

    s->hold[idx] = c->hold_steps;
    s->near_steps[idx] = 0;
    s->waypoints[idx] = 0;
    s->crashed[idx] = 0;
    s->ema_dist[idx] = norm3(sub3(agent->target->pos, agent->state.pos));
}

static float room_reward(DroneEnv* env, Drone* agent, int idx, StepCache* cache) {
    RoomConfig* c = (RoomConfig*)env->task_config;
    RoomState* s = (RoomState*)env->task_state;

    float score = hover_score(cache->dist, cache->vel, cache->omega);
    float reward = c->alpha_hover * score + c->alpha_dist * (cache->prev_dist - cache->dist);
    s->ema_dist[idx] = 0.99f * s->ema_dist[idx] + 0.01f * cache->dist;
    if (cache->dist < ROOM_NEAR) s->near_steps[idx]++;

    if (room_crashed(c, agent->state.pos)) {
        s->crashed[idx] = 1;
        return reward - c->crash_penalty;
    }

    // Next waypoint once the hold time is up. The distance progress term would see the
    // jump as negative progress, so the switch happens after this step's reward.
    if (--s->hold[idx] <= 0) {
        agent->target->pos = room_next_waypoint(c, &env->rng, agent->target->pos);
        s->hold[idx] = c->hold_steps;
        s->waypoints[idx]++;
    }
    return reward;
}

static bool room_done(DroneEnv* env, Drone* agent, int idx, StepCache* cache) {
    RoomConfig* c = (RoomConfig*)env->task_config;
    RoomState* s = (RoomState*)env->task_state;
    return s->crashed[idx] || agent->episode_length >= c->horizon;
}

static void room_log(DroneEnv* env, Drone* agent, int idx, Log* log, StepCache* cache) {
    RoomState* s = (RoomState*)env->task_state;
    TaskLog* t = &log->task[TASK_ROOM];
    float near = (float)s->near_steps[idx] / (float)(agent->episode_length > 0 ? agent->episode_length : 1);
    t->n += 1.0f;
    t->perf += s->crashed[idx] ? 0.0f : near;
    t->score += agent->episode_return;
    t->keys[0] += s->ema_dist[idx];
    t->keys[1] += (float)s->crashed[idx];
    t->keys[2] += near;
    t->keys[3] += (float)s->waypoints[idx];
}
