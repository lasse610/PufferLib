#include "drone.h"

// Indoor FPV gate racing: fly a closed loop of upright square gates inside an
// apartment-sized room (7 x 6 x 2.5 m). Touching the floor, ceiling, walls, or
// clipping a gate frame ends the episode as a crash.

#define FPV_DRONE_RADIUS 0.05f
#define FPV_FRAME_OUTER 0.14f
#define FPV_WALL_MARGIN 0.65f

typedef struct {
    float room_x, room_y, room_z;
    float gate_radius;      // half-width / half-height of the square opening (m)
    float drone_radius;     // collision clearance radius (m, default 0.05)
    int num_gates;
    float gate_reward;
    float center_weight;    // 0 = flat gate reward, 0.6 = reward dead-center bullseye passage
    float vel_cap;          // >0 = smooth quadratic penalty above this speed (m/s)
    float alpha_dist;
    float crash_penalty;
    int horizon;
} FpvRaceConfig;

typedef struct {
    Target* gates;      // true gates (physics, crossing, what the camera sees)
    Target* gates_map;  // measured gate map the ground station believes (EKF + policy obs)
    int track_id;       // increments whenever a new track is generated
    int* gate_idx;
    int* gates_passed;
    int* crashed;
    float* vel_sum;
} FpvRaceState;

static inline Vec3 fpv_cross3(Vec3 a, Vec3 b) {
    return (Vec3){
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

// Orthonormal gate axes in world frame: normal points along travel direction,
// right points to the pilot's right when approaching from the front, up is upright.
static inline void fpv_gate_axes(Vec3 normal, Vec3* right, Vec3* up) {
    Vec3 world_up = (Vec3){0.0f, 0.0f, 1.0f};
    Vec3 r = fpv_cross3(normal, world_up);
    float rn = norm3(r);
    if (rn < 1e-5f) {
        r = (Vec3){0.0f, -1.0f, 0.0f};
    } else {
        r = scalmul3(r, 1.0f / rn);
    }
    Vec3 u = fpv_cross3(r, normal);
    float un = norm3(u);
    if (un < 1e-5f) {
        u = world_up;
    } else {
        u = scalmul3(u, 1.0f / un);
    }
    *right = r;
    *up = u;
}

static void fpv_race_init(DroneEnv* env) {
    FpvRaceConfig* cfg = (FpvRaceConfig*)env->task_config;
    FpvRaceState* s = (FpvRaceState*)calloc(1, sizeof(FpvRaceState));
    s->gates = (Target*)calloc(cfg->num_gates, sizeof(Target));
    s->gates_map = (Target*)calloc(cfg->num_gates, sizeof(Target));
    s->gate_idx = (int*)calloc(env->num_agents, sizeof(int));
    s->gates_passed = (int*)calloc(env->num_agents, sizeof(int));
    s->crashed = (int*)calloc(env->num_agents, sizeof(int));
    s->vel_sum = (float*)calloc(env->num_agents, sizeof(float));
    env->task_state = s;
}

static void fpv_race_close(DroneEnv* env) {
    FpvRaceState* s = (FpvRaceState*)env->task_state;
    if (s != NULL) {
        free(s->gates);
        free(s->gates_map);
        free(s->gate_idx);
        free(s->gates_passed);
        free(s->crashed);
        free(s->vel_sum);
        free(s);
    }
    free(env->task_config);
}

static inline bool fpv_room_crashed(const FpvRaceConfig* c, Vec3 p) {
    float r = FPV_DRONE_RADIUS;
    return p.z < r || p.z > c->room_z - r ||
        fabsf(p.x) > 0.5f * c->room_x - r || fabsf(p.y) > 0.5f * c->room_y - r;
}

// Square gate crossing check: +1 = clean pass through opening in valid direction,
// -1 = hit the gate frame (or flew through backwards), 0 = did not cross plane.
// If off_frac_out != NULL, writes normalized radial offset in [0, 1] on clean pass.
static inline int fpv_check_gate(Vec3 pos, Vec3 prev_pos, const Target* gate, float drone_r,
        float* off_frac_out) {
    float prev_dot = dot3(sub3(prev_pos, gate->pos), gate->normal);
    float new_dot = dot3(sub3(pos, gate->pos), gate->normal);
    bool valid_dir = (prev_dot < 0.0f && new_dot >= 0.0f);
    bool wrong_dir = (prev_dot > 0.0f && new_dot <= 0.0f);
    if (!valid_dir && !wrong_dir) return 0;

    Vec3 dir = sub3(pos, prev_pos);
    float denom = dot3(gate->normal, dir);
    if (fabsf(denom) < 1e-9f) return 0;

    float t = -prev_dot / denom;
    Vec3 hit = add3(prev_pos, scalmul3(dir, t));
    Vec3 rel = sub3(hit, gate->pos);
    Vec3 right, up;
    fpv_gate_axes(gate->normal, &right, &up);
    float lx = fabsf(dot3(rel, right));
    float ly = fabsf(dot3(rel, up));

    float clear = gate->radius - drone_r;
    float outer = gate->radius + FPV_FRAME_OUTER;
    if (valid_dir && lx < clear && ly < clear) {
        if (off_frac_out != NULL) {
            float m = fmaxf(lx, ly) / fmaxf(clear, 1e-4f);
            *off_frac_out = clampf(m, 0.0f, 1.0f);
        }
        return 1;
    }
    if (lx < outer && ly < outer) return -1;
    return 0;
}

static void fpv_race_env_reset(DroneEnv* env) {
    FpvRaceConfig* c = (FpvRaceConfig*)env->task_config;
    FpvRaceState* s = (FpvRaceState*)env->task_state;
    unsigned int* rng = &env->rng;

    int n = c->num_gates;
    s->track_id++;
    float dir_sign = (rand_r(rng) & 1) ? 1.0f : -1.0f;
    float theta0 = rndf(0.0f, 2.0f * (float)M_PI, rng);
    float max_rx = 0.5f * c->room_x - FPV_WALL_MARGIN - c->gate_radius;
    float max_ry = 0.5f * c->room_y - FPV_WALL_MARGIN - c->gate_radius;
    float rx = rndf(0.65f * max_rx, 0.95f * max_rx, rng);
    float ry = rndf(0.65f * max_ry, 0.95f * max_ry, rng);
    float z_lo = c->gate_radius + 0.30f;
    float z_hi = c->room_z - c->gate_radius - 0.35f;

    for (int i = 0; i < n; i++) {
        float ang = theta0 + dir_sign * (2.0f * (float)M_PI * (float)i / (float)n +
            rndf(-0.18f, 0.18f, rng));
        float rscale = rndf(0.80f, 1.05f, rng);
        float gx = clampf(rx * rscale * cosf(ang), -max_rx, max_rx);
        float gy = clampf(ry * rscale * sinf(ang), -max_ry, max_ry);
        float gz = rndf(z_lo, z_hi, rng);
        s->gates[i] = (Target){0};
        s->gates[i].pos = (Vec3){gx, gy, gz};
        s->gates[i].radius = c->gate_radius;
    }

    for (int i = 0; i < n; i++) {
        Vec3 prev = s->gates[(i - 1 + n) % n].pos;
        Vec3 next = s->gates[(i + 1) % n].pos;
        Vec3 tang = sub3(next, prev);
        float len = norm3(tang);
        if (len < 1e-5f) {
            tang = (Vec3){1.0f, 0.0f, 0.0f};
        } else {
            tang = scalmul3(tang, 1.0f / len);
        }
        // Keep gates upright (nearly vertical plane, like physical stands).
        tang.z = clampf(tang.z, -0.20f, 0.20f);
        len = norm3(tang);
        s->gates[i].normal = scalmul3(tang, 1.0f / len);
    }

    // Measured gate map: what we would get by measuring the gates in the apartment
    // (tape measure / photogrammetry): per-gate position and orientation errors.
    // Physical gates are not perfectly level; the measured map assumes they are.
    if (env->fpv_gate_roll_err > 0.0f)
        for (int i = 0; i < n; i++)
            s->gates[i].roll = env->fpv_gate_roll_err * ((float)M_PI / 180.0f) * rndn(rng);
    for (int i = 0; i < n; i++) {
        s->gates_map[i] = s->gates[i];
        s->gates_map[i].roll = 0.0f;
        if (env->fpv_map_pos_err > 0.0f || env->fpv_map_ang_err > 0.0f) {
            Target* m = &s->gates_map[i];
            m->pos.x += env->fpv_map_pos_err * rndn(rng);
            m->pos.y += env->fpv_map_pos_err * rndn(rng);
            m->pos.z += env->fpv_map_pos_err * rndn(rng);
            float a = env->fpv_map_ang_err * ((float)M_PI / 180.0f);
            float dyaw = a * rndn(rng), dtilt = a * rndn(rng);
            Vec3 nn = m->normal;
            float cy = cosf(dyaw), sy = sinf(dyaw);
            nn = (Vec3){cy * nn.x - sy * nn.y, sy * nn.x + cy * nn.y, nn.z + dtilt};
            m->normal = scalmul3(nn, 1.0f / norm3(nn));
        }
    }

    // Static clutter for the realistic detector (consumes RNG only when enabled).
    env->fpv_n_clutter = 0;
    int nwall = env->fpv_static_clutter - env->fpv_static_clutter / 2;
    int nint = env->fpv_static_clutter / 2;
    for (int o = 0; o < nwall + nint + env->fpv_fake_gates && env->fpv_n_clutter < 32; o++) {
        Target t = (Target){0};
        if (o < nwall) { // window / screen / lit picture on a wall, facing into the room
            int wall = (int)(rand_r(rng) % 4u);
            float hx = 0.5f * c->room_x, hy = 0.5f * c->room_y;
            t.radius = rndf(0.15f, fminf(0.6f, 0.5f * c->room_z - 0.1f), rng);
            t.pos.z = rndf(t.radius + 0.05f, c->room_z - t.radius - 0.05f, rng); // fully inside the wall
            if (wall < 2) {
                float sgn = wall == 0 ? 1.0f : -1.0f;
                t.pos.x = sgn * (hx - 0.01f);
                t.pos.y = rndf(-hy + 0.6f, hy - 0.6f, rng);
                t.normal = (Vec3){-sgn, 0.0f, 0.0f};
            } else {
                float sgn = wall == 2 ? 1.0f : -1.0f;
                t.pos.y = sgn * (hy - 0.01f);
                t.pos.x = rndf(-hx + 0.6f, hx - 0.6f, rng);
                t.normal = (Vec3){0.0f, -sgn, 0.0f};
            }
        } else { // lamp / appliance (o < nwall+nint) or adversarial fake gate, inside the room
            int fake = o >= nwall + nint;
            t.radius = fake ? c->gate_radius : rndf(0.08f, 0.30f, rng);
            for (int tries = 0; tries < 20; tries++) {
                t.pos = (Vec3){rndf(-0.5f * c->room_x + 0.4f, 0.5f * c->room_x - 0.4f, rng),
                               rndf(-0.5f * c->room_y + 0.4f, 0.5f * c->room_y - 0.4f, rng),
                               fake ? rndf(z_lo, z_hi, rng) : rndf(t.radius + 0.05f, c->room_z - t.radius - 0.05f, rng)};
                float dmin = 1e9f;
                for (int i = 0; i < n; i++) dmin = fminf(dmin, norm3(sub3(t.pos, s->gates[i].pos)));
                if (dmin > 1.0f) break;
            }
            float yaw = rndf(0.0f, 2.0f * (float)M_PI, rng);
            t.normal = (Vec3){cosf(yaw), sinf(yaw), 0.0f};
        }
        env->fpv_clutter[env->fpv_n_clutter++] = t;
    }
}

static inline Quat fpv_spawn_quat(float yaw, unsigned int* rng) {
    float rx = rndf(-0.14f, 0.14f, rng);
    float ry = rndf(-0.14f, 0.14f, rng);
    Quat qz = {cosf(0.5f * yaw), 0.0f, 0.0f, sinf(0.5f * yaw)};
    Quat qx = {cosf(0.5f * rx), sinf(0.5f * rx), 0.0f, 0.0f};
    Quat qy = {cosf(0.5f * ry), 0.0f, sinf(0.5f * ry), 0.0f};
    return quat_mul(qz, quat_mul(qy, qx));
}

static void fpv_race_reset(DroneEnv* env, Drone* agent, int idx) {
    FpvRaceConfig* c = (FpvRaceConfig*)env->task_config;
    FpvRaceState* s = (FpvRaceState*)env->task_state;
    unsigned int* rng = &env->rng;

    int g = (int)(rand_r(rng) % (unsigned int)c->num_gates);
    const Target* gate = &s->gates[g];
    Vec3 p;
    if (env->fpv_spawn_mode == 1) {
        // Safe spawn: a flyable racing situation. Try a straight-on approach in front of a
        // random gate; reject spawns that would need clamping against a wall or sit close to
        // another gate (a clamped spawn becomes an oblique, sometimes impossible approach).
        // Fallback: on the line from the previous gate, as right after passing it.
        int ok = 0;
        for (int tries = 0; tries < 12 && !ok; tries++) {
            g = (int)(rand_r(rng) % (unsigned int)c->num_gates);
            gate = &s->gates[g];
            float back = rndf(1.2f, 1.9f, rng);
            p = sub3(gate->pos, scalmul3(gate->normal, back));
            p.x += rndf(-0.15f, 0.15f, rng);
            p.y += rndf(-0.15f, 0.15f, rng);
            p.z += rndf(-0.12f, 0.12f, rng);
            ok = fabsf(p.x) < 0.5f * c->room_x - 0.45f && fabsf(p.y) < 0.5f * c->room_y - 0.45f &&
                 p.z > 0.45f && p.z < c->room_z - 0.45f;
            for (int k = 0; k < c->num_gates && ok; k++)
                if (k != g && norm3(sub3(p, s->gates[k].pos)) < 0.6f) ok = 0;
        }
        if (!ok) {
            const Target* prev = &s->gates[(g - 1 + c->num_gates) % c->num_gates];
            Vec3 a = add3(prev->pos, scalmul3(prev->normal, 0.4f));
            p = add3(a, scalmul3(sub3(gate->pos, a), rndf(0.15f, 0.35f, rng)));
        }
        p.x = clampf(p.x, -0.5f * c->room_x + 0.35f, 0.5f * c->room_x - 0.35f);
        p.y = clampf(p.y, -0.5f * c->room_y + 0.35f, 0.5f * c->room_y - 0.35f);
        p.z = clampf(p.z, 0.35f, c->room_z - 0.35f);
    } else {
        float back = rndf(1.2f, 1.9f, rng);
        p = sub3(gate->pos, scalmul3(gate->normal, back));
        p.x = clampf(p.x + rndf(-0.20f, 0.20f, rng), -0.5f * c->room_x + 0.35f, 0.5f * c->room_x - 0.35f);
        p.y = clampf(p.y + rndf(-0.20f, 0.20f, rng), -0.5f * c->room_y + 0.35f, 0.5f * c->room_y - 0.35f);
        p.z = clampf(p.z + rndf(-0.18f, 0.18f, rng), 0.35f, c->room_z - 0.35f);
    }

    Vec3 to_gate = sub3(gate->pos, p);
    float yaw = atan2f(to_gate.y, to_gate.x) + rndf(-0.30f, 0.30f, rng);
    agent->state.pos = p;
    agent->state.quat = fpv_spawn_quat(yaw, rng);
    agent->state.vel = (Vec3){
        0.2f * rndn(rng),
        0.2f * rndn(rng),
        0.15f * rndn(rng),
    };
    agent->state.omega = (Vec3){
        0.3f * rndn(rng),
        0.3f * rndn(rng),
        0.3f * rndn(rng),
    };

    s->gate_idx[idx] = g;
    s->gates_passed[idx] = 0;
    s->crashed[idx] = 0;
    s->vel_sum[idx] = 0.0f;
    *agent->target = *gate;
}

static float fpv_race_reward(DroneEnv* env, Drone* agent, int idx, StepCache* cache) {
    FpvRaceConfig* c = (FpvRaceConfig*)env->task_config;
    FpvRaceState* s = (FpvRaceState*)env->task_state;

    s->vel_sum[idx] += cache->vel;

    if (fpv_room_crashed(c, agent->state.pos)) {
        s->crashed[idx] = 1;
        return -c->crash_penalty;
    }

    float reward = c->alpha_dist * (cache->prev_dist - cache->dist);
    if (c->vel_cap > 0.0f && cache->vel > c->vel_cap) {
        float over = cache->vel - c->vel_cap;
        reward -= 0.025f * over * over;
    }
    float off_frac = 0.0f;
    int res = fpv_check_gate(agent->state.pos, agent->prev_pos, &s->gates[s->gate_idx[idx]],
        c->drone_radius, &off_frac);
    if (res == 1) {
        s->gates_passed[idx]++;
        s->gate_idx[idx] = (s->gate_idx[idx] + 1) % c->num_gates;
        *agent->target = s->gates[s->gate_idx[idx]];
        float mult = 1.0f - c->center_weight * off_frac * off_frac;
        reward += c->gate_reward * mult;
    } else if (res == -1) {
        s->crashed[idx] = 1;
        return -c->crash_penalty;
    }
    return reward;
}

static bool fpv_race_done(DroneEnv* env, Drone* agent, int idx, StepCache* cache) {
    FpvRaceConfig* c = (FpvRaceConfig*)env->task_config;
    FpvRaceState* s = (FpvRaceState*)env->task_state;
    return s->crashed[idx] || agent->episode_length >= c->horizon;
}

static void fpv_race_log(DroneEnv* env, Drone* agent, int idx, Log* log, StepCache* cache) {
    FpvRaceConfig* c = (FpvRaceConfig*)env->task_config;
    FpvRaceState* s = (FpvRaceState*)env->task_state;
    TaskLog* t = &log->task[TASK_FPV_RACE];
    float passed = (float)s->gates_passed[idx];
    t->n += 1.0f;
    t->perf += fminf(passed / (float)c->num_gates, 1.0f);
    t->score += passed;
    t->keys[0] += passed;
    t->keys[1] += s->gates_passed[idx] >= c->num_gates ? 1.0f : 0.0f;
    t->keys[2] += (float)s->crashed[idx];
    t->keys[3] += agent->episode_length > 0 ? s->vel_sum[idx] / (float)agent->episode_length : 0.0f;
}

// Same as fpv_race_get_gates but from the measured map (what the ground station believes).
static inline void fpv_race_get_map_gates(const DroneEnv* env, int idx,
        const Target** cur_out, const Target** next_out) {
    const FpvRaceConfig* c = (const FpvRaceConfig*)env->task_config;
    const FpvRaceState* s = (const FpvRaceState*)env->task_state;
    int g = s->gate_idx[idx];
    *cur_out = &s->gates_map[g];
    *next_out = &s->gates_map[(g + 1) % c->num_gates];
}

// Helper for onboard FPV corner observations: returns current and next-next gates.
static inline void fpv_race_get_gates(const DroneEnv* env, int idx,
        const Target** cur_out, const Target** next_out) {
    const FpvRaceConfig* c = (const FpvRaceConfig*)env->task_config;
    const FpvRaceState* s = (const FpvRaceState*)env->task_state;
    int g = s->gate_idx[idx];
    *cur_out = &s->gates[g];
    *next_out = &s->gates[(g + 1) % c->num_gates];
}
