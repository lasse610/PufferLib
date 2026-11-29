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
    int track_diverse;      // 0 = ovals only, 1 = ovals + figure-8 + L-hairpins + chicanes + floor-standing W-slalom
    int obstacles;          // 0 = open room, 1 = random static 3D sofas, pillars, and overhanging tabletops!
    int acrobat;            // 1 = add Split-S steep dive rings + narrow knife-edge vertical slots!
    int moving_hoop;        // 1 = one gate dynamically moves/bobs like a human holding a glowing hoop!
    float toss_prob;        // probability of mid-air upside-down tumbling hand-toss spawn!
    float alpha_dist;
    float crash_penalty;
    int horizon;
} FpvRaceConfig;

typedef struct {
    Target* gates;      // true gates (physics, crossing, what the camera sees)
    Target* gates_map;  // measured gate map the ground station believes (EKF + policy obs)
    FpvBox obstacles[FPV_MAX_OBSTACLES]; // static 3D room furniture/obstacles (sofas, tables, pillars)
    int n_obstacles;
    int slot_gate_idx;  // >=0 if this gate is flanked by narrow knife-edge slot pillars
    int dyn_gate_idx;   // >=0 if this gate is dynamically moving (human-held hoop!)
    Vec3 dyn_home;
    Vec3 dyn_right;
    float dyn_amp_r, dyn_amp_z, dyn_freq_r, dyn_freq_z, dyn_ph_r, dyn_ph_z, dyn_t;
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

static inline float fpv_box_dist(Vec3 p, const FpvBox* b) {
    float dx = fmaxf(fabsf(p.x - b->cx) - b->hx, 0.0f);
    float dy = fmaxf(fabsf(p.y - b->cy) - b->hy, 0.0f);
    float dz = fmaxf(fabsf(p.z - b->cz) - b->hz, 0.0f);
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

static inline bool fpv_room_crashed(const FpvRaceConfig* c, const FpvRaceState* s, Vec3 p, Quat q) {
    float r = FPV_DRONE_RADIUS;
    if (p.z < r || p.z > c->room_z - r ||
        fabsf(p.x) > 0.5f * c->room_x - r || fabsf(p.y) > 0.5f * c->room_y - r)
        return true;
    if (c->acrobat && s->n_obstacles > 0) {
        // Exact oriented flat-cylinder collision (r_disc=0.078m, h_z=0.024m):
        // flat drone (15.6cm wide) CANNOT fit a 15.2cm knife-edge slot; rolled 80-90 deg (4.8cm thin) slices right through!
        float R[9];
        ekf_quat_to_R(q, R);
        Vec3 bz = {R[2], R[5], R[8]};
        for (int i = 0; i < s->n_obstacles; i++) {
            const FpvBox* b = &s->obstacles[i];
            Vec3 cp = {
                clampf(p.x, b->cx - b->hx, b->cx + b->hx),
                clampf(p.y, b->cy - b->hy, b->cy + b->hy),
                clampf(p.z, b->cz - b->hz, b->cz + b->hz),
            };
            Vec3 diff = sub3(p, cp);
            float d = norm3(diff);
            if (d < 1e-5f) return true;
            Vec3 n = scalmul3(diff, 1.0f / d);
            float cos_a = fabsf(dot3(bz, n));
            float sin_a = sqrtf(fmaxf(0.0f, 1.0f - cos_a * cos_a));
            float r_eff = 0.112f * sin_a + 0.028f * cos_a;
            if (d < r_eff) return true;
        }
        return false;
    }
    for (int i = 0; i < s->n_obstacles; i++) {
        if (fpv_box_dist(p, &s->obstacles[i]) < r) return true;
    }
    return false;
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
    float r_lo = 0.65f;
    float rx = rndf(r_lo * max_rx, 0.96f * max_rx, rng);
    float ry = rndf(r_lo * max_ry, 0.96f * max_ry, rng);
    float z_lo = c->track_diverse ? (c->gate_radius + 0.08f) : (c->gate_radius + 0.30f);
    float z_hi = c->track_diverse ? fminf(1.45f, c->room_z - c->gate_radius - 0.35f)
                                  : (c->room_z - c->gate_radius - 0.35f);

    int topo = c->track_diverse ? (int)(rand_r(rng) % 5u) : 0;
    float c_rot = cosf(theta0), s_rot = sinf(theta0);
    // L-shaped hairpin + concave S-bend template (in normalized [-1, 1]^2 room coords)
    static const float l_xy[6][2] = {
        {-0.92f, -0.78f}, { 0.00f, -0.82f}, { 0.92f, -0.58f},
        { 0.78f,  0.76f}, {-0.14f,  0.14f}, {-0.88f,  0.72f},
    };
    // All-floor technical W-slalom / sharp hairpin template
    static const float w_xy[6][2] = {
        {-0.92f, -0.75f}, {-0.86f,  0.72f}, {-0.08f, -0.15f},
        { 0.85f,  0.78f}, { 0.92f, -0.70f}, { 0.05f, -0.86f},
    };
    for (int i = 0; i < n; i++) {
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        int idx_dir = dir_sign > 0.0f ? i : (n - 1 - i);
        if (topo == 0) {
            // Sweeping oval
            float ang = theta0 + dir_sign * (2.0f * (float)M_PI * (float)i / (float)n +
                rndf(-0.18f, 0.18f, rng));
            float rscale = rndf(0.80f, 1.05f, rng);
            gx = rx * rscale * cosf(ang);
            gy = ry * rscale * sinf(ang);
        } else if (topo == 1 && n == 6) {
            // 3D Figure-8 (Gerono lemniscate): hard left-to-right S-turn reversals + over/under crossing!
            float t = (float)M_PI / 6.0f + (2.0f * (float)M_PI * (float)idx_dir / 6.0f + rndf(-0.07f, 0.07f, rng));
            float lx = rx * 0.96f * cosf(t);
            float ly = ry * 0.94f * sinf(2.0f * t);
            gx = c_rot * lx - s_rot * ly;
            gy = s_rot * lx + c_rot * ly;
        } else if (topo == 2 && n == 6) {
            // L-shaped two-room hairpin (150-deg U-turns + straight sprint + concave doorway bend!)
            float lx = rx * (l_xy[idx_dir][0] + rndf(-0.08f, 0.08f, rng));
            float ly = ry * (l_xy[idx_dir][1] + rndf(-0.08f, 0.08f, rng));
            gx = c_rot * lx - s_rot * ly;
            gy = s_rot * lx + c_rot * ly;
        } else if (topo == 3) {
            // Chicane / zig-zag slalom (alternating tight inner apex and outer wall gates!)
            float ang = theta0 + dir_sign * (2.0f * (float)M_PI * (float)i / (float)n +
                rndf(-0.12f, 0.12f, rng));
            float rscale = (i & 1) ? rndf(0.42f, 0.62f, rng) : rndf(0.92f, 1.05f, rng);
            gx = rx * rscale * cosf(ang);
            gy = ry * rscale * sinf(ang);
        } else if (topo == 4 && n == 6) {
            // All-floor technical W-slalom + double hairpin (trains ground-skimming precision!)
            float lx = rx * (w_xy[idx_dir][0] + rndf(-0.08f, 0.08f, rng));
            float ly = ry * (w_xy[idx_dir][1] + rndf(-0.08f, 0.08f, rng));
            gx = c_rot * lx - s_rot * ly;
            gy = s_rot * lx + c_rot * ly;
        } else {
            // Random arbitrary-angle indoor polygon (unpredictable 90-165 deg turns & uneven leg lengths!)
            float ang = theta0 + dir_sign * (2.0f * (float)M_PI * (float)i / (float)n +
                rndf(-0.34f, 0.34f, rng));
            float rscale = rndf(0.38f, 1.06f, rng);
            gx = rx * rscale * cosf(ang);
            gy = ry * rscale * sinf(ang);
        }
        gx = clampf(gx, -max_rx, max_rx);
        gy = clampf(gy, -max_ry, max_ry);
        if (c->track_diverse) {
            // Realistic living-room heights: floor-standing (0.43..0.60m) & chair/table (0.70..1.45m)
            if (topo == 1 && n == 6 && (idx_dir == 1 || idx_dir == 4)) {
                gz = (idx_dir == 1) ? rndf(1.25f, z_hi, rng) : rndf(z_lo, z_lo + 0.10f, rng);
            } else if (topo == 3) {
                gz = (i & 1) ? rndf(z_lo, z_lo + 0.15f, rng) : rndf(0.95f, z_hi, rng);
            } else if (topo == 4) {
                gz = rndf(z_lo, z_lo + 0.12f, rng); // 100% floor-standing track!
            } else {
                gz = (rndf(0.0f, 1.0f, rng) < 0.60f) ? rndf(z_lo, z_lo + 0.25f, rng) : rndf(0.70f, z_hi, rng);
            }
        } else {
            gz = rndf(z_lo, z_hi, rng);
        }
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

    // Acrobat mode: 35% of tracks feature a STEEP 50-55 deg Split-S DIVE RING (camera-visible on approach!)
    // high above a low floor pull-out gate — forcing a dramatic nose-down Split-S plunge!
    int split_s_gate = -1;
    if (c->acrobat && n >= 5 && rndf(0.0f, 1.0f, rng) < 0.35f) {
        split_s_gate = (int)(rand_r(rng) % (unsigned int)n);
        int g_prev = (split_s_gate - 1 + n) % n;
        int g_next = (split_s_gate + 1) % n;
        s->gates[g_prev].pos.z = rndf(1.55f, fminf(1.85f, c->room_z - c->gate_radius - 0.25f), rng);
        s->gates[split_s_gate].pos.z = rndf(1.30f, 1.55f, rng);
        Vec3 nh = s->gates[split_s_gate].normal;
        nh.z = 0.0f;
        float nhl = fmaxf(norm3(nh), 1e-4f);
        // 52 deg downward dive normal: 100% visible in +20 deg FPV cam on approach, forces steep plunge!
        s->gates[split_s_gate].normal = (Vec3){0.62f * nh.x / nhl, 0.62f * nh.y / nhl, -0.785f};
        s->gates[g_next].pos.z = rndf(z_lo, z_lo + 0.14f, rng);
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

    // Static 3D room furniture / obstacle boxes (sofas, coffee tables, pillars, overhanging tabletops!)
    // On 70% of tracks when enabled, spawn 2..4 solid boxes guaranteed clear of all gate openings & legs.
    s->n_obstacles = 0;
    if (c->obstacles && rndf(0.0f, 1.0f, rng) < 0.70f) {
        int n_target = 2 + (int)(rand_r(rng) % 3u); // 2..4 realistic room obstacles
        for (int oi = 0; oi < n_target && s->n_obstacles < FPV_MAX_OBSTACLES; oi++) {
            int kind = oi % 3; // 0: sofa/coffee-table under/beside leg, 1: tall pillar/lamp, 2: overhanging tabletop!
            for (int tries = 0; tries < 20; tries++) {
                FpvBox b = {0};
                if (kind == 0) {
                    // Low sofa / coffee table sitting on the floor near a random leg midpoint
                    int leg = (int)(rand_r(rng) % (unsigned int)n);
                    Vec3 a = s->gates[leg].pos, d = s->gates[(leg + 1) % n].pos;
                    float frac = rndf(0.30f, 0.70f, rng);
                    Vec3 mid = add3(a, scalmul3(sub3(d, a), frac));
                    float hx = rndf(0.35f, 0.85f, rng), hy = rndf(0.30f, 0.65f, rng);
                    float lat = (rand_r(rng) & 1) ? 1.0f : -1.0f;
                    float cx = mid.x, cy = mid.y, top_z = 0.0f;
                    if (mid.z > 0.85f && rndf(0.0f, 1.0f, rng) < 0.65f) {
                        top_z = rndf(0.40f, fminf(0.98f, mid.z - 0.30f), rng);
                        cx += rndf(-0.30f, 0.30f, rng);
                        cy += rndf(-0.30f, 0.30f, rng);
                    } else {
                        Vec3 dir = sub3(d, a); dir.z = 0.0f;
                        float dl = fmaxf(norm3(dir), 1e-4f);
                        float px = -dir.y / dl, py = dir.x / dl;
                        float off = fmaxf(hx, hy) + rndf(0.40f, 0.80f, rng);
                        cx = mid.x + lat * px * off;
                        cy = mid.y + lat * py * off;
                        top_z = rndf(0.45f, 1.15f, rng);
                    }
                    b = (FpvBox){cx, cy, 0.5f * top_z, hx, hy, 0.5f * top_z};
                } else if (kind == 1) {
                    // Tall pillar / floor lamp / wall divider beside a leg
                    int leg = (int)(rand_r(rng) % (unsigned int)n);
                    Vec3 a = s->gates[leg].pos, d = s->gates[(leg + 1) % n].pos;
                    Vec3 mid = add3(a, scalmul3(sub3(d, a), rndf(0.28f, 0.72f, rng)));
                    Vec3 dir = sub3(d, a); dir.z = 0.0f;
                    float dl = fmaxf(norm3(dir), 1e-4f);
                    float px = -dir.y / dl, py = dir.x / dl;
                    float lat = (rand_r(rng) & 1) ? 1.0f : -1.0f;
                    float hx = rndf(0.18f, 0.35f, rng), hy = rndf(0.18f, 0.35f, rng);
                    float off = fmaxf(hx, hy) + rndf(0.45f, 0.90f, rng);
                    float top_z = rndf(1.25f, c->room_z, rng);
                    b = (FpvBox){mid.x + lat * px * off, mid.y + lat * py * off, 0.5f * top_z, hx, hy, 0.5f * top_z};
                } else {
                    // Overhanging tabletop right ABOVE a low/floor-standing gate (trains under-table flying!)
                    int gi = (int)(rand_r(rng) % (unsigned int)n);
                    const Target* g = &s->gates[gi];
                    if (g->pos.z > 0.72f) continue;
                    float hx = rndf(0.45f, 0.80f, rng), hy = rndf(0.40f, 0.70f, rng);
                    float z_bot = g->pos.z + g->radius + rndf(0.18f, 0.32f, rng);
                    float hz = 0.05f;
                    if (z_bot + 2.0f * hz >= c->room_z - 0.15f) continue;
                    b = (FpvBox){g->pos.x + rndf(-0.18f, 0.18f, rng), g->pos.y + rndf(-0.18f, 0.18f, rng),
                                 z_bot + hz, hx, hy, hz};
                }
                // Verify strict clearance against ALL gates and ALL straight-line flight chords!
                int ok = 1;
                for (int gi = 0; gi < n && ok; gi++) {
                    float gd = fpv_box_dist(s->gates[gi].pos, &b);
                    float min_gd = (kind == 2) ? (c->gate_radius + 0.16f) : (c->gate_radius + 0.30f);
                    if (gd < min_gd) ok = 0;
                    Vec3 a = s->gates[gi].pos, d = s->gates[(gi + 1) % n].pos;
                    for (int si = 1; si <= 7 && ok; si++) {
                        float u = (float)si / 8.0f;
                        Vec3 pt = add3(a, scalmul3(sub3(d, a), u));
                        if (fpv_box_dist(pt, &b) < (kind == 2 ? 0.18f : 0.32f)) ok = 0;
                    }
                }
                if (ok) {
                    s->obstacles[s->n_obstacles++] = b;
                    break;
                }
            }
        }
    }

    // Acrobat mode: 45% of tracks flank one upright gate with TWO solid KNIFE-EDGE SLOT PILLARS
    // leaving a 19.6..21.6 cm vertical gap (+-9.8..10.8cm) — tight enough that flat (18.8cm) clips almost
    // every time while rolling 70-90 deg knife-edge (5.2cm thin!) gives 7cm clearance on each side!
    s->slot_gate_idx = -1;
    if (c->acrobat && s->n_obstacles + 2 <= FPV_MAX_OBSTACLES && rndf(0.0f, 1.0f, rng) < 0.45f) {
        for (int tries = 0; tries < 8; tries++) {
            int gi = (int)(rand_r(rng) % (unsigned int)n);
            if (gi == split_s_gate) continue;
            const Target* g = &s->gates[gi];
            Vec3 gr, gu;
            fpv_gate_axes(g->normal, &gr, &gu);
            float ph = 0.085f;
            float proj_r = ph * (fabsf(gr.x) + fabsf(gr.y));
            float slot_half = rndf(0.118f, 0.130f, rng); // 23.6..26.0 cm vertical slot (flat 22.4cm clips; knife-edge 5.6cm has +-9.5cm margin!)
            float off = slot_half + proj_r;
            FpvBox bl = {g->pos.x - gr.x * off, g->pos.y - gr.y * off, 0.5f * c->room_z, ph, ph, 0.5f * c->room_z};
            FpvBox br = {g->pos.x + gr.x * off, g->pos.y + gr.y * off, 0.5f * c->room_z, ph, ph, 0.5f * c->room_z};
            int ok = 1;
            for (int oj = 0; oj < n && ok; oj++) {
                if (oj == gi) continue;
                if (fpv_box_dist(s->gates[oj].pos, &bl) < c->gate_radius + 0.30f ||
                    fpv_box_dist(s->gates[oj].pos, &br) < c->gate_radius + 0.30f) ok = 0;
            }
            if (ok) {
                s->obstacles[s->n_obstacles++] = bl;
                s->obstacles[s->n_obstacles++] = br;
                s->slot_gate_idx = gi;
                break;
            }
        }
    }

    // Dynamic Moving Hoop setup (human holding & moving one glowing hoop smoothly mid-flight!)
    s->dyn_gate_idx = -1;
    s->dyn_t = 0.0f;
    if (c->moving_hoop && n >= 4) {
        int di = (int)(rand_r(rng) % (unsigned int)n);
        if (di == s->slot_gate_idx) di = (di + 1) % n;
        s->dyn_gate_idx = di;
        s->dyn_home = s->gates[di].pos;
        Vec3 gu;
        fpv_gate_axes(s->gates[di].normal, &s->dyn_right, &gu);
        float amp_r = rndf(0.32f, 0.58f, rng);
        float amp_z = rndf(0.12f, 0.26f, rng);
        // Shrink lateral sweep cleanly if a sofa/table/pillar sits inside the sweep corridor!
        for (int tries = 0; tries < 4; tries++) {
            int hit_obs = 0;
            for (int oi = 0; oi < s->n_obstacles && !hit_obs; oi++) {
                const FpvBox* b = &s->obstacles[oi];
                for (int si = -2; si <= 2; si++) {
                    Vec3 pt = add3(s->dyn_home, scalmul3(s->dyn_right, 0.5f * (float)si * amp_r));
                    float dx = fabsf(pt.x - b->cx) - (b->hx + c->gate_radius);
                    float dy = fabsf(pt.y - b->cy) - (b->hy + c->gate_radius);
                    float dz = fabsf(pt.z - b->cz) - (b->hz + c->gate_radius);
                    if (dx < 0.0f && dy < 0.0f && dz < 0.0f) { hit_obs = 1; break; }
                }
            }
            if (!hit_obs) break;
            amp_r *= 0.65f;
        }
        s->dyn_amp_r = amp_r;
        s->dyn_amp_z = amp_z;
        s->dyn_freq_r = rndf(0.20f, 0.38f, rng) * 2.0f * (float)M_PI;
        s->dyn_freq_z = rndf(0.16f, 0.30f, rng) * 2.0f * (float)M_PI;
        // Start smoothly from dyn_home at t=0 (zero tick-1 teleport!), random initial direction
        s->dyn_ph_r = (rand_r(rng) & 1) ? 0.0f : (float)M_PI;
        s->dyn_ph_z = (rand_r(rng) & 1) ? 0.0f : (float)M_PI;
    }
}

static inline void fpv_race_step_moving_hoop(DroneEnv* env, float dt) {
    if (env->task != TASK_FPV_RACE) return;
    FpvRaceConfig* c = (FpvRaceConfig*)env->task_config;
    FpvRaceState* s = (FpvRaceState*)env->task_state;
    if (s->dyn_gate_idx < 0) return;
    s->dyn_t += dt;
    int di = s->dyn_gate_idx;
    float ar = s->dyn_amp_r, az = s->dyn_amp_z;
    float wr = s->dyn_freq_r, wz = s->dyn_freq_z;
    float sr = sinf(wr * s->dyn_t + s->dyn_ph_r), cr = cosf(wr * s->dyn_t + s->dyn_ph_r);
    float sz = sinf(wz * s->dyn_t + s->dyn_ph_z), cz = cosf(wz * s->dyn_t + s->dyn_ph_z);
    float max_x = 0.5f * c->room_x - FPV_WALL_MARGIN - c->gate_radius;
    float max_y = 0.5f * c->room_y - FPV_WALL_MARGIN - c->gate_radius;
    Vec3 p = add3(s->dyn_home, scalmul3(s->dyn_right, ar * sr));
    p.x = clampf(p.x, -max_x, max_x);
    p.y = clampf(p.y, -max_y, max_y);
    p.z = clampf(s->dyn_home.z + az * sz, c->gate_radius + 0.12f, c->room_z - c->gate_radius - 0.25f);
    s->gates[di].pos = p;
    s->gates[di].vel = (Vec3){
        s->dyn_right.x * ar * wr * cr,
        s->dyn_right.y * ar * wr * cr,
        az * wz * cz,
    };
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
            float z_min_sp = c->track_diverse ? 0.28f : 0.45f;
            ok = fabsf(p.x) < 0.5f * c->room_x - 0.45f && fabsf(p.y) < 0.5f * c->room_y - 0.45f &&
                 p.z > z_min_sp && p.z < c->room_z - 0.45f;
            for (int k = 0; k < c->num_gates && ok; k++)
                if (k != g && norm3(sub3(p, s->gates[k].pos)) < 0.6f) ok = 0;
            for (int k = 0; k < s->n_obstacles && ok; k++) {
                if (fpv_box_dist(p, &s->obstacles[k]) < 0.25f) ok = 0;
                Vec3 mid_sp = scalmul3(add3(p, gate->pos), 0.5f);
                if (fpv_box_dist(mid_sp, &s->obstacles[k]) < 0.20f) ok = 0;
            }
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
    if (c->toss_prob > 0.0f && rndf(0.0f, 1.0f, rng) < c->toss_prob) {
        // Mid-air upside-down / spinning hand-toss launch!
        // Ensure >= 1.25 m height and clear of walls, gates, and obstacles so recovery is physically fair.
        for (int tries = 0; tries < 12; tries++) {
            Vec3 tp = {
                rndf(-0.5f * c->room_x + 0.70f, 0.5f * c->room_x - 0.70f, rng),
                rndf(-0.5f * c->room_y + 0.70f, 0.5f * c->room_y - 0.70f, rng),
                rndf(1.25f, fmaxf(1.35f, c->room_z - 0.50f), rng),
            };
            int ok_t = 1;
            for (int k = 0; k < c->num_gates && ok_t; k++)
                if (norm3(sub3(tp, s->gates[k].pos)) < 0.65f) ok_t = 0;
            for (int k = 0; k < s->n_obstacles && ok_t; k++)
                if (fpv_box_dist(tp, &s->obstacles[k]) < 0.45f) ok_t = 0;
            if (ok_t) { p = tp; break; }
        }
        // Full SO(3) tumble attitude (half of tosses start completely inverted!)
        float rx = rndf(-(float)M_PI, (float)M_PI, rng);
        float ry = rndf(-0.48f * (float)M_PI, 0.48f * (float)M_PI, rng);
        float rz = rndf(-(float)M_PI, (float)M_PI, rng);
        Quat qz = {cosf(0.5f * rz), 0.0f, 0.0f, sinf(0.5f * rz)};
        Quat qy = {cosf(0.5f * ry), 0.0f, sinf(0.5f * ry), 0.0f};
        Quat qx = {cosf(0.5f * rx), sinf(0.5f * rx), 0.0f, 0.0f};
        agent->state.pos = p;
        agent->state.quat = quat_mul(qz, quat_mul(qy, qx));
        agent->state.vel = (Vec3){
            rndf(-2.2f, 2.2f, rng),
            rndf(-2.2f, 2.2f, rng),
            rndf(-1.0f, 1.5f, rng),
        };
        agent->state.omega = (Vec3){
            rndf(-10.0f, 10.0f, rng),
            rndf(-10.0f, 10.0f, rng),
            rndf(-8.0f, 8.0f, rng),
        };
    } else {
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
    }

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

    if (fpv_room_crashed(c, s, agent->state.pos, agent->state.quat)) {
        s->crashed[idx] = 1;
        return -c->crash_penalty;
    }

    float reward = c->alpha_dist * (cache->prev_dist - cache->dist);
    if (c->vel_cap > 0.0f && cache->vel > c->vel_cap) {
        float over = cache->vel - c->vel_cap;
        reward -= 0.025f * over * over;
    }
    // Smooth dense clearance gradient (uses true oriented clearance when acrobat=1 so knife-edge slicing is rewarded!)
    if (s->n_obstacles > 0) {
        float dmin = 1e9f;
        if (c->acrobat) {
            float R[9];
            ekf_quat_to_R(agent->state.quat, R);
            Vec3 bz = {R[2], R[5], R[8]};
            for (int i = 0; i < s->n_obstacles; i++) {
                const FpvBox* b = &s->obstacles[i];
                Vec3 cp = {
                    clampf(agent->state.pos.x, b->cx - b->hx, b->cx + b->hx),
                    clampf(agent->state.pos.y, b->cy - b->hy, b->cy + b->hy),
                    clampf(agent->state.pos.z, b->cz - b->hz, b->cz + b->hz),
                };
                Vec3 diff = sub3(agent->state.pos, cp);
                float d = norm3(diff);
                float r_eff = 0.112f;
                if (d > 1e-5f) {
                    float cos_a = fabsf(dot3(bz, scalmul3(diff, 1.0f / d)));
                    r_eff = 0.112f * sqrtf(fmaxf(0.0f, 1.0f - cos_a * cos_a)) + 0.028f * cos_a;
                }
                float dc = d - r_eff;
                if (dc < dmin) dmin = dc;
            }
            if (dmin < 0.14f) {
                float pen = fmaxf(0.0f, 0.14f - dmin) / 0.14f;
                reward -= 0.015f * pen * pen;
            }
        } else {
            for (int i = 0; i < s->n_obstacles; i++) {
                float d = fpv_box_dist(agent->state.pos, &s->obstacles[i]);
                if (d < dmin) dmin = d;
            }
            if (dmin < 0.24f) {
                float pen = (0.24f - dmin) / 0.24f;
                reward -= 0.025f * pen * pen;
            }
        }
    }
    int cur_gi = s->gate_idx[idx];
    float off_frac = 0.0f;
    int res = fpv_check_gate(agent->state.pos, agent->prev_pos, &s->gates[cur_gi],
        c->drone_radius, &off_frac);
    if (res == 1) {
        s->gates_passed[idx]++;
        s->gate_idx[idx] = (cur_gi + 1) % c->num_gates;
        *agent->target = s->gates[s->gate_idx[idx]];
        float mult = 1.0f - c->center_weight * off_frac * off_frac;
        reward += c->gate_reward * mult;
        // Knife-edge discovery bonus when slicing rolled through a pinched vertical slot!
        if (c->acrobat && cur_gi == s->slot_gate_idx) {
            float R[9];
            ekf_quat_to_R(agent->state.quat, R);
            Vec3 bz = {R[2], R[5], R[8]};
            Vec3 gr, gu;
            fpv_gate_axes(s->gates[cur_gi].normal, &gr, &gu);
            float knife = fabsf(dot3(bz, gr)); // 0 = flat, 1 = pure 90 deg knife-edge!
            reward += 2.0f * knife;
        }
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
