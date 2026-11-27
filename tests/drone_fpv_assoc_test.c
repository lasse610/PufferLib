// EKF data-association stress test: can the 8-state visual-inertial EKF survive a REAL gate
// detector (unlabeled corner points of every gate in view, corner misses, clutter false
// positives, floor reflections, heavy noise, frame drops) instead of perfectly labeled corners?
//
// No trained policy needed: a scripted ANGLE-mode autopilot flies the randomized 6-gate
// apartment tracks at ~3 m/s. Each scenario runs twice:
//   ctrl=truth : autopilot reads true state  -> pure estimation quality on racing trajectories
//   ctrl=ekf   : autopilot reads EKF estimate -> closed loop: can you actually FLY on it?
//
// Build (Linux, from repo root; raylib only needed for headers):
//   gcc -O2 -w -DPLATFORM_DESKTOP -I. -Isrc -Ivendor -Iocean/drone \
//       -Iraylib-5.5_linux_amd64/include tests/drone_fpv_assoc_test.c \
//       raylib-5.5_linux_amd64/lib/libraylib.a -lGL -lm -lpthread -ldl -o drone_fpv_assoc_test
#include "drone.h"

#define N_DRONES 32
#define N_STEPS 4000
#define N_TRACKS 16   // the gate track is generated once per env reset: average over tracks

typedef struct {
    const char* name;
    int det_mode;
    float noise, frame_drop, corner_drop, fp_rate, reflect, min_size;
    int color; float color_err, reflect_reject;
    int static_clutter, fake_gates;
} Scenario;

typedef struct {
    double pe_sum, n, n_gt30, n_gt100;
    double episodes, diverged, gates, laps, crashes;
    double bad_tracks; // tracks where >10% of episodes diverged
    EkfAssocStats a;
} Result;

static float wrapf(float a) { return ekf_wrap_pi(a); }

// Scripted ANGLE-mode gate autopilot. Inputs in world frame.
static void autopilot(const DroneEnv* env, Vec3 p, Vec3 v, float yaw, const Target* g,
        float out[4]) {
    const float vmax = 3.0f, grav = BASE_GRAVITY;
    Vec3 n = g->normal;
    Vec3 to = sub3(g->pos, p);
    float along = dot3(to, n);
    Vec3 aim;
    if (along > 0.25f) aim = sub3(g->pos, scalmul3(n, clampf(0.6f * along, 0.0f, 1.2f)));
    else aim = add3(g->pos, scalmul3(n, 0.8f));
    if (along > 0.25f && along < 1.0f) aim = g->pos; // final approach: aim at centre
    Vec3 d = sub3(aim, p);
    float dn = norm3(d);
    Vec3 vdes = dn > 1e-3f ? scalmul3(d, fminf(vmax, 2.5f * dn) / dn) : (Vec3){0, 0, 0};
    Vec3 a = scalmul3(sub3(vdes, v), 3.0f);
    float ah = sqrtf(a.x * a.x + a.y * a.y), amax = grav * tanf(0.75f);
    if (ah > amax) { a.x *= amax / ah; a.y *= amax / ah; }
    a.z = clampf(a.z, -4.0f, 6.0f);

    float cy = cosf(yaw), sy = sinf(yaw);
    float af = cy * a.x + sy * a.y, al = -sy * a.x + cy * a.y;
    float pitch = atan2f(af, grav + a.z);
    float roll = -atan2f(al * cosf(pitch), grav + a.z);
    float lim = env->angle_limit_deg * ((float)M_PI / 180.0f);
    out[1] = clampf(roll / lim, -1.0f, 1.0f);
    out[2] = clampf(pitch / lim, -1.0f, 1.0f);

    const DroneProfile* prof = &env->profile;
    float t_hover = prof->mass * grav;
    float t_max = 4.0f * prof->k_thrust * prof->max_rpm * prof->max_rpm;
    if (env->ctbr.max_thrust_ratio > 0.0f && env->ctbr.max_thrust_ratio * t_hover < t_max)
        t_max = env->ctbr.max_thrust_ratio * t_hover;
    float T = prof->mass * (grav + a.z) / fmaxf(cosf(roll) * cosf(pitch), 0.5f);
    out[0] = T >= t_hover ? clampf((T - t_hover) / (t_max - t_hover), 0.0f, 1.0f)
                          : clampf(T / t_hover - 1.0f, -1.0f, 0.0f);

    float yaw_des = atan2f(d.y, d.x);
    float max_rate = env->ctbr.max_rate;
    out[3] = clampf(2.5f * wrapf(yaw_des - yaw) / max_rate, -1.0f, 1.0f);
}

typedef struct { float *obs, *act, *rew, *term; } EnvBufs;

// Build a single-track FPV race env for scenario sc (one gate track per env reset).
static void env_setup(DroneEnv* envp, const Scenario* sc, unsigned int seed, EnvBufs* bufs) {
    *envp = (DroneEnv){0};
    envp->rng = seed;
    Dict kw = {0};
    dict_set(&kw, "num_drones", N_DRONES);
    dict_set(&kw, "alpha_vel", 0);
    dict_set(&kw, "alpha_omega", 0.002);
    dict_set(&kw, "alpha_action", 0.005);
    dict_set(&kw, "dr", 0.10);
    dict_set(&kw, "oob_penalty", 0);
    dict_set(&kw, "use_rk2", 0);
    dict_set(&kw, "hover_frac", 0);
    dict_set(&kw, "race_frac", 0);
    dict_set(&kw, "sphere_frac", 0);
    dict_set(&kw, "cube_frac", 0);
    dict_set(&kw, "flag_frac", 0);
    dict_set(&kw, "room_frac", 0);
    dict_set(&kw, "fpv_race_frac", 1);
    dict_set(&kw, "hover_target_dist", 5);
    dict_set(&kw, "alpha_hover", 0.15);
    dict_set(&kw, "hover_alpha_dist", 0.67);
    dict_set(&kw, "sphere_radius", 4);
    dict_set(&kw, "hover_horizon", 1024);
    dict_set(&kw, "max_rings", 10);
    dict_set(&kw, "ring_reward", 1);
    dict_set(&kw, "race_alpha_dist", 1.0);
    dict_set(&kw, "race_horizon", 2048);
    dict_set(&kw, "drone_profile", PROFILE_WHOOP75);
    dict_set(&kw, "action_mode", ACTION_ANGLE);
    dict_set(&kw, "ctbr_max_thrust", 2.8);
    dict_set(&kw, "obs_mode", 2);
    dict_set(&kw, "obs_latency_min", 3);
    dict_set(&kw, "obs_latency_max", 5);
    dict_set(&kw, "act_latency_min", 1);
    dict_set(&kw, "act_latency_max", 2);
    dict_set(&kw, "thrust_scale_min", 0.88);
    dict_set(&kw, "thrust_scale_max", 1.07);
    dict_set(&kw, "fpv_cam_hz", 60.0);
    dict_set(&kw, "fpv_corner_noise", sc->noise);
    dict_set(&kw, "fpv_drop_prob", sc->frame_drop);
    dict_set(&kw, "fpv_det_mode", (sc->det_mode == 2 && getenv("DET_MODE")) ? atoi(getenv("DET_MODE")) : sc->det_mode);
    dict_set(&kw, "fpv_corner_drop", sc->corner_drop);
    dict_set(&kw, "fpv_fp_rate", sc->fp_rate);
    dict_set(&kw, "fpv_reflect_prob", sc->reflect);
    dict_set(&kw, "fpv_min_gate_size", sc->min_size);
    dict_set(&kw, "fpv_color_gates", sc->color);
    dict_set(&kw, "fpv_static_clutter", sc->static_clutter);
    dict_set(&kw, "fpv_fake_gates", sc->fake_gates);
    dict_set(&kw, "fpv_max_oblique_deg", getenv("OBLIQUE") ? atof(getenv("OBLIQUE")) : 90.0);
    dict_set(&kw, "fpv_color_err", sc->color_err);
    dict_set(&kw, "fpv_reflect_reject", sc->reflect_reject);
    dict_set(&kw, "fpv_horizon", 3000);

    puf_init(envp, &kw);
    float* obs_buf = bufs->obs = (float*)calloc(N_DRONES * OBS_SIZE, sizeof(float));
    float* act_buf = bufs->act = (float*)calloc(N_DRONES * 4, sizeof(float));
    float* rew_buf = bufs->rew = (float*)calloc(N_DRONES, sizeof(float));
    float* term_buf = bufs->term = (float*)calloc(N_DRONES, sizeof(float));
    for (int i = 0; i < N_DRONES; i++) {
        envp->agents[i].observations = &obs_buf[i * OBS_SIZE];
        envp->agents[i].actions = &act_buf[i * 4];
        envp->agents[i].rewards = &rew_buf[i];
        envp->agents[i].terminals = &term_buf[i];
    }
    puf_reset(envp);
    envp->log = (Log){0};
    envp->assoc_stats = (EkfAssocStats){0};

}

static void env_teardown(DroneEnv* envp, EnvBufs* bufs) {
    puf_close(envp);
    free(bufs->obs); free(bufs->act); free(bufs->rew); free(bufs->term);
}

// Autopilot actions for all drones from true state or EKF estimate.
static void autopilot_all(DroneEnv* env, float* act_buf, int ctrl_ekf) {
    for (int i = 0; i < N_DRONES; i++) {
        Drone* d = &env->drones[i];
        FpvEkf* e = &env->ekf[i];
        Vec3 p, v;
        float yaw;
        if (ctrl_ekf) {
            p = (Vec3){e->x[0], e->x[1], e->x[2]};
            v = (Vec3){e->x[3], e->x[4], e->x[5]};
            yaw = wrapf(e->rpy_cur[2] - e->x[6]);
        } else {
            float rr, pp;
            ekf_quat_to_rpy(d->state.quat, &rr, &pp, &yaw);
            p = d->state.pos;
            v = d->state.vel;
        }
        autopilot(env, p, v, yaw, d->target, &act_buf[4 * i]);
    }
}

static Result run(const Scenario* sc, int ctrl_ekf, unsigned int seed) {
    DroneEnv env;
    EnvBufs bufs;
    env_setup(&env, sc, seed, &bufs);
    float* act_buf = bufs.act;
    Result r = {0};
    int div_flag[N_DRONES] = {0};
    int last_len[N_DRONES] = {0};
    for (int t = 0; t < N_STEPS; t++) {
        autopilot_all(&env, act_buf, ctrl_ekf);
        puf_step(&env);
        for (int i = 0; i < N_DRONES; i++) {
            Drone* d = &env.drones[i];
            if (d->episode_length < last_len[i]) { // episode ended and reset
                r.episodes += 1.0;
                r.diverged += div_flag[i];
                div_flag[i] = 0;
            }
            last_len[i] = d->episode_length;
            if (d->episode_length > 30) {
                FpvEkf* e = &env.ekf[i];
                Vec3 dp = sub3((Vec3){e->x[0], e->x[1], e->x[2]}, d->state.pos);
                float err = norm3(dp);
                r.pe_sum += err;
                r.n += 1.0;
                r.n_gt30 += err > 0.30f;
                r.n_gt100 += err > 1.0f;
                if (err > 1.0f) div_flag[i] = 1;
#ifdef EKF_DEBUG
                static int dbg_state = 0, dbg_i = -1, dbg_left = 0;
                if (dbg_state == 0 && err > 0.35f && d->episode_length > 60) {
                    dbg_state = 1; dbg_i = i; dbg_left = 30;
                    printf("== drone %d crossed 25cm at step %d (ep_len %d) gate_idx target=(%.2f,%.2f,%.2f)\n",
                        i, t, d->episode_length, d->target->pos.x, d->target->pos.y, d->target->pos.z);
                }
                if (dbg_state == 1 && i == dbg_i) {
                    printf("  t=%d err=%.2f true=(%.2f,%.2f,%.2f) est=(%.2f,%.2f,%.2f) yawb=%.3f\n", t, err,
                        d->state.pos.x, d->state.pos.y, d->state.pos.z, e->x[0], e->x[1], e->x[2], e->x[6]);
                    ekf_dbg_target = e;
                    if (--dbg_left <= 0) { dbg_state = 2; ekf_dbg_target = 0; }
                }
#endif
            }
        }
    }
    TaskLog* tl = &env.log.task[TASK_FPV_RACE];
    if (tl->n > 0) {
        r.gates = tl->keys[0] / tl->n;
        r.laps = tl->keys[1] / tl->n;
        r.crashes = tl->keys[2] / tl->n;
    }
    r.a = env.assoc_stats;
    env_teardown(&env, &bufs);
    return r;
}

static Result run_tracks(const Scenario* sc, int ctrl_ekf, unsigned int seed0) {
    Result t = {0};
    for (int k = 0; k < N_TRACKS; k++) {
        Result r = run(sc, ctrl_ekf, seed0 + 7919u * (unsigned)k);
        t.pe_sum += r.pe_sum; t.n += r.n; t.n_gt30 += r.n_gt30; t.n_gt100 += r.n_gt100;
        t.episodes += r.episodes; t.diverged += r.diverged;
        t.gates += r.gates / N_TRACKS; t.laps += r.laps / N_TRACKS; t.crashes += r.crashes / N_TRACKS;
        t.bad_tracks += r.episodes > 0 && r.diverged / r.episodes > 0.10;
        t.a.pts += r.a.pts; t.a.true_pts += r.a.true_pts; t.a.assigned += r.a.assigned;
        t.a.correct += r.a.correct; t.a.wrong_gate += r.a.wrong_gate; t.a.clutter += r.a.clutter;
        t.a.ambiguous += r.a.ambiguous;
    }
    return t;
}

int main(int argc, char** argv) {
    const char* only = argc > 1 ? argv[1] : NULL;
    // Columns fuse%/wrong/clutr/ambig count points (mode 1) or whole quads (mode 2).
    // Normalized units: 1.0 = half image width (~320 px of a 640 px analog frame),
    // so noise 0.015 ~ 5 px, 0.03 ~ 10 px; min_size 0.04 ~ 13 px gate width.
    Scenario scs[] = {
        {"A labeled (current)",          0, 0.015f, 0.05f, 0.00f, 0.0f, 0.0f, 0.00f},
        {"B unlabeled, clean",           1, 0.015f, 0.05f, 0.00f, 0.0f, 0.0f, 0.04f},
        {"C +15% corner misses",         1, 0.015f, 0.05f, 0.15f, 0.0f, 0.0f, 0.04f},
        {"D +3 clutter pts/frame",       1, 0.015f, 0.05f, 0.15f, 3.0f, 0.0f, 0.04f},
        {"E +floor reflections 50%",     1, 0.015f, 0.05f, 0.15f, 3.0f, 0.5f, 0.04f},
        {"F +8px noise, 20% drops",      1, 0.025f, 0.20f, 0.15f, 3.0f, 0.5f, 0.04f},
        {"G brutal: 10px,25%,6fp,80%rf", 1, 0.030f, 0.25f, 0.25f, 6.0f, 0.8f, 0.06f},
        {"Q-B quads, clean",             2, 0.015f, 0.05f, 0.00f, 0.0f, 0.0f, 0.04f},
        {"Q-C +15% corner misses",       2, 0.015f, 0.05f, 0.15f, 0.0f, 0.0f, 0.04f},
        {"Q-D +3 clutter quads/frame",   2, 0.015f, 0.05f, 0.15f, 3.0f, 0.0f, 0.04f},
        {"Q-E +floor reflections 50%",   2, 0.015f, 0.05f, 0.15f, 3.0f, 0.5f, 0.04f},
        {"Q-F +8px noise, 20% drops",    2, 0.025f, 0.20f, 0.15f, 3.0f, 0.5f, 0.04f},
        {"Q-G brutal: 10px,25%,6fp,80%", 2, 0.030f, 0.25f, 0.25f, 6.0f, 0.8f, 0.06f},
        // Color-coded gates: unique color per gate, top bar color != bottom bar color, so a
        // reflection (upside down) is recognized 90% of the time; 5% gate-color misreads.
        {"K-E color gates +reflect 50%", 2, 0.015f, 0.05f, 0.15f, 3.0f, 0.5f, 0.04f, 1, 0.05f, 0.90f},
        {"K-F +8px noise, 20% drops",    2, 0.025f, 0.20f, 0.15f, 3.0f, 0.5f, 0.04f, 1, 0.05f, 0.90f},
        {"K-G brutal: 10px,25%,6fp,80%", 2, 0.030f, 0.25f, 0.25f, 6.0f, 0.8f, 0.06f, 1, 0.05f, 0.90f},
        {"KF1 K-F but min gate 19px",    2, 0.025f, 0.20f, 0.15f, 3.0f, 0.5f, 0.06f, 1, 0.05f, 0.90f},
        {"KF2 K-F but 5px noise",        2, 0.015f, 0.20f, 0.15f, 3.0f, 0.5f, 0.04f, 1, 0.05f, 0.90f},
        {"KF3 K-F but 5% drops",         2, 0.025f, 0.05f, 0.15f, 3.0f, 0.5f, 0.04f, 1, 0.05f, 0.90f},
        {"KF4 K-F, no reflect/clutter",  2, 0.025f, 0.20f, 0.15f, 0.0f, 0.0f, 0.04f, 1, 0.05f, 0.90f},
        {"L0 color quads, nothing else", 2, 0.015f, 0.05f, 0.00f, 0.0f, 0.0f, 0.00f, 1, 0.00f, 0.90f},
        {"L1 +min size 13px",            2, 0.015f, 0.05f, 0.00f, 0.0f, 0.0f, 0.04f, 1, 0.00f, 0.90f},
        {"L2 +15% corner misses",        2, 0.015f, 0.05f, 0.15f, 0.0f, 0.0f, 0.04f, 1, 0.00f, 0.90f},
        {"L3 +3 clutter (20% colored)",  2, 0.015f, 0.05f, 0.15f, 3.0f, 0.0f, 0.04f, 1, 0.00f, 0.90f},
        {"L4 +reflect 50% (90% rej)",    2, 0.015f, 0.05f, 0.15f, 3.0f, 0.5f, 0.04f, 1, 0.00f, 0.90f},
        {"L5 +5% color misreads (=K-E)", 2, 0.015f, 0.05f, 0.15f, 3.0f, 0.5f, 0.04f, 1, 0.05f, 0.90f},
        // Robustness suite (no color coding): static clutter fixed in the room, adversarial
        // gate-sized fake gates, random clutter, reflections, and all of it together.
        {"R1 static clutter x8",         2, 0.015f, 0.05f, 0.15f, 0.0f, 0.0f, 0.04f, 0, 0, 0, 8, 0},
        {"R2 static x8 + 2 fake gates",  2, 0.015f, 0.05f, 0.15f, 0.0f, 0.0f, 0.04f, 0, 0, 0, 8, 2},
        {"R3 random clutter 3/frame",    2, 0.015f, 0.05f, 0.15f, 3.0f, 0.0f, 0.04f, 0, 0, 0, 0, 0},
        {"R4 reflections 50%",           2, 0.015f, 0.05f, 0.15f, 0.0f, 0.5f, 0.04f, 0, 0, 0, 0, 0},
        {"R5 all + 8px, 20% drops",      2, 0.025f, 0.20f, 0.15f, 3.0f, 0.5f, 0.04f, 0, 0, 0, 8, 2},
        {"K-X brutal, 70% rej, 10% err", 2, 0.030f, 0.25f, 0.25f, 6.0f, 0.8f, 0.06f, 1, 0.10f, 0.70f},
    };
    int ns = (int)(sizeof(scs) / sizeof(scs[0]));
    printf("%-30s %-5s | %6s %5s %5s %5s %5s | %5s %5s %5s | %5s %5s %5s %5s\n",
        "scenario", "ctrl", "posErr", ">30cm", ">1m", "div%", "badTr", "gates", "lap%", "crash",
        "fuse%", "wrong", "clutr", "ambig");
    for (int s = 0; s < ns; s++) {
        if (only && strncmp(scs[s].name, only, strlen(only)) != 0) continue;
        for (int c = 0; c < 2; c++) {
            if (getenv("TRUTH_ONLY") && c == 1) continue;
            Result r = run_tracks(&scs[s], c, 1234u);
            double tp = r.a.true_pts > 0 ? r.a.true_pts : 1.0;
            double as = r.a.assigned > 0 ? r.a.assigned : 1.0;
            printf("%-30s %-5s | %5.1fcm %4.1f%% %4.1f%% %4.1f%% %2.0f/%d | %5.2f %4.0f%% %4.0f%% | %4.0f%% %4.1f%% %4.1f%% %4.1f%%\n",
                scs[s].name, c ? "ekf" : "truth",
                100.0 * r.pe_sum / (r.n > 0 ? r.n : 1), 100.0 * r.n_gt30 / (r.n > 0 ? r.n : 1),
                100.0 * r.n_gt100 / (r.n > 0 ? r.n : 1),
                100.0 * r.diverged / (r.episodes > 0 ? r.episodes : 1), r.bad_tracks, N_TRACKS,
                r.gates, 100.0 * r.laps, 100.0 * r.crashes,
                scs[s].det_mode ? 100.0 * r.a.correct / tp : 0.0,
                scs[s].det_mode ? 100.0 * r.a.wrong_gate / as : 0.0,
                scs[s].det_mode ? 100.0 * r.a.clutter / as : 0.0,
                scs[s].det_mode ? 100.0 * r.a.ambiguous / (r.a.pts > 0 ? r.a.pts : 1) : 0.0);
            fflush(stdout);
        }
    }
    return 0;
}
