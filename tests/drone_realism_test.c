// Checks for the drone env's CTBR rate loop and sensing delays. From the repo root:
//
//   macOS: clang -O1 -w -DPLATFORM_DESKTOP -I. -Isrc -Ivendor -Iocean/drone \
//            -Iraylib-5.5_macos/include tests/drone_realism_test.c raylib-5.5_macos/lib/libraylib.a \
//            -framework Cocoa -framework IOKit -framework CoreVideo -framework OpenGL -lm \
//            -o drone_realism_test
//   Linux: same with raylib-5.5_linux_amd64 and -lGL -lm -lpthread -ldl
//
//   ./drone_realism_test     (exit 0 = all checks pass)
//
// 1. Rate step response per profile: 90% rise time, overshoot, and 2 s hover drift with
//    zero action (thrust 0 must be hover for the nominal airframe).
// 2. Observation delay L: observations equal the undelayed run's, shifted by exactly L.
// 3. Action delay L: equals the undelayed run fed the action script L steps later.

#include "drone.h"

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { failures++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static void step_response(int prof_id, int axis, float max_t90_ms, float max_overshoot) {
    const DroneProfile* prof = &DRONE_PROFILES[prof_id];
    Target tgt = {0};
    Drone d = {0};
    d.target = &tgt;
    unsigned int rng = 1;
    init_drone(&d, &rng, 0.0f, prof);
    Physics ph;
    physics_init(&ph, 1, INTEGRATOR_RK4);
    physics_set_drone(&ph, 0, &d.params, &d.state);
    CtbrStatev* c = ctbr_alloc(1);
    ctbr_reset_drone(c, 0, (Vec3){0, 0, 0});
    CtbrConfig cfg = {prof->mass, prof->ixx, prof->iyy, prof->izz, prof->arm_len, prof->k_thrust,
        prof->k_drag, prof->max_rpm, 10.0f, CTBR_DEFAULT_KP[prof_id], 0.0f,
        CTBR_DEFAULT_KD[prof_id], 1.0f, 0.05f};

    float ref = 0.5f * cfg.max_rate, t90 = -1.0f, peak = 0.0f, a[4];
    for (int t = 0; t < 40; t++) {
        a[0] = a[1] = a[2] = a[3] = 0.0f;
        a[1 + axis] = 0.5f;
        physics_step_ctbr(&ph, a, c, &cfg);
        State s = physics_get_state(&ph, 0);
        float w = axis == 0 ? s.omega.x : (axis == 1 ? s.omega.y : s.omega.z);
        if (t90 < 0.0f && w >= 0.9f * ref) t90 = (t + 1) * ACTION_DT * 1000.0f;
        if (w > peak) peak = w;
    }
    float overshoot = peak / ref - 1.0f;

    init_drone(&d, &rng, 0.0f, prof);
    physics_set_drone(&ph, 0, &d.params, &d.state);
    ctbr_reset_drone(c, 0, (Vec3){0, 0, 0});
    for (int t = 0; t < 200; t++) {
        a[0] = a[1] = a[2] = a[3] = 0.0f;
        physics_step_ctbr(&ph, a, c, &cfg);
    }
    float dz = physics_get_state(&ph, 0).pos.z;

    printf("profile=%d axis=%d  t90=%4.0f ms  overshoot=%5.1f%%  hover 2 s dz=%+.3f m\n",
        prof_id, axis, t90, 100.0f * overshoot, dz);
    CHECK(t90 > 0.0f && t90 <= max_t90_ms, "profile %d axis %d rise time %.0f ms", prof_id, axis, t90);
    CHECK(overshoot <= max_overshoot, "profile %d axis %d overshoot %.2f", prof_id, axis, overshoot);
    CHECK(fabsf(dz) < 0.05f, "profile %d hover drift %.3f m", prof_id, dz);
    free(c);
    physics_close(&ph);
}

#define T 60
static float obs_log[2][T][OBS_SIZE];
static float pos_log[2][T][3];

// One drone, hover task, deterministic action script delayed by `shift` steps
// (neutral command before it starts).
static void run(int obs_lat, int act_lat, int mode, int slot, int shift) {
    Dict kw = {0};
    const char* keys[] = {"num_drones", "alpha_vel", "alpha_omega", "alpha_action", "dr",
        "oob_penalty", "use_rk2", "hover_frac", "race_frac", "sphere_frac", "cube_frac",
        "flag_frac", "hover_target_dist", "alpha_hover", "hover_alpha_dist", "sphere_radius",
        "hover_horizon", "max_rings", "ring_reward", "race_alpha_dist", "race_horizon"};
    float vals[] = {1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 5, 0.1f, 0.5f, 4, 1024, 10, 1, 0.9f, 2048};
    for (int i = 0; i < (int)(sizeof(vals) / sizeof(vals[0])); i++) dict_set(&kw, keys[i], vals[i]);
    dict_set(&kw, "action_mode", mode);
    dict_set(&kw, "drone_profile", PROFILE_WHOOP75);
    dict_set(&kw, "obs_latency_min", obs_lat);
    dict_set(&kw, "obs_latency_max", obs_lat);
    dict_set(&kw, "act_latency_min", act_lat);
    dict_set(&kw, "act_latency_max", act_lat);

    Env env = {0};
    env.rng = 7;
    puf_init(&env, &kw);
    float obs[OBS_SIZE], act[4], rew, term;
    env.agents[0].observations = obs;
    env.agents[0].actions = act;
    env.agents[0].rewards = &rew;
    env.agents[0].terminals = &term;
    puf_reset(&env);
    for (int t = 0; t < T; t++) {
        int u = t - shift;
        act[0] = 0.3f * sinf(0.2f * u);
        act[1] = 0.5f * (u % 10 < 5);
        act[2] = -0.2f;
        act[3] = 0.1f * cosf(0.3f * u);
        float scale = mode == ACTION_MOTOR ? 0.05f : 1.0f;
        for (int k = 0; k < 4; k++) act[k] = u < 0 ? 0.0f : scale * act[k];
        puf_step(&env);
        memcpy(obs_log[slot][t], obs, sizeof(obs));
        pos_log[slot][t][0] = env.drones[0].state.pos.x;
        pos_log[slot][t][1] = env.drones[0].state.pos.y;
        pos_log[slot][t][2] = env.drones[0].state.pos.z;
        CHECK(term == 0.0f, "episode terminated at step %d (mode %d)", t, mode);
    }
    puf_close(&env);
}

// One whoop in the room task with extra config keys; returns the env (caller closes).
static Env* make_env(const char** keys, const float* vals, int n, float* obs, float* act,
                     float* rew, float* term) {
    Dict kw = {0};
    const char* base_keys[] = {"num_drones", "alpha_vel", "alpha_omega", "alpha_action", "dr",
        "oob_penalty", "use_rk2", "hover_frac", "race_frac", "sphere_frac", "cube_frac",
        "flag_frac", "hover_target_dist", "alpha_hover", "hover_alpha_dist", "sphere_radius",
        "hover_horizon", "max_rings", "ring_reward", "race_alpha_dist", "race_horizon"};
    float base_vals[] = {1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 5, 0.1f, 0.5f, 4, 1024, 10, 1, 0.9f, 2048};
    for (int i = 0; i < 21; i++) dict_set(&kw, base_keys[i], base_vals[i]);
    dict_set(&kw, "action_mode", ACTION_CTBR);
    dict_set(&kw, "drone_profile", PROFILE_WHOOP75);
    for (int i = 0; i < n; i++) dict_set(&kw, keys[i], vals[i]);
    Env* env = (Env*)calloc(1, sizeof(Env));
    env->rng = 3;
    puf_init(env, &kw);
    env->agents[0].observations = obs;
    env->agents[0].actions = act;
    env->agents[0].rewards = rew;
    env->agents[0].terminals = term;
    puf_reset(env);
    return env;
}

// Vertical acceleration from rest over 0.1 s with action a0 (zero rates).
static float climb_accel(const char** keys, const float* vals, int n, float a0) {
    float obs[OBS_SIZE], act[4], rew, term;
    Env* env = make_env(keys, vals, n, obs, act, &rew, &term);
    Drone* d = &env->drones[0];
    d->state.vel = (Vec3){0, 0, 0};
    d->state.omega = (Vec3){0, 0, 0};
    d->state.quat = (Quat){1, 0, 0, 0};
    float hover = rpm_hover(&d->params);
    for (int k = 0; k < 4; k++) d->state.rpms[k] = hover;
    physics_set_drone((Physics*)env->physics, 0, &d->params, &d->state);
    float v0 = 0.0f;
    int steps = 10;
    for (int t = 0; t < steps; t++) {
        act[0] = a0; act[1] = act[2] = act[3] = 0.0f;
        puf_step(env);
    }
    float a = (env->drones[0].state.vel.z - v0) / (steps * ACTION_DT);
    puf_close(env);
    free(env);
    return a;
}

static void dr_checks(void) {
    // Thrust cap: action +1 = 2 g collective -> 1 g net upward, the uncapped whoop ~2.8 g.
    // Motor lag (30 ms) and drag cut both by the same factor over the first 0.1 s.
    const char* kc[] = {"ctbr_max_thrust"};
    float vc[] = {2.0f};
    float a_cap = climb_accel(kc, vc, 1, 1.0f);
    float a_free = climb_accel(NULL, NULL, 0, 1.0f);
    printf("full thrust climb: capped at 2 g -> %.1f m/s^2, uncapped -> %.1f m/s^2\n", a_cap, a_free);
    float ratio = (a_free / 9.81f) / (a_cap / 9.81f);   // expect (3.8 - 1) / (2 - 1) = 2.8
    printf("  uncapped/capped net accel ratio %.2f (expected ~2.8)\n", ratio);
    CHECK(a_cap > 5.0f && a_cap < 10.5f, "capped climb accel %.2f", a_cap);
    CHECK(ratio > 2.5f && ratio < 3.1f, "uncapped/capped accel ratio %.2f", ratio);

    // Constant external force: hover action plus up to 0.5 g of extra force.
    const char* kf[] = {"ext_force_dr"};
    float vf_[] = {0.5f};
    float a_f = climb_accel(kf, vf_, 1, 0.0f);
    float a_0 = climb_accel(NULL, NULL, 0, 0.0f);
    printf("hover action: with external force %.2f m/s^2, without %.2f m/s^2\n", a_f, a_0);
    CHECK(fabsf(a_0) < 0.5f, "hover action drifts %.2f m/s^2", a_0);
    CHECK(fabsf(a_f - a_0) > 0.05f && fabsf(a_f) < 0.5f * 9.81f + 0.5f, "external force accel %.2f", a_f);

    // Battery-sag drift: k_thrust follows k0 * (1 + rate * episode_length).
    float obs[OBS_SIZE], act[4], rew, term;
    const char* kd_[] = {"thrust_drift"};
    float vd[] = {0.3f};
    Env* env = make_env(kd_, vd, 1, obs, act, &rew, &term);
    for (int t = 0; t < 100; t++) {
        act[0] = act[1] = act[2] = act[3] = 0.0f;
        puf_step(env);
    }
    float k_now = ((Physics*)env->physics)->params[0].k_thrust[0];
    float k_expect = env->k_thrust0[0] * (1.0f + env->thrust_drift_rate[0] * 99.0f);
    printf("thrust drift: k_thrust %.4g, expected %.4g (rate %.2e per step)\n", k_now, k_expect,
           env->thrust_drift_rate[0]);
    CHECK(fabsf(k_now - k_expect) < 1e-3f * k_expect && env->thrust_drift_rate[0] != 0.0f,
          "thrust drift k %.4g vs %.4g", k_now, k_expect);
    // The rate must stay within [-drift, 0.3 drift] over the episode horizon (2000 steps),
    // and k_thrust must actually have moved away from its start value.
    float per_episode = env->thrust_drift_rate[0] * 2000.0f;
    CHECK(per_episode >= -0.3f - 1e-6f && per_episode <= 0.09f + 1e-6f,
          "drift per episode %.3f outside [-0.3, 0.09]", per_episode);
    CHECK(fabsf(k_now / env->k_thrust0[0] - 1.0f) > 1e-5f, "k_thrust did not change");
    puf_close(env);
    free(env);

    // Observation freezes: a dropout starts with probability 0.3 per step and lasts 1-4
    // steps; the policy sees the same observation during it and new values in between.
    const char* kz[] = {"obs_freeze_prob", "obs_freeze_max"};
    float vz[] = {0.3f, 4.0f};
    env = make_env(kz, vz, 2, obs, act, &rew, &term);
    float prev[OBS_SIZE];
    memcpy(prev, obs, sizeof(prev));
    int same = 0, changed = 0;
    for (int t = 0; t < 200; t++) {
        act[0] = 0.2f * sinf(0.1f * t); act[1] = act[2] = act[3] = 0.0f;
        puf_step(env);
        if (term != 0.0f) break;
        if (memcmp(prev, obs, sizeof(prev)) == 0) same++; else changed++;
        memcpy(prev, obs, sizeof(prev));
    }
    printf("obs freeze: %d frozen steps, %d updates\n", same, changed);
    CHECK(same > 50 && changed > 20, "freeze counts same=%d changed=%d", same, changed);
    puf_close(env);
    free(env);
}

int main(void) {
    dr_checks();
    for (int axis = 0; axis < 3; axis++) step_response(PROFILE_WHOOP75, axis, 90.0f, 0.10f);
    for (int axis = 0; axis < 3; axis++) step_response(PROFILE_CRAZYFLIE, axis, 300.0f, 0.10f);

    for (int mode = 0; mode < 2; mode++) {
        for (int L = 1; L <= 3; L++) {
            run(0, 0, mode, 0, 0);
            run(L, 0, mode, 1, 0);
            float m = 0.0f;
            for (int t = L; t < T; t++)
                for (int k = 0; k < OBS_SIZE; k++)
                    m = fmaxf(m, fabsf(obs_log[1][t][k] - obs_log[0][t - L][k]));
            printf("mode=%d obs_latency=%d  max |obs_delayed[t] - obs[t-%d]| = %g\n", mode, L, L, m);
            CHECK(m == 0.0f, "obs latency %d mode %d mismatch %g", L, mode, m);

            run(0, 0, mode, 0, L);
            run(0, L, mode, 1, 0);
            m = 0.0f;
            for (int t = 0; t < T; t++)
                for (int k = 0; k < 3; k++)
                    m = fmaxf(m, fabsf(pos_log[1][t][k] - pos_log[0][t][k]));
            printf("mode=%d act_latency=%d  max |pos_delayed - pos_shifted_script| = %g m\n", mode, L, m);
            CHECK(m == 0.0f, "act latency %d mode %d mismatch %g", L, mode, m);
        }
    }

    printf(failures ? "%d check(s) FAILED\n" : "all checks passed\n", failures);
    return failures ? 1 : 0;
}
