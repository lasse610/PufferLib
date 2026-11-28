#include "drone.h"

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { failures++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static void test_angle_mode(void) {
    const DroneProfile* prof = &DRONE_PROFILES[PROFILE_WHOOP75];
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
        prof->k_drag, prof->max_rpm, 10.0f, CTBR_DEFAULT_KP[PROFILE_WHOOP75], 0.0f,
        CTBR_DEFAULT_KD[PROFILE_WHOOP75], 1.0f, 0.05f, 0.0f, 1.0f};

    float lim = 50.0f * ((float)M_PI / 180.0f);
    // Command positive pitch (+a[2]): nose down -> accelerate along +x
    float a[4] = {0.1f, 0.0f, 0.5f, 0.0f};
    for (int t = 0; t < 50; t++)
        physics_step_angle(&ph, a, c, &cfg, lim, 6.0f);
    State s = physics_get_state(&ph, 0);
    printf("ANGLE pitch+0.5: vx=%.2f vy=%.2f vz=%.2f\n", s.vel.x, s.vel.y, s.vel.z);
    CHECK(s.vel.x > 1.0f && fabsf(s.vel.y) < 0.1f, "pitch+0.5 should fly +x (got vx=%.2f vy=%.2f)", s.vel.x, s.vel.y);

    // Command positive roll (+a[1]): roll right -> accelerate along -y (FLU: +y is left)
    init_drone(&d, &rng, 0.0f, prof);
    physics_set_drone(&ph, 0, &d.params, &d.state);
    ctbr_reset_drone(c, 0, (Vec3){0, 0, 0});
    float ar[4] = {0.1f, 0.5f, 0.0f, 0.0f};
    for (int t = 0; t < 50; t++)
        physics_step_angle(&ph, ar, c, &cfg, lim, 6.0f);
    s = physics_get_state(&ph, 0);
    printf("ANGLE roll+0.5:  vx=%.2f vy=%.2f vz=%.2f\n", s.vel.x, s.vel.y, s.vel.z);
    CHECK(s.vel.y < -1.0f && fabsf(s.vel.x) < 0.1f, "roll+0.5 should fly -y (got vx=%.2f vy=%.2f)", s.vel.x, s.vel.y);

    free(c);
    physics_close(&ph);
}

static void test_fpv_projection(void) {
    Drone d = {0};
    d.state.pos = (Vec3){0, 0, 1.0f};
    d.state.quat = (Quat){1, 0, 0, 0};
    Target g = {0};
    g.pos = (Vec3){2.0f, 0.0f, 1.0f};
    g.normal = (Vec3){1.0f, 0.0f, 0.0f};
    g.radius = 0.35f;

    unsigned int rng = 42;
    float uv[8];
    int vis = fpv_project_gate(&d, &g, 0.0f, 0.0f, 0.0f, &rng, uv);
    printf("Front gate vis=%d TL=(%.2f,%.2f) TR=(%.2f,%.2f) BR=(%.2f,%.2f) BL=(%.2f,%.2f)\n",
        vis, uv[0], uv[1], uv[2], uv[3], uv[4], uv[5], uv[6], uv[7]);
    CHECK(vis == 1, "front gate should be visible");
    CHECK(uv[0] < 0.0f && uv[2] > 0.0f, "TL.u < 0 < TR.u");
    CHECK(uv[1] < 0.0f && uv[7] > 0.0f, "TL.v < 0 < BL.v");

    // Gate behind camera must produce vis=0 and all zeros
    g.pos = (Vec3){-2.0f, 0.0f, 1.0f};
    vis = fpv_project_gate(&d, &g, 0.35f, 0.015f, 0.0f, &rng, uv);
    float sum = 0.0f;
    for (int k = 0; k < 8; k++) sum += fabsf(uv[k]);
    CHECK(vis == 0 && sum == 0.0f, "behind gate must be invisible and zeroed");
}

static void test_fpv_env_smoke(void) {
    DroneEnv env = {0};
    env.rng = 7;
    Dict kw = {0};
    dict_set(&kw, "num_drones", 64);
    dict_set(&kw, "alpha_vel", 0);
    dict_set(&kw, "alpha_omega", 0.002);
    dict_set(&kw, "alpha_action", 0.005);
    dict_set(&kw, "dr", 0.1);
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
    dict_set(&kw, "obs_mode", 1);
    dict_set(&kw, "obs_latency_min", 3);
    dict_set(&kw, "obs_latency_max", 5);
    dict_set(&kw, "act_latency_min", 1);
    dict_set(&kw, "act_latency_max", 2);
    dict_set(&kw, "fpv_drop_prob", 0.05);
    dict_set(&kw, "fpv_cam_hz", 60.0);

    puf_init(&env, &kw);
    float* obs_buf = (float*)calloc(64 * OBS_SIZE, sizeof(float));
    float* act_buf = (float*)calloc(64 * 4, sizeof(float));
    float* rew_buf = (float*)calloc(64, sizeof(float));
    float* term_buf = (float*)calloc(64, sizeof(float));
    for (int i = 0; i < 64; i++) {
        env.agents[i].observations = &obs_buf[i * OBS_SIZE];
        env.agents[i].actions = &act_buf[i * 4];
        env.agents[i].rewards = &rew_buf[i];
        env.agents[i].terminals = &term_buf[i];
    }
    puf_reset(&env);
    int vis0 = 0;
    for (int i = 0; i < 64; i++)
        if (env.agents[i].observations[8] > 0.5f) vis0++;
    printf("Spawn gate visibility: %d / 64\n", vis0);
    CHECK(vis0 >= 50, "most spawns should see gate 0 (got %d/64)", vis0);

    for (int t = 0; t < 200; t++) {
        for (int i = 0; i < 64; i++) {
            act_buf[4 * i + 0] = 0.05f;
            act_buf[4 * i + 1] = 0.0f;
            act_buf[4 * i + 2] = 0.25f;
            act_buf[4 * i + 3] = 0.0f;
        }
        puf_step(&env);
        for (int i = 0; i < 64 * OBS_SIZE; i++)
            CHECK(isfinite(obs_buf[i]), "non-finite obs at step %d idx %d", t, i);
    }
    // Check fresh prev_action on a live drone
    int checked = 0;
    for (int i = 0; i < 64; i++) {
        if (env.drones[i].episode_length > 1) {
            CHECK(fabsf(env.agents[i].observations[16] - 0.25f) < 1e-5f,
                "prev_action[2] mismatch: %.4f", env.agents[i].observations[16]);
            checked = 1;
            break;
        }
    }
    CHECK(checked, "should have checked at least one live drone");
    puf_close(&env);
    free(obs_buf); free(act_buf); free(rew_buf); free(term_buf);
}

static void test_ekf_closed_loop(void) {
    DroneEnv env = {0};
    env.rng = 11;
    Dict kw = {0};
    dict_set(&kw, "num_drones", 64);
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
    dict_set(&kw, "fpv_corner_noise", 0.015);
    dict_set(&kw, "fpv_drop_prob", 0.05);
    dict_set(&kw, "fpv_cam_hz", 60.0);
    dict_set(&kw, "thrust_scale_min", 0.88);
    dict_set(&kw, "thrust_scale_max", 1.07);

    puf_init(&env, &kw);
    float* obs_buf = (float*)calloc(64 * OBS_SIZE, sizeof(float));
    float* act_buf = (float*)calloc(64 * 4, sizeof(float));
    float* rew_buf = (float*)calloc(64, sizeof(float));
    float* term_buf = (float*)calloc(64, sizeof(float));
    for (int i = 0; i < 64; i++) {
        env.agents[i].observations = &obs_buf[i * OBS_SIZE];
        env.agents[i].actions = &act_buf[i * 4];
        env.agents[i].rewards = &rew_buf[i];
        env.agents[i].terminals = &term_buf[i];
    }
    puf_reset(&env);
    double pe_sum = 0.0, ve_sum = 0.0;
    int n_samples = 0;
    for (int t = 0; t < 120; t++) {
        for (int i = 0; i < 64; i++) {
            act_buf[4 * i + 0] = 0.04f;
            act_buf[4 * i + 1] = 0.0f;
            act_buf[4 * i + 2] = 0.18f;
            act_buf[4 * i + 3] = 0.0f;
        }
        puf_step(&env);
        for (int i = 0; i < 64 * OBS_SIZE; i++)
            CHECK(isfinite(obs_buf[i]), "EKF non-finite obs at step %d idx %d", t, i);
        if (t >= 30) {
            for (int i = 0; i < 64; i++) {
                if (env.drones[i].episode_length > 30) {
                    Vec3 dp = sub3(env.ekf[i].pos, env.drones[i].state.pos);
                    Vec3 dv = sub3(env.ekf[i].vel, env.drones[i].state.vel);
                    pe_sum += norm3(dp);
                    ve_sum += norm3(dv);
                    n_samples++;
                }
            }
        }
    }
    double pe = n_samples > 0 ? pe_sum / n_samples : 99.0;
    double ve = n_samples > 0 ? ve_sum / n_samples : 99.0;
    printf("EKF closed-loop (%d samples): mean pos err = %.1f cm, mean vel err = %.2f m/s\n",
        n_samples, pe * 100.0, ve);
    CHECK(n_samples > 100 && pe < 0.25 && ve < 1.0,
        "EKF error too high: pos=%.2fm vel=%.2fm/s (n=%d)", pe, ve, n_samples);
    puf_close(&env);
    free(obs_buf); free(act_buf); free(rew_buf); free(term_buf);
}

static void test_esekf_jacobians(void) {
    Vec3 pos = {0.5f, -0.4f, 1.1f};
    Quat q = ekf_rpy_to_quat(0.35f, -0.28f, 0.72f);
    float m[3] = {0.03f, -0.04f, 0.02f};
    float p_nom = 20.0f * ((float)M_PI / 180.0f);
    float sp = sinf(p_nom), cp = cosf(p_nom);
    Vec3 pt = {2.3f, 0.8f, 1.45f};

    float u0, v0, h[2][EKF_DIM];
    int ok = ekf_cam_model_analytic(pos, q, m, sp, cp, pt, &u0, &v0, h);
    CHECK(ok == 1, "jacobian test point should project in front");

    const float eps = 1e-4f;
    float max_err = 0.0f;
    int idxs[9] = {0, 1, 2, 6, 7, 8, 11, 12, 13};
    for (int t = 0; t < 9; t++) {
        int j = idxs[t];
        float up, vp, um, vm;
        Vec3 pp = pos, pm = pos;
        Quat qp = q, qm = q;
        float mp[3] = {m[0], m[1], m[2]}, mm[3] = {m[0], m[1], m[2]};
        if (j < 3) {
            float* a = &pp.x; a[j] += eps;
            float* b = &pm.x; b[j] -= eps;
        } else if (j < 9) {
            float d[3] = {0, 0, 0}; d[j - 6] = eps;
            qp = ekf_quat_norm(quat_mul(q, ekf_quat_exp(d[0], d[1], d[2])));
            qm = ekf_quat_norm(quat_mul(q, ekf_quat_exp(-d[0], -d[1], -d[2])));
        } else {
            mp[j - 11] += eps; mm[j - 11] -= eps;
        }
        ekf_cam_model_analytic(pp, qp, mp, sp, cp, pt, &up, &vp, NULL);
        ekf_cam_model_analytic(pm, qm, mm, sp, cp, pt, &um, &vm, NULL);
        float num_u = (up - um) / (2.0f * eps);
        float num_v = (vp - vm) / (2.0f * eps);
        float eu = fabsf(num_u - h[0][j]), ev = fabsf(num_v - h[1][j]);
        if (eu > max_err) max_err = eu;
        if (ev > max_err) max_err = ev;
        CHECK(eu < 2e-3f && ev < 2e-3f, "Jacobian mismatch col %d: u(%.5f vs %.5f) v(%.5f vs %.5f)",
            j, h[0][j], num_u, h[1][j], num_v);
    }
    printf("ES-EKF analytic Jacobian max error vs finite-diff (9 cols): %.2e\n", max_err);
}

int main(void) {
    test_angle_mode();
    test_fpv_projection();
    test_esekf_jacobians();
    test_fpv_env_smoke();
    test_ekf_closed_loop();
    printf("%s (%d failures)\n", failures == 0 ? "ALL PASSED" : "FAILED", failures);
    return failures != 0;
}
