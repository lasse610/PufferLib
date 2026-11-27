// Deterministic evaluation of a trained FPV-race checkpoint against the C environment.
//
// Same config path as training (config/default.ini + config/drone.ini + CLI overrides), the
// policy's mean action (no exploration noise), fresh held-out tracks (seeds the trainer
// never used), and per-episode accounting the training log does not give:
//   gates / laps per episode, how each episode ended (floor, ceiling, wall, gate frame,
//   timeout), speed, and EKF position error (mean, and episodes that ever exceed 0.5 m).
//
// Build (repo root, Linux):
//   gcc -O2 -w -DPLATFORM_DESKTOP -I. -Isrc -Ivendor -Iocean/drone \
//       -Iraylib-5.5_linux_amd64/include tests/drone_fpv_eval.c \
//       raylib-5.5_linux_amd64/lib/libraylib.a -lGL -lm -lpthread -ldl -o drone_fpv_eval
// Usage:
//   ./drone_fpv_eval <checkpoint.bin> [--tracks=N] [--drones=N] [--steps=N] [--seed=N]
//                    [--env.key=value ...]   (pass the SAME --env.* overrides as training)
#include "drone.h"
#include "puffercpu.c"

static int al8(int n) { return (n + 7) & ~7; }
// Float count of a continuous-action PufferNet checkpoint (see puffercpu.c layout).
static int net_floats(int obs, int hidden, int layers, int nact) {
    int n = al8(hidden * obs);
    n = al8(n + (nact + 1) * hidden);
    n = al8(n + nact);
    for (int l = 0; l < layers; l++) n = al8(n + 3 * hidden * hidden);
    return n;
}

enum { END_FLOOR, END_CEIL, END_WALL, END_GATE, END_TIMEOUT, END_N };
static const char* END_NAME[END_N] = {"floor", "ceiling", "wall", "gate frame / backwards", "timeout"};

typedef struct {
    double eps, gates, laps1, laps2, laps3, speed, end[END_N];
    double err_sum, err_n, eps_err50;
    double gates_hist[40];
    double end_err[END_N];      // EKF position error at the last pre-end step, per end type
    double zero_len, zero_n;    // episodes that never passed a gate: mean length
    double first_gate_t, first_gate_n; // time to first gate
    double later_pass, later_crash;    // gates passed / crashes after the first gate
    double first_crash;                // crashes before the first gate
    double err_t[8], err_tn[8];        // EKF error by time since spawn (0-10-20-40-80-160-320-640+ ticks)
    double ang_t[8];                   // EKF attitude (roll/pitch) error by time since spawn, deg
    double gmap0_t[8], gmap1_t[8], mnt_t[8][3], mnt0_t[8][3], age_err[6], age_n[6], age_rate[6], tk_app[41], tk_mod[41], tk_shrpm[41], tk_fratio[41], fr_bin[6], fr_bin_n[6], fr_abs, fr_n, tk_dz[41], tk_fused[41], tk_pz[41], tk_pv[41], tk_n[41], tk_dvz[41], tk_vz[41], tk_cmd0[41], tk_thr[41], tk_strue[41], tk_az[41], tk_rpm[41];
    double zerr_t[8], hxy_t[8], verr_t[8], vz_t[8], thr_t[8], yaw_t[8]; // more per-time-bin detail
    // Snapshot when the EKF error first crosses 50 cm in an episode
    double x_roll, x_pitch, x_rollbig, x_pitchbig, h_rollbig, h_pitchbig, x_n, x_blind, x_blind15, x_speed, x_omega, x_tilt, x_verr, x_gatedist, x_len, x_thr;
    double h_n, h_blind, h_speed, h_omega, h_tilt, h_verr;  // healthy reference (err < 15 cm)
} Stats;
static int tbin(int len) { int b = 0, edge = 10; while (b < 7 && len >= edge) { b++; edge *= 2; } return b; }

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s ckpt.bin [--tracks=N] [--env.k=v ...]\n", argv[0]); return 1; }
    const char* ckpt = argv[1];
    int tracks = 32, drones = 32, steps = -1;
    unsigned int seed0 = 900001u; // held-out: training seeds the env rng from small integers
    char* ini_argv[256];
    int ini_argc = 0;
    for (int i = 2; i < argc && ini_argc < 256; i++) {
        if (!strncmp(argv[i], "--tracks=", 9)) tracks = atoi(argv[i] + 9);
        else if (!strncmp(argv[i], "--drones=", 9)) drones = atoi(argv[i] + 9);
        else if (!strncmp(argv[i], "--steps=", 8)) steps = atoi(argv[i] + 8);
        else if (!strncmp(argv[i], "--seed=", 7)) seed0 = (unsigned)atoi(argv[i] + 7);
        else ini_argv[ini_argc++] = argv[i];
    }
    Ini ini = {0};
    puf_ini_load_env(&ini, "drone", ini_argc, ini_argv);
    int hidden = (int)puf_ini_get(&ini, "policy", "hidden_size");
    int layers = (int)puf_ini_get(&ini, "policy", "num_layers");
    Weights* w = load_weights(ckpt);
    if (!w) { fprintf(stderr, "cannot read %s\n", ckpt); return 1; }
    int act_sizes[] = ACT_SIZES;
    int need = net_floats(OBS_SIZE, hidden, layers, NUM_ATNS);
    int have = w->size - 7;
    if (!(need - have <= 7 && have <= need)) {
        fprintf(stderr, "checkpoint size %d floats does not match net (need %d, hidden %d layers %d)\n",
            have, need, hidden, layers);
        return 1;
    }
    Dict* env_sec = puf_ini_section(&ini, "env", 0);
    dict_set(env_sec, "num_drones", drones);

    Stats S;
    memset(&S, 0, sizeof(S));
    for (int tr = 0; tr < tracks; tr++) {
        DroneEnv env = {0};
        env.rng = seed0 + 7919u * (unsigned)tr;
        puf_init(&env, env_sec);
        int n = env.num_agents;
        float* obs = calloc((size_t)n * OBS_SIZE, sizeof(float));
        float* act = calloc((size_t)n * NUM_ATNS, sizeof(float));
        float* rew = calloc(n, sizeof(float));
        float* term = calloc(n, sizeof(float));
        for (int i = 0; i < n; i++) {
            env.agents[i].observations = obs + i * OBS_SIZE;
            env.agents[i].actions = act + i * NUM_ATNS;
            env.agents[i].rewards = rew + i;
            env.agents[i].terminals = term + i;
        }
        puf_reset(&env);
        w->idx = 0;
        PufferNet* net = make_puffernet(w, n, OBS_SIZE, hidden, layers, act_sizes, NUM_ATNS);
        const FpvRaceConfig* fc = (const FpvRaceConfig*)env.task_config;
        const FpvRaceState* fs = (const FpvRaceState*)env.task_state;
        int T = steps > 0 ? steps : 3 * fc->horizon;
        Vec3* ppos = calloc(n, sizeof(Vec3));
        Vec3* pvel = calloc(n, sizeof(Vec3));
        int* pgates = calloc(n, sizeof(int));
        int* plen = calloc(n, sizeof(int));
        float* vsum = calloc(n, sizeof(float));
        float* emax = calloc(n, sizeof(float));
        float* eprev = calloc(n, sizeof(float));
        int* firstg = calloc(n, sizeof(int));
        float* zero_term = calloc(n, sizeof(float));
        for (int t = 0; t < T; t++) {
            forward_puffernet(net, obs, act, NULL, t == 0 ? zero_term : term);
            puf_step(&env);
            for (int i = 0; i < n; i++) {
                Drone* d = &env.drones[i];
                int ended = d->episode_length < plen[i] || (term[i] > 0.5f);
                if (ended && plen[i] > 0) {
                    // classify from the last pre-reset state, extrapolated one step
                    Vec3 p = add3(ppos[i], scalmul3(pvel[i], ACTION_DT));
                    float r = 0.05f + 0.03f;
                    int e;
                    if (plen[i] + 1 >= fc->horizon) e = END_TIMEOUT;
                    else if (p.z < r) e = END_FLOOR;
                    else if (p.z > fc->room_z - r) e = END_CEIL;
                    else if (fabsf(p.x) > 0.5f * fc->room_x - r || fabsf(p.y) > 0.5f * fc->room_y - r) e = END_WALL;
                    else e = END_GATE;
                    S.end[e] += 1.0;
                    S.end_err[e] += eprev[i];
                    S.eps += 1.0;
                    int g = pgates[i];
                    if (g == 0) { S.zero_len += plen[i]; S.zero_n += 1.0; }
                    int crashed = e != END_TIMEOUT;
                    if (g == 0) S.first_crash += crashed;
                    else { S.later_pass += g - 1; S.later_crash += crashed; }
                    S.gates += g;
                    S.gates_hist[g < 39 ? g : 39] += 1.0;
                    S.laps1 += g >= fc->num_gates;
                    S.laps2 += g >= 2 * fc->num_gates;
                    S.laps3 += g >= 3 * fc->num_gates;
                    S.speed += vsum[i] / (float)plen[i];
                    S.eps_err50 += emax[i] > 0.5f;
                    vsum[i] = 0.0f; emax[i] = 0.0f;
                }
                ppos[i] = d->state.pos;
                pvel[i] = d->state.vel;
                if (fs->gates_passed[i] == 1 && pgates[i] == 0 && d->episode_length > 0) {
                    S.first_gate_t += d->episode_length; S.first_gate_n += 1.0;
                }
                pgates[i] = fs->gates_passed[i];
                plen[i] = d->episode_length;
                vsum[i] += norm3(d->state.vel);
                if (env.obs_mode == 2 && d->episode_length > 1) {
                    FpvEkf* e = &env.ekf[i];
                    float err = norm3(sub3((Vec3){e->x[0], e->x[1], e->x[2]}, d->state.pos));
                    S.err_sum += err; S.err_n += 1.0;
                    {
                        float tr2, tp2, ty2;
                        ekf_quat_to_rpy(d->state.quat, &tr2, &tp2, &ty2);
                        float tilt = acosf(fminf(1.0f, cosf(tr2) * cosf(tp2))) * 57.2958f;
                        float spd = norm3(d->state.vel), om = norm3(d->state.omega) * 57.2958f;
                        float verr = norm3(sub3((Vec3){e->x[3], e->x[4], e->x[5]}, d->state.vel));
                        if (emax[i] <= 0.5f && err > 0.5f) {
                            float gd = 1e9f;
                            for (int k = 0; k < fc->num_gates; k++) gd = fminf(gd, norm3(sub3(fs->gates[k].pos, d->state.pos)));
                            S.x_n += 1; S.x_blind += e->blind_steps; S.x_blind15 += e->blind_steps > 15;
                            S.x_speed += spd; S.x_omega += om; S.x_tilt += tilt; S.x_verr += verr;
                            S.x_gatedist += gd; S.x_len += d->episode_length; S.x_thr += fabsf(e->x[7] - 1.0f);
                            S.x_roll += fabsf(tr2) * 57.2958f; S.x_pitch += fabsf(tp2) * 57.2958f;
                            S.x_rollbig += fabsf(tr2) > 1.45f; S.x_pitchbig += fabsf(tp2) > 1.40f;
                        } else if (err < 0.15f) {
                            S.h_n += 1; S.h_blind += e->blind_steps; S.h_speed += spd; S.h_omega += om;
                            S.h_tilt += tilt; S.h_verr += verr;
                            S.h_rollbig += fabsf(tr2) > 1.45f; S.h_pitchbig += fabsf(tp2) > 1.40f;
                        }
                    }
                    if (err > emax[i]) emax[i] = err;
                    {
                        int b = tbin(d->episode_length);
                        float tr, tp, ty;
                        ekf_quat_to_rpy(d->state.quat, &tr, &tp, &ty);
                        float da = sqrtf((e->rpy_cur[0] - tr) * (e->rpy_cur[0] - tr) + (e->rpy_cur[1] - tp) * (e->rpy_cur[1] - tp));
                        S.err_t[b] += err; S.ang_t[b] += da * 57.2958f; S.err_tn[b] += 1.0;
                        {   // target gate position: measured map vs refined map (map + EKF offset)
                            int gc = fs->gate_idx[i];
                            Vec3 tp = fs->gates[gc].pos, mp = fs->gates_map[gc].pos;
                            Vec3 rp = mp;
                            if (gc < EKF_MAX_GATES) { rp.x += e->x[EKF_GATE0 + 3 * gc]; rp.y += e->x[EKF_GATE0 + 3 * gc + 1]; rp.z += e->x[EKF_GATE0 + 3 * gc + 2]; }
                            S.gmap0_t[b] += 100.0 * norm3(sub3(mp, tp));
                            S.gmap1_t[b] += 100.0 * norm3(sub3(rp, tp));
                        }
                        {   // camera mount: true error (yaw, pitch, roll) vs EKF estimate (states 8, 9, 10)
                            float tru[3] = {env.fpv_cam_err[3 * i + 0], env.fpv_cam_pitch_rad[i] - env.fpv_cam_pitch * ((float)M_PI / 180.0f),
                                            env.fpv_cam_err[3 * i + 1]};
                            for (int k = 0; k < 3; k++) {
                                S.mnt_t[b][k] += fabsf(e->x[8 + k] - tru[k]) * 57.2958f;
                                S.mnt0_t[b][k] += fabsf(tru[k]) * 57.2958f;
                            }
                        }
                        if (d->episode_length > 100) { int ag = e->crsf_age < 5 ? e->crsf_age : 5;
                            S.age_err[ag] += da * 57.2958f; S.age_n[ag] += 1;
                            S.age_rate[ag] += sqrtf(d->state.omega.x * d->state.omega.x + d->state.omega.y * d->state.omega.y) * 57.2958f; }
                        Vec3 dp3 = sub3((Vec3){e->x[0], e->x[1], e->x[2]}, d->state.pos);
                        S.zerr_t[b] += fabsf(dp3.z);
                        S.hxy_t[b] += sqrtf(dp3.x * dp3.x + dp3.y * dp3.y);
                        S.verr_t[b] += norm3(sub3((Vec3){e->x[3], e->x[4], e->x[5]}, d->state.vel));
                        S.vz_t[b] += fabsf(e->x[5] - d->state.vel.z);
                        float s_true = (d->params.k_thrust / env.profile.k_thrust) * (env.profile.mass / d->params.mass);
                        S.thr_t[b] += fabsf(e->x[7] - s_true);
                        float ftrue = 0.0f;
                        for (int m = 0; m < 4; m++) ftrue += d->params.k_thrust * d->state.rpms[m] * d->state.rpms[m];
                        ftrue /= d->params.mass;
                        float fr = e->sh_fnom * e->x[7] / fmaxf(ftrue, 0.1f); // predicted / true (incl. learned scale)
                        float fr_raw = e->sh_fnom / fmaxf(ftrue, 0.1f);
                        { int fb = (int)((act[i * NUM_ATNS] + 1.0f) * 2.5f); fb = fb < 0 ? 0 : (fb > 4 ? 4 : fb);
                          if (d->episode_length > 100) { S.fr_bin[fb] += fr_raw; S.fr_bin_n[fb] += 1; S.fr_abs += fabsf(fr - 1.0f); S.fr_n += 1; } }
                        int tk = d->episode_length;
                        if (tk <= 40) {
                            S.tk_fratio[tk] += fr_raw;
                            S.tk_app[tk] += env.act_cmd[4 * i + 0];
                            S.tk_mod[tk] += e->cmd_model[0];
                            S.tk_shrpm[tk] += 0.25f * (e->sh_rpm[0] + e->sh_rpm[1] + e->sh_rpm[2] + e->sh_rpm[3]);
                        }
                        if (tk <= 40) {
                            S.tk_n[tk] += 1; S.tk_dvz[tk] += e->x[5] - d->state.vel.z; S.tk_vz[tk] += d->state.vel.z;
                            S.tk_dz[tk] += e->x[2] - d->state.pos.z; S.tk_fused[tk] += e->blind_steps == 0;
                            S.tk_pz[tk] += sqrtf(e->P[2][2]); S.tk_pv[tk] += sqrtf(e->P[5][5]);
                            S.tk_cmd0[tk] += act[i * NUM_ATNS + 0]; S.tk_thr[tk] += e->x[7]; S.tk_strue[tk] += s_true;
                            S.tk_az[tk] += (d->state.vel.z - pvel[i].z) / ACTION_DT;
                            float rpm = 0; for (int m = 0; m < 4; m++) rpm += d->state.rpms[m]; S.tk_rpm[tk] += rpm / 4.0f;
                        }
                        S.yaw_t[b] += fabsf(ekf_wrap_pi(ekf_wrap_pi(e->rpy_cur[2] - e->x[6]) - ty)) * 57.2958f;
                    }
                    eprev[i] = err;
                }
            }
        }
        free_puffernet(net);
        puf_close(&env);
        free(obs); free(act); free(rew); free(term); free(ppos); free(pvel); free(pgates);
        free(plen); free(vsum); free(emax); free(zero_term); free(eprev); free(firstg);
    }
    double E = S.eps > 0 ? S.eps : 1.0;
    printf("EVAL %s\n  episodes %.0f (%d tracks x %d drones), deterministic policy, held-out tracks\n", ckpt, S.eps, tracks, drones);
    printf("  gates/episode %.2f   >=1 lap %.1f%%   >=2 laps %.1f%%   >=3 laps %.1f%%   speed %.2f m/s\n",
        S.gates / E, 100 * S.laps1 / E, 100 * S.laps2 / E, 100 * S.laps3 / E, S.speed / E);
    printf("  per-gate crash chance: first gate %.1f%%, later gates %.2f%%  (-> clean 6-gate lap %.1f%%)\n",
        100 * S.first_crash / E, 100 * S.later_crash / fmax(S.later_pass + S.later_crash, 1),
        100 * pow(1.0 - S.later_crash / fmax(S.later_pass + S.later_crash, 1), 6));
    printf("  episode ends:");
    for (int k = 0; k < END_N; k++) printf("  %s %.1f%%", END_NAME[k], 100 * S.end[k] / E);
    printf("\n  EKF error at episode end:");
    for (int k = 0; k < END_N; k++) if (S.end[k] > 0) printf("  %s %.1f cm", END_NAME[k], 100 * S.end_err[k] / S.end[k]);
    printf("\n  zero-gate episodes last %.2f s on average; first gate reached after %.2f s on average\n",
        S.zero_n > 0 ? 0.01 * S.zero_len / S.zero_n : 0.0, S.first_gate_n > 0 ? 0.01 * S.first_gate_t / S.first_gate_n : 0.0);
    if (S.err_n > 0)
        printf("  EKF position error mean %.1f cm, episodes ever > 50 cm: %.1f%%\n",
            100 * S.err_sum / S.err_n, 100 * S.eps_err50 / E);
    printf("  EKF error by time since spawn [ticks: pos cm / roll-pitch deg]:");
    { const char* lab[8] = {"0-9", "10-19", "20-39", "40-79", "80-159", "160-319", "320-639", "640+"};
      for (int b = 0; b < 8; b++) if (S.err_tn[b] > 0) printf("  %s: %.1f/%.1f", lab[b], 100 * S.err_t[b] / S.err_tn[b], S.ang_t[b] / S.err_tn[b]);
      printf("\n  start-up detail per bin [z cm | xy cm | |v| err m/s | vz err m/s | thrust-scale err | yaw err deg]:\n");
      for (int b = 0; b < 8; b++) if (S.err_tn[b] > 0) { double n = S.err_tn[b];
          printf("    %-7s z %5.1f  xy %5.1f  v %.2f  vz %.2f  thr %.3f  yaw %.1f\n", lab[b], 100 * S.zerr_t[b] / n,
              100 * S.hxy_t[b] / n, S.verr_t[b] / n, S.vz_t[b] / n, S.thr_t[b] / n, S.yaw_t[b] / n); } }
    printf("\n");
    if (S.x_n > 0 && S.h_n > 0)
        printf("  at first >50 cm (n=%.0f) vs healthy: blind %.1f vs %.1f ticks (blind>150ms %.0f%%), speed %.2f vs %.2f m/s,\n"
               "    rate %.0f vs %.0f deg/s, tilt %.0f vs %.0f deg, vel err %.2f vs %.2f m/s, nearest gate %.2f m, t=%.1f s, |thrust_scale-1| %.2f\n",
            S.x_n, S.x_blind / S.x_n, S.h_blind / S.h_n, 100 * S.x_blind15 / S.x_n, S.x_speed / S.x_n, S.h_speed / S.h_n,
            S.x_omega / S.x_n, S.h_omega / S.h_n, S.x_tilt / S.x_n, S.h_tilt / S.h_n, S.x_verr / S.x_n, S.h_verr / S.h_n,
            S.x_gatedist / S.x_n, 0.01 * S.x_len / S.x_n, S.x_thr / S.x_n);
    if (S.x_n > 0)
        printf("  at first >50 cm: |roll| %.0f deg, |pitch| %.0f deg; roll beyond EKF clamp (83 deg) %.0f%% (healthy %.1f%%), pitch > 80 deg %.0f%% (healthy %.1f%%)\n",
            S.x_roll / S.x_n, S.x_pitch / S.x_n, 100 * S.x_rollbig / S.x_n, 100 * S.h_rollbig / fmax(S.h_n, 1),
            100 * S.x_pitchbig / S.x_n, 100 * S.h_pitchbig / fmax(S.h_n, 1));
    printf("  first ticks [tick: mean(vz_est - vz_true) | true vz | true az | thrust cmd | est thrust scale | true scale | mean rpm]\n");
    for (int k = 2; k <= 40; k += (k < 30 ? 1 : 5)) if (S.tk_n[k] > 0) { double n = S.tk_n[k];
        printf("    %2d: applied %+.2f model %+.2f  rpm true %5.0f shadow %5.0f  f_pred/f_true %.3f  dvz %+.3f  dz %+.3f  fused %3.0f%%  sigma_z %.3f sigma_vz %.3f  cmd0 %+.2f  thr %.3f  true %.3f\n", k,
            S.tk_app[k] / n, S.tk_mod[k] / n, S.tk_rpm[k] / n, S.tk_shrpm[k] / n, S.tk_fratio[k] / n, S.tk_dvz[k] / n, S.tk_dz[k] / n, 100 * S.tk_fused[k] / n, S.tk_pz[k] / n, S.tk_pv[k] / n,
            S.tk_cmd0[k] / n, S.tk_thr[k] / n, S.tk_strue[k] / n); }
    printf("  thrust model (after 1 s): mean |f_pred*scale/f_true - 1| = %.3f; raw f_pred/f_true by throttle cmd bin [-1..1]:", S.fr_abs / fmax(S.fr_n, 1));
    for (int b = 0; b < 5; b++) if (S.fr_bin_n[b] > 0) printf(" %.3f(n=%.0f)", S.fr_bin[b] / S.fr_bin_n[b], S.fr_bin_n[b]);
    printf("\n  target gate position error cm, measured map -> refined, by time since spawn:");
    { const char* lab[8] = {"0-9", "10-19", "20-39", "40-79", "80-159", "160-319", "320-639", "640+"};
      for (int b = 0; b < 8; b++) if (S.err_tn[b] > 0) printf("  %s: %.1f->%.1f", lab[b], S.gmap0_t[b] / S.err_tn[b], S.gmap1_t[b] / S.err_tn[b]); }
    printf("\n  camera mount error yaw/pitch/roll deg, uncalibrated -> EKF, by time since spawn:");
    { const char* lab[8] = {"0-9", "10-19", "20-39", "40-79", "80-159", "160-319", "320-639", "640+"};
      for (int b = 0; b < 8; b += 2) if (S.err_tn[b] > 0) { double n = S.err_tn[b];
          printf("  %s: %.2f/%.2f/%.2f -> %.2f/%.2f/%.2f", lab[b], S.mnt0_t[b][0] / n, S.mnt0_t[b][1] / n, S.mnt0_t[b][2] / n,
              S.mnt_t[b][0] / n, S.mnt_t[b][1] / n, S.mnt_t[b][2] / n); }
      if (S.err_tn[7] > 0) { double n = S.err_tn[7]; printf("  640+: %.2f/%.2f/%.2f -> %.2f/%.2f/%.2f", S.mnt0_t[7][0] / n, S.mnt0_t[7][1] / n,
          S.mnt0_t[7][2] / n, S.mnt_t[7][0] / n, S.mnt_t[7][1] / n, S.mnt_t[7][2] / n); } }
    printf("\n  roll/pitch error by ticks since CRSF fusion (after 1 s):");
    for (int a = 0; a < 6; a++) if (S.age_n[a] > 0) printf("  %d: %.2f deg", a, S.age_err[a] / S.age_n[a]);
    printf("\n  gates-per-episode histogram:");
    for (int g = 0; g < 40; g++) if (S.gates_hist[g] > 0) printf(" %d:%.0f", g, S.gates_hist[g]);
    printf("\n");
    return 0;
}
