// Divergence post-mortem for the quad-association EKF (fpv_det_mode == 2).
//
// For every episode whose estimate error first crosses 1 m ("onset"), look back to the last
// moment it was healthy (< 15 cm) and attribute the error growth step by step to what the
// filter was doing on that tick:
//   noframe  : no camera frame this tick (60 Hz camera on a 100 Hz loop)
//   empty    : a frame, but no real gate outline in it (out of view / dropped / too small)
//   rejected : real outlines were present but none was fused (reason histogram below)
//   ok       : only correct outlines fused
//   bad      : a wrong-gate, clutter or reflection outline was fused
//   reloc    : a re-localization fired
// Also reports filter consistency (NEES = err^2 / tr(P_pos); ~1 when consistent) and how
// long the run-up took, and contrasts all of it with healthy flight.
//
// Usage: drone_fpv_diag [scenario-prefix]   (same scenarios as drone_fpv_assoc_test)
#define main assoc_main
#include "drone_fpv_assoc_test.c"
#undef main

#define H 600 // look-back ring: 6 s
enum { C_NOFRAME, C_EMPTY, C_REJ, C_OK, C_BAD, C_RELOC, C_N };
static const char* CNAME[C_N] = {"noframe", "empty", "rejected", "ok", "bad", "reloc"};
static const char CCHAR[C_N] = {'.', '_', 'R', 'o', 'X', '@'};
static const char* QNAME[EKF_Q_NCODES] = {"none", "<2 corners", "too small/edge-on", "no fit (chi2)",
    "ambiguous", "decoy(reflection)", "gate taken", "scalar gate", "unconfirmed", "fused ok", "fused WRONG gate"};

typedef struct {
    float err[H], verr[H], nees[H];
    unsigned char cat[H];
    EkfFrameDiag dg[H];
    int head, len, diverged, last_len;
} Ring;

typedef struct {
    double events, slow_events;
    double dpos[C_N], dneg[C_N], steps[C_N];
    double jump_cat[C_N];      // category of the single biggest error jump in the run-up
    double qout[EKF_Q_NCODES]; // outcomes of real outlines during the run-up
    double nees_sum, nees_n, dur_sum, verr0_sum, fit_sum, fit_n;
    // healthy-flight reference
    double h_steps[C_N], h_qout[EKF_Q_NCODES], h_nees_sum, h_nees_n;
    int examples;
} Agg;

static int classify(const EkfFrameDiag* d) {
    if (d->reloc) return C_RELOC;
    if (d->outcome[EKF_Q_FUSED_WRONG] > 0 || d->fused_clutter > 0) return C_BAD;
    if (d->outcome[EKF_Q_FUSED_OK] > 0) return C_OK;
    if (!d->frame) return C_NOFRAME;
    if (d->true_avail == 0) return C_EMPTY;
    return C_REJ;
}

static void analyze_event(Agg* A, const Ring* r) {
    // r->head points one past the onset sample.
    int n = r->len < H ? r->len : H;
    int on = (r->head - 1 + H) % H;
    int k0 = -1; // steps back to the last healthy sample
    for (int k = 0; k < n; k++) {
        int idx = (on - k + H) % H;
        if (r->err[idx] < 0.15f) { k0 = k; break; }
    }
    A->events += 1.0;
    if (k0 < 0) { A->slow_events += 1.0; k0 = n - 1; }
    A->dur_sum += 0.01 * k0;
    A->verr0_sum += r->verr[(on - k0 + H) % H];
    float bigj = -1.0f;
    int bigc = C_NOFRAME;
    for (int k = k0 - 1; k >= 0; k--) {
        int idx = (on - k + H) % H, prev = (idx - 1 + H) % H;
        float dlt = r->err[idx] - r->err[prev];
        int c = r->cat[idx];
        if (dlt > 0) A->dpos[c] += dlt; else A->dneg[c] += -dlt;
        A->steps[c] += 1.0;
        if (dlt > bigj) { bigj = dlt; bigc = c; }
        for (int q = 0; q < EKF_Q_NCODES; q++) A->qout[q] += r->dg[idx].outcome[q];
        A->nees_sum += r->nees[idx];
        A->nees_n += 1.0;
        if (r->dg[idx].true_fit_ratio >= 0.0f) { A->fit_sum += r->dg[idx].true_fit_ratio; A->fit_n += 1.0; }
    }
    A->jump_cat[bigc] += 1.0;
    if (A->examples < 4) {
        A->examples++;
        printf("  example run-up (%.2f s, 1 char = 10 ms, err every 0.1 s):\n    ", 0.01 * k0);
        int col = 0;
        for (int k = k0; k >= 0; k--) {
            int idx = (on - k + H) % H;
            putchar(CCHAR[r->cat[idx]]);
            if (++col % 10 == 0) { printf(" %3.0f ", 100.0f * r->err[idx]); if (col % 80 == 0) printf("\n    "); }
        }
        printf("\n");
    }
}

static void diag_track(Agg* A, const Scenario* sc, unsigned int seed) {
    DroneEnv env;
    EnvBufs bufs;
    env_setup(&env, sc, seed, &bufs);
    static Ring rings[N_DRONES];
    memset(rings, 0, sizeof(rings));
    for (int t = 0; t < N_STEPS; t++) {
        autopilot_all(&env, bufs.act, 0);
        puf_step(&env);
        for (int i = 0; i < N_DRONES; i++) {
            Drone* d = &env.drones[i];
            FpvEkf* e = &env.ekf[i];
            Ring* r = &rings[i];
            if (d->episode_length < r->last_len) { r->len = 0; r->head = 0; r->diverged = 0; }
            r->last_len = d->episode_length;
            if (d->episode_length <= 30) continue;
            Vec3 dp = sub3((Vec3){e->x[0], e->x[1], e->x[2]}, d->state.pos);
            Vec3 dv = sub3((Vec3){e->x[3], e->x[4], e->x[5]}, d->state.vel);
            float err = norm3(dp);
            float trp = e->P[0][0] + e->P[1][1] + e->P[2][2];
            int c = classify(&e->diag);
            r->err[r->head] = err;
            r->verr[r->head] = norm3(dv);
            r->nees[r->head] = err * err / fmaxf(trp, 1e-6f);
            r->cat[r->head] = (unsigned char)c;
            r->dg[r->head] = e->diag;
            r->head = (r->head + 1) % H;
            r->len++;
            if (err < 0.15f) {
                A->h_steps[c] += 1.0;
                for (int q = 0; q < EKF_Q_NCODES; q++) A->h_qout[q] += e->diag.outcome[q];
                A->h_nees_sum += err * err / fmaxf(trp, 1e-6f);
                A->h_nees_n += 1.0;
            }
            if (!r->diverged && err > 1.0f) {
                r->diverged = 1;
                analyze_event(A, r);
            }
        }
    }
    env_teardown(&env, &bufs);
}

static void report(const char* name, const Agg* A) {
    printf("\n=== %s: %.0f divergence events (%.0f had no healthy point in the last %d s)\n",
        name, A->events, A->slow_events, H / 100);
    if (A->events == 0) return;
    printf("  mean run-up %.2f s, |vel err| at last healthy point %.2f m/s, NEES in run-up %.1f (healthy %.1f; ~1 = consistent)\n",
        A->dur_sum / A->events, A->verr0_sum / A->events, A->nees_sum / fmax(A->nees_n, 1),
        A->h_nees_sum / fmax(A->h_nees_n, 1));
    double tot = 0, htot = 0, ptot = 0;
    for (int c = 0; c < C_N; c++) { tot += A->steps[c]; htot += A->h_steps[c]; ptot += A->dpos[c]; }
    printf("  %-9s | %8s %8s | %9s %9s | %8s\n", "tick", "run-up%", "healthy%", "err +grow", "err -fix", "bigJump");
    for (int c = 0; c < C_N; c++)
        printf("  %-9s | %7.1f%% %7.1f%% | %8.1f%% %8.2fm | %7.0f%%\n", CNAME[c],
            100 * A->steps[c] / fmax(tot, 1), 100 * A->h_steps[c] / fmax(htot, 1),
            100 * A->dpos[c] / fmax(ptot, 1e-9), A->dneg[c] / A->events, 100 * A->jump_cat[c] / A->events);
    double qt = 0, hqt = 0;
    for (int q = 1; q < EKF_Q_NCODES; q++) { qt += A->qout[q]; hqt += A->h_qout[q]; }
    printf("  real-outline outcomes   run-up   healthy\n");
    for (int q = 1; q < EKF_Q_NCODES; q++)
        printf("    %-20s %6.1f%%  %6.1f%%\n", QNAME[q], 100 * A->qout[q] / fmax(qt, 1), 100 * A->h_qout[q] / fmax(hqt, 1));
    if (A->fit_n > 0)
        printf("  when real outlines got 'no fit', correct hypothesis cost / gate = %.1fx on average\n", A->fit_sum / A->fit_n);
}

int main(int argc, char** argv) {
    Scenario scs[] = {
        {"Q-B quads, clean",             2, 0.015f, 0.05f, 0.00f, 0.0f, 0.0f, 0.04f},
        {"Q-D +3 clutter quads/frame",   2, 0.015f, 0.05f, 0.15f, 3.0f, 0.0f, 0.04f},
        {"Q-E +floor reflections 50%",   2, 0.015f, 0.05f, 0.15f, 3.0f, 0.5f, 0.04f},
        {"K-E color gates +reflect 50%", 2, 0.015f, 0.05f, 0.15f, 3.0f, 0.5f, 0.04f, 1, 0.05f, 0.90f},
        {"L2 color, misses, no clutter", 2, 0.015f, 0.05f, 0.15f, 0.0f, 0.0f, 0.04f, 1, 0.00f, 0.90f},
        {"L3 color + 3 clutter",         2, 0.015f, 0.05f, 0.15f, 3.0f, 0.0f, 0.04f, 1, 0.00f, 0.90f},
        {"R1 static clutter x8",         2, 0.015f, 0.05f, 0.15f, 0.0f, 0.0f, 0.04f, 0, 0, 0, 8, 0},
        {"R2 static x8 + 2 fake gates",  2, 0.015f, 0.05f, 0.15f, 0.0f, 0.0f, 0.04f, 0, 0, 0, 8, 2},
        {"Q-B clean (again)",            2, 0.015f, 0.05f, 0.00f, 0.0f, 0.0f, 0.04f},
    };
    const char* only = argc > 1 ? argv[1] : NULL;
    for (int s = 0; s < (int)(sizeof(scs) / sizeof(scs[0])); s++) {
        if (only && strncmp(scs[s].name, only, strlen(only)) != 0) continue;
        Agg A;
        memset(&A, 0, sizeof(A));
        printf("\n##### %s\n", scs[s].name);
        for (int k = 0; k < N_TRACKS; k++) diag_track(&A, &scs[s], 1234u + 7919u * (unsigned)k);
        report(scs[s].name, &A);
        fflush(stdout);
    }
    return 0;
}
