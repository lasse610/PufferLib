// Dump one FPV-race track (room, gates, clutter) plus per-tick drone truth / EKF estimate and
// the onboard camera's detections vs the EKF's predicted gate outlines, as JSON for the
// HTML viewer (scripts/fpv_viz/make_viewer.py) and PNG snapshots (scripts/fpv_viz/snap.py). Scripted autopilot flies on the EKF estimate.
//
// Usage: drone_fpv_viz <scenario-prefix> <track-seed> <steps> > out.json
#define main assoc_main
#include "drone_fpv_assoc_test.c"
#undef main

#define VIZ_DRONES 4

static void jvec(Vec3 v) { printf("[%.3f,%.3f,%.3f]", v.x, v.y, v.z); }

int main(int argc, char** argv) {
    const char* want = argc > 1 ? argv[1] : "R5";
    unsigned int seed = argc > 2 ? (unsigned)atoi(argv[2]) : 1234u;
    int steps = argc > 3 ? atoi(argv[3]) : 1500;
    Scenario scs[] = {
        {"Q-B quads, clean",             3, 0.015f, 0.05f, 0.00f, 0.0f, 0.0f, 0.04f},
        {"R2 static x8 + 2 fake gates",  3, 0.015f, 0.05f, 0.15f, 0.0f, 0.0f, 0.04f, 0, 0, 0, 8, 2},
        {"R5 all + 8px, 20% drops",      3, 0.025f, 0.20f, 0.15f, 3.0f, 0.5f, 0.04f, 0, 0, 0, 8, 2},
    };
    const Scenario* sc = &scs[2];
    for (int s = 0; s < 3; s++) if (strncmp(scs[s].name, want, strlen(want)) == 0) sc = &scs[s];

    DroneEnv env;
    EnvBufs bufs;
    env_setup(&env, sc, seed, &bufs);
    const FpvRaceConfig* fc = (const FpvRaceConfig*)env.task_config;
    const FpvRaceState* fs = (const FpvRaceState*)env.task_state;
    float cam_pitch_nom = env.fpv_cam_pitch * ((float)M_PI / 180.0f);
    float cp = cosf(cam_pitch_nom), sp = sinf(cam_pitch_nom);

    printf("{\"scenario\":\"%s\",\"room\":[%.2f,%.2f,%.2f],\"cam_pitch_deg\":%.1f,\n", sc->name,
        fc->room_x, fc->room_y, fc->room_z, env.fpv_cam_pitch);
    printf("\"gates\":[");
    for (int g = 0; g < fc->num_gates; g++) {
        Vec3 c[4];
        ekf_gate_corners(&fs->gates[g], c);
        printf("%s{\"p\":", g ? "," : ""); jvec(fs->gates[g].pos);
        printf(",\"n\":"); jvec(fs->gates[g].normal);
        printf(",\"c\":["); for (int k = 0; k < 4; k++) { if (k) printf(","); jvec(c[k]); } printf("]}");
    }
    printf("],\n\"clutter\":[");
    int nwall = env.fpv_static_clutter - env.fpv_static_clutter / 2, nint = env.fpv_static_clutter / 2;
    for (int o = 0; o < env.fpv_n_clutter; o++) {
        Vec3 c[4];
        ekf_gate_corners(&env.fpv_clutter[o], c);
        const char* kind = o < nwall ? "wall" : (o < nwall + nint ? "lamp" : "fake");
        printf("%s{\"kind\":\"%s\",\"c\":[", o ? "," : "", kind);
        for (int k = 0; k < 4; k++) { if (k) printf(","); jvec(c[k]); }
        printf("]}");
    }
    printf("],\n\"ticks\":[");
    int first = 1;
    for (int t = 0; t < steps; t++) {
        autopilot_all(&env, bufs.act, 1);
        puf_step(&env);
        for (int i = 0; i < VIZ_DRONES; i++) {
            Drone* d = &env.drones[i];
            FpvEkf* e = &env.ekf[i];
            float tr, tp, ty;
            ekf_quat_to_rpy(d->state.quat, &tr, &tp, &ty);
            float yaw_e = ekf_wrap_pi(e->rpy_cur[2] - e->x[6]);
            Vec3 pe = {e->x[0], e->x[1], e->x[2]};
            printf("%s\n{\"d\":%d,\"t\":%d,\"ep\":%d,\"g\":%d,\"p\":", first ? "" : ",", i, t,
                d->episode_length, fs->gate_idx[i]);
            first = 0;
            jvec(d->state.pos); printf(",\"pe\":"); jvec(pe);
            printf(",\"rpy\":[%.3f,%.3f,%.3f],\"rpye\":[%.3f,%.3f,%.3f],\"err\":%.3f",
                tr, tp, ty, e->rpy_cur[0], e->rpy_cur[1], yaw_e, norm3(sub3(pe, d->state.pos)));
            const EkfFrameDiag* dg = &e->diag;
            printf(",\"fused_ok\":%d,\"fused_bad\":%d,\"clut\":%d",
                dg->outcome[EKF_Q_FUSED_OK], dg->outcome[EKF_Q_FUSED_WRONG], dg->fused_clutter);
            // Frame captured on THIS tick (raw detector output, no latency).
            const EkfCamFrame* cf = &e->cam_ring[(e->ring_head - 1 + DRONE_HIST) % DRONE_HIST];
            if (cf->has_frame) {
                printf(",\"det\":[");
                for (int q = 0; q < cf->nquads; q++) {
                    printf("%s{\"tr\":%d,\"v\":[%d,%d,%d,%d],\"c\":[", q ? "," : "", cf->quad_truth[q],
                        cf->qvalid[q][0], cf->qvalid[q][1], cf->qvalid[q][2], cf->qvalid[q][3]);
                    for (int k = 0; k < 4; k++) printf("%s%.3f,%.3f", k ? "," : "", cf->quad[q][2 * k], cf->quad[q][2 * k + 1]);
                    printf("]}");
                }
                // EKF's predicted outlines of all gates (and reflections) from its CURRENT estimate.
                EkfPredOutline po[16];
                int ng = fc->num_gates < 8 ? fc->num_gates : 8;
                ekf_predict_outlines(fs->gates, ng, e->x[0], e->x[1], e->x[2], e->x[6],
                    e->rpy_cur[0], e->rpy_cur[1], e->rpy_cur[2], sp, cp, po);
                printf("],\"pred\":[");
                int pf = 1;
                for (int hg = 0; hg < 2 * ng; hg++) {
                    if (!po[hg].ok) continue;
                    printf("%s{\"g\":%d,\"refl\":%d,\"c\":[", pf ? "" : ",", hg % ng, hg >= ng);
                    pf = 0;
                    for (int k = 0; k < 4; k++) printf("%s%.3f,%.3f", k ? "," : "", po[hg].u[k], po[hg].v[k]);
                    printf("]}");
                }
                printf("]");
            }
            printf("}");
        }
    }
    printf("\n]}\n");
    env_teardown(&env, &bufs);
    return 0;
}
