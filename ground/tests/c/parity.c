// Parity harness: runs the repo's C policy forward pass and observation builder on
// inputs read from stdin and prints the results, for comparison with the numpy port.
//
//   parity policy <checkpoint.bin> <obs_size> <num_atns> <hidden> <layers> <steps>
//       stdin: <steps> rows of "terminal obs[0..obs_size-1]"
//       stdout: <steps> rows of "action[0..num_atns-1]"
//   parity obs <rows>
//       stdin: rows of "pos3 vel3 quat4(wxyz) omega3 target3 normal3 max_vel max_omega is_race"
//       stdout: rows of 23 observation floats
//
// Build (repo root as cwd): clang -O1 -w -I. -Isrc -Iocean/drone ground/tests/c/parity.c -lm
// Neither puffercpu.c (without PUFFERCPU_EVAL_MAIN) nor dronelib.h uses raylib.

#include "puffercpu.c"
#include "dronelib.h"

static int policy_main(int argc, char** argv) {
    if (argc != 8) {
        fprintf(stderr, "usage: parity policy ckpt obs_size num_atns hidden layers steps\n");
        return 2;
    }
    int obs_size = atoi(argv[3]), num_atns = atoi(argv[4]);
    int hidden = atoi(argv[5]), layers = atoi(argv[6]), steps = atoi(argv[7]);
    Weights* w = load_weights(argv[2]);
    if (!w) {
        fprintf(stderr, "cannot open %s\n", argv[2]);
        return 1;
    }
    int act_sizes[16];
    for (int i = 0; i < num_atns; i++) act_sizes[i] = 1;
    PufferNet* net = make_puffernet(w, 1, obs_size, hidden, layers, act_sizes, num_atns);
    float obs[256], actions[16], terminal;
    unsigned char mask[16] = {1};
    for (int t = 0; t < steps; t++) {
        if (scanf("%f", &terminal) != 1) return 1;
        for (int i = 0; i < obs_size; i++)
            if (scanf("%f", &obs[i]) != 1) return 1;
        forward_puffernet(net, obs, actions, mask, &terminal);
        for (int i = 0; i < num_atns; i++) printf("%.9g ", actions[i]);
        printf("\n");
    }
    free_puffernet(net);
    return 0;
}

static int obs_main(int argc, char** argv) {
    int rows = atoi(argv[2]);
    for (int r = 0; r < rows; r++) {
        float v[22];
        for (int i = 0; i < 22; i++)
            if (scanf("%f", &v[i]) != 1) return 1;
        Target target = {0};
        Drone drone = {0};
        drone.state.pos = (Vec3){v[0], v[1], v[2]};
        drone.state.vel = (Vec3){v[3], v[4], v[5]};
        drone.state.quat = (Quat){v[6], v[7], v[8], v[9]};
        drone.state.omega = (Vec3){v[10], v[11], v[12]};
        target.pos = (Vec3){v[13], v[14], v[15]};
        target.normal = (Vec3){v[16], v[17], v[18]};
        drone.params.max_vel = v[19];
        drone.params.max_omega = v[20];
        drone.target = &target;
        float obs[DRONE_OBS_SIZE];
        compute_drone_observations(&drone, obs, v[21] > 0.5f);
        for (int i = 0; i < DRONE_OBS_SIZE; i++) printf("%.9g ", obs[i]);
        printf("\n");
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 3 && strcmp(argv[1], "policy") == 0) return policy_main(argc, argv);
    if (argc >= 3 && strcmp(argv[1], "obs") == 0) return obs_main(argc, argv);
    fprintf(stderr, "usage: parity policy|obs ...\n");
    return 2;
}
