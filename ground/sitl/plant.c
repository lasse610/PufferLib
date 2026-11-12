// Software-in-the-loop plant: one drone with the training physics (ocean/drone/physics.h)
// and the CTBR rate loop standing in for Betaflight. Built as a shared library and driven
// from Python (sitl/sim.py) in 2 ms physics steps.
//
// State layout (17 floats): pos[3] vel[3] quat[4] (w,x,y,z body->world) omega[3] (body) rpm[4]

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "dronelib.h"
#include "physics.h"

typedef struct {
    Physics ph;            // 8 identical lanes; lane 0 is the drone
    CtbrStatev* ctrl;
    CtbrConfig cfg;        // nominal constants: what the flight controller "knows"
    Params params;         // the actual (randomized) airframe
    float k_thrust_true;   // params.k_thrust before battery sag
    // Betaflight I-term relax (iterm_relax = RP, type SETPOINT): roll/pitch I-term growth is
    // scaled by max(0, 1 - |setpoint - lowpass(setpoint)| / 40 deg/s).
    float relax_alpha;     // per-step first-order low-pass coefficient (0 = relax off)
    float sp_lpf[2];       // low-passed roll/pitch setpoints, rad/s
} Plant;

static void plant_push_params(Plant* p) {
    State st = physics_get_state(&p->ph, 0);
    for (int l = 0; l < DRONE_LANES; l++) physics_set_drone(&p->ph, l, &p->params, &st);
}

// ki: rate-loop I gain (1/s^2; 0 = P+D only, like the training default), i_limit its clamp
// (rad), relax_hz the iterm_relax_cutoff (0 = no relax).
Plant* plant_new(int profile, float dr, unsigned int seed, float max_rate, float kp, float kd,
                 float ki, float i_limit, float relax_hz) {
    Plant* p = (Plant*)calloc(1, sizeof(Plant));
    const DroneProfile* prof = &DRONE_PROFILES[profile];
    Target tgt = {0};
    Drone d = {0};
    d.target = &tgt;
    init_drone(&d, &seed, dr, prof);
    p->params = d.params;
    p->k_thrust_true = d.params.k_thrust;
    physics_init(&p->ph, DRONE_LANES, INTEGRATOR_RK4);
    for (int l = 0; l < DRONE_LANES; l++) physics_set_drone(&p->ph, l, &p->params, &d.state);
    p->ctrl = ctbr_alloc(DRONE_LANES);
    // No thrust cap and an exact thrust curve: the real drone can use all of its motors;
    // the ground station's throttle mapping decides how much it asks for.
    p->cfg = (CtbrConfig){prof->mass, prof->ixx, prof->iyy, prof->izz, prof->arm_len,
        prof->k_thrust, prof->k_drag, prof->max_rpm, max_rate, kp, ki, kd, i_limit, 0.05f, 0.0f, 1.0f};
    p->relax_alpha = relax_hz > 0.0f ? 1.0f - expf(-2.0f * (float)M_PI * relax_hz * DT) : 0.0f;
    return p;
}

void plant_free(Plant* p) {
    physics_close(&p->ph);
    free(p->ctrl);
    free(p);
}

void plant_get_state(const Plant* p, float out[17]) {
    State s = physics_get_state(&p->ph, 0);
    float v[17] = {s.pos.x, s.pos.y, s.pos.z, s.vel.x, s.vel.y, s.vel.z,
        s.quat.w, s.quat.x, s.quat.y, s.quat.z, s.omega.x, s.omega.y, s.omega.z,
        s.rpms[0], s.rpms[1], s.rpms[2], s.rpms[3]};
    memcpy(out, v, sizeof(v));
}

void plant_set_state(Plant* p, const float s[17]) {
    State st = {
        {s[0], s[1], s[2]}, {s[3], s[4], s[5]}, {s[6], s[7], s[8], s[9]},
        {s[10], s[11], s[12]}, {s[13], s[14], s[15], s[16]},
    };
    for (int l = 0; l < DRONE_LANES; l++) {
        physics_set_drone(&p->ph, l, &p->params, &st);
        ctbr_reset_drone(p->ctrl, l, st.omega);
    }
}

// Battery sag / thrust error: actual thrust = scale * nominal for the same motor command.
// Zero the rate-loop integrators (Betaflight holds the I-term at zero until airmode
// activates, i.e. until the throttle first passes airmode_start_throttle_percent).
void plant_reset_iterm(Plant* p) {
    for (int l = 0; l < DRONE_LANES; l++) p->ctrl->ix[l] = p->ctrl->iy[l] = p->ctrl->iz[l] = 0.0f;
}

void plant_set_thrust_scale(Plant* p, float scale) {
    p->params.k_thrust = p->k_thrust_true * scale;
    plant_push_params(p);
}

// One 2 ms physics step. armed = 0: motors stopped. a = CTBR command in [-1, 1].
void plant_step(Plant* p, const float a_in[4], int armed) {
    Statev* s = &p->ph.state[0];
    const Paramsv* pv = &p->ph.params[0];
    CtbrStatev* c = p->ctrl;
    float a[4];
    memcpy(a, a_in, sizeof(a));
    clamp4(a, -1.0f, 1.0f);
    vf target_rpms[4];
    float relax[2] = {1.0f, 1.0f};
    if (p->relax_alpha > 0.0f) {
        const float threshold = 40.0f * (float)M_PI / 180.0f;   // ITERM_RELAX_SETPOINT_THRESHOLD
        for (int k = 0; k < 2; k++) {
            float sp = a[1 + k] * p->cfg.max_rate;
            p->sp_lpf[k] += p->relax_alpha * (sp - p->sp_lpf[k]);
            float f = 1.0f - fabsf(sp - p->sp_lpf[k]) / threshold;
            relax[k] = f > 0.0f ? f : 0.0f;
        }
    }
    for (int l = 0; l < DRONE_LANES; l++) {
        float rpm[4] = {0, 0, 0, 0};
        float ix = c->ix[l], iy = c->iy[l], iz = c->iz[l];
        float pwx = c->pwx[l], pwy = c->pwy[l], pwz = c->pwz[l];
        if (armed) {
            float ix0 = ix, iy0 = iy;
            ctbr_motor_rpms(&p->cfg, a, s->omega.x[l], s->omega.y[l], s->omega.z[l],
                &ix, &iy, &iz, &pwx, &pwy, &pwz, rpm);
            // Relax scales this step's integrator growth (the torque above already used the
            // unscaled increment: one 2 ms step, negligible).
            ix = ix0 + relax[0] * (ix - ix0);
            iy = iy0 + relax[1] * (iy - iy0);
        } else {
            ix = iy = iz = 0.0f;
            pwx = s->omega.x[l]; pwy = s->omega.y[l]; pwz = s->omega.z[l];
        }
        c->ix[l] = ix; c->iy[l] = iy; c->iz[l] = iz;
        c->pwx[l] = pwx; c->pwy[l] = pwy; c->pwz[l] = pwz;
        for (int k = 0; k < 4; k++) target_rpms[k][l] = rpm[k];
    }
    rk4_step(s, pv, target_rpms, DT);
    vclamp3(&s->vel, -pv->max_vel, pv->max_vel);
    vclamp3(&s->omega, -pv->max_omega, pv->max_omega);
    for (int k = 0; k < 4; k++) s->rpms[k] = vclampf(s->rpms[k], (vf){0}, pv->max_rpm);
}

float plant_dt(void) { return DT; }

// Nominal thrust-to-weight of the airframe: CTBR action +1 with no cap.
float plant_nominal_twr(const Plant* p) {
    return 4.0f * p->cfg.k_thrust * p->cfg.max_rpm * p->cfg.max_rpm / (p->cfg.mass * BASE_GRAVITY);
}
