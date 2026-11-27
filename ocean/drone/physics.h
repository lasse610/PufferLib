// SIMD physics kernel

#pragma once

#include <string.h>

#include "dronelib.h"

#define DRONE_LANES 8

// types

typedef enum {
    INTEGRATOR_RK4 = 0,
    INTEGRATOR_RK2 = 1,
} IntegratorType;

typedef float vf __attribute__((vector_size(sizeof(float) * DRONE_LANES)));

typedef struct {
    vf x, y, z;
} Vec3v;

typedef struct {
    vf w, x, y, z;
} Quatv;

typedef struct {
    Vec3v pos;
    Vec3v vel;
    Quatv quat;
    Vec3v omega;
    vf rpms[4];
} Statev;

typedef struct {
    vf mass;
    vf ixx;
    vf iyy;
    vf izz;
    vf arm_len;
    vf k_thrust;
    vf k_ang_damp;
    vf k_drag;
    vf b_drag;
    vf b_drag2;
    vf gravity;
    vf max_rpm;
    vf max_vel;
    vf max_omega;
    vf k_mot;
    vf inv_mass;
    vf inv_ixx;
    vf inv_iyy;
    vf inv_izz;
    vf inv_k_mot;
    vf ext_fx, ext_fy, ext_fz;   // world frame, N
    vf ext_tx, ext_ty, ext_tz;   // body frame, N m
} Paramsv;

typedef struct {
    Vec3v vel;
    Vec3v v_dot;
    Quatv q_dot;
    Vec3v w_dot;
    vf rpm_dot[4];
} StateDerivativev;

// math

// Portable elementwise ops — clang has __builtin_elementwise_*, nvcc/gcc as host do not.
static inline vf v_max(vf a, vf b) {
    vf out;
    for (int i = 0; i < DRONE_LANES; i++) out[i] = a[i] > b[i] ? a[i] : b[i];
    return out;
}
static inline vf v_min(vf a, vf b) {
    vf out;
    for (int i = 0; i < DRONE_LANES; i++) out[i] = a[i] < b[i] ? a[i] : b[i];
    return out;
}
static inline vf v_sqrt(vf a) {
    vf out;
    for (int i = 0; i < DRONE_LANES; i++) out[i] = sqrtf(a[i]);
    return out;
}

static inline Vec3v vadd3(Vec3v a, Vec3v b) { return (Vec3v){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3v vscalmul3(Vec3v a, float b) { return (Vec3v){a.x * b, a.y * b, a.z * b}; }

static inline Quatv vadd_quat(Quatv a, Quatv b) {
    return (Quatv){a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z};
}

static inline Quatv vscalmul_quat(Quatv a, float b) {
    return (Quatv){a.w * b, a.x * b, a.y * b, a.z * b};
}

static inline Quatv vquat_mul(Quatv q1, Quatv q2) {
    return (Quatv){
        q1.w * q2.w - q1.x * q2.x - q1.y * q2.y - q1.z * q2.z,
        q1.w * q2.x + q1.x * q2.w + q1.y * q2.z - q1.z * q2.y,
        q1.w * q2.y - q1.x * q2.z + q1.y * q2.w + q1.z * q2.x,
        q1.w * q2.z + q1.x * q2.y - q1.y * q2.x + q1.z * q2.w,
    };
}

static inline void vquat_normalize(Quatv* q) {
    vf n2 = q->w * q->w + q->x * q->x + q->y * q->y + q->z * q->z;
    vf n = v_sqrt(n2);
    for (int i = 0; i < DRONE_LANES; i++) {
        if (!(n[i] > 1e-8f)) {
            q->w[i] = 1.0f;
            q->x[i] = 0.0f;
            q->y[i] = 0.0f;
            q->z[i] = 0.0f;
        } else {
            q->w[i] /= n[i];
            q->x[i] /= n[i];
            q->y[i] /= n[i];
            q->z[i] /= n[i];
        }
    }
}

static inline vf vclampf(vf v, vf lo, vf hi) {
    return v_min(v_max(v, lo), hi);
}

static inline void vclamp3(Vec3v* v, vf lo, vf hi) {
    v->x = vclampf(v->x, lo, hi);
    v->y = vclampf(v->y, lo, hi);
    v->z = vclampf(v->z, lo, hi);
}

static inline vf vrpm_hover(const Paramsv* p) {
    return v_sqrt((p->mass * p->gravity) / (4.0f * p->k_thrust));
}

static inline vf vrpm_min_for_centered_hover(const Paramsv* p) {
    vf min_rpm = 2.0f * vrpm_hover(p) - p->max_rpm;
    return v_min(v_max(min_rpm, (vf){0}), p->max_rpm);
}

// dynamics

static inline void compute_derivatives(Statev* state, const Paramsv* params, const vf* target_rpms,
                                       StateDerivativev* d) {
    for (int i = 0; i < 4; i++)
        d->rpm_dot[i] = params->inv_k_mot * (target_rpms[i] - state->rpms[i]);

    vf T[4];
    for (int i = 0; i < 4; i++) {
        vf rpm = v_max(state->rpms[i], (vf){0});
        T[i] = params->k_thrust * rpm * rpm;
    }

    vf Tsum = T[0] + T[1] + T[2] + T[3];
    Quatv q = state->quat;
    Vec3v F_prop = {
        Tsum * 2.0f * (q.x * q.z + q.w * q.y),
        Tsum * 2.0f * (q.y * q.z - q.w * q.x),
        Tsum * (q.w * q.w - q.x * q.x - q.y * q.y + q.z * q.z),
    };

    d->vel = state->vel;
    vf vmag = v_sqrt(state->vel.x * state->vel.x + state->vel.y * state->vel.y + state->vel.z * state->vel.z);
    vf drag = params->b_drag + params->b_drag2 * vmag;
    d->v_dot = (Vec3v){
        (F_prop.x - drag * state->vel.x + params->ext_fx) * params->inv_mass,
        (F_prop.y - drag * state->vel.y + params->ext_fy) * params->inv_mass,
        ((F_prop.z - drag * state->vel.z + params->ext_fz) * params->inv_mass) - params->gravity,
    };

    Quatv omega_q = (Quatv){(vf){0}, state->omega.x, state->omega.y, state->omega.z};
    d->q_dot = vscalmul_quat(vquat_mul(state->quat, omega_q), 0.5f);

    vf af = params->arm_len * 0.70710678f; // 1/sqrt(2)
    Vec3v tau_prop = {
        af * ((T[2] + T[3]) - (T[0] + T[1])),
        af * ((T[1] + T[2]) - (T[0] + T[3])),
        params->k_drag * (-T[0] + T[1] - T[2] + T[3]),
    };
    Vec3v tau_aero = {
        -params->k_ang_damp * state->omega.x,
        -params->k_ang_damp * state->omega.y,
        -params->k_ang_damp * state->omega.z,
    };
    Vec3v tau_iner = {
        (params->iyy - params->izz) * state->omega.y * state->omega.z,
        (params->izz - params->ixx) * state->omega.z * state->omega.x,
        (params->ixx - params->iyy) * state->omega.x * state->omega.y,
    };

    d->w_dot = (Vec3v){
        (tau_prop.x + tau_aero.x + tau_iner.x + params->ext_tx) * params->inv_ixx,
        (tau_prop.y + tau_aero.y + tau_iner.y + params->ext_ty) * params->inv_iyy,
        (tau_prop.z + tau_aero.z + tau_iner.z + params->ext_tz) * params->inv_izz,
    };
}

static inline void step(Statev* s, StateDerivativev* d, float dt, Statev* out) {
    out->pos = vadd3(s->pos, vscalmul3(d->vel, dt));
    out->vel = vadd3(s->vel, vscalmul3(d->v_dot, dt));
    out->quat = vadd_quat(s->quat, vscalmul_quat(d->q_dot, dt));
    out->omega = vadd3(s->omega, vscalmul3(d->w_dot, dt));
    for (int i = 0; i < 4; i++)
        out->rpms[i] = s->rpms[i] + d->rpm_dot[i] * dt;
    vquat_normalize(&out->quat);
}

static inline void rk2_step(Statev* state, const Paramsv* params, const vf* target_rpms, float dt) {
    StateDerivativev k1, k2;
    Statev mid;

    compute_derivatives(state, params, target_rpms, &k1);
    step(state, &k1, dt * 0.5f, &mid);
    compute_derivatives(&mid, params, target_rpms, &k2);
    step(state, &k2, dt, state);
}

static inline void rk4_step(Statev* state, const Paramsv* params, const vf* target_rpms, float dt) {
    StateDerivativev k1, k2, k3, k4;
    Statev tmp;

    compute_derivatives(state, params, target_rpms, &k1);
    step(state, &k1, dt * 0.5f, &tmp);
    compute_derivatives(&tmp, params, target_rpms, &k2);
    step(state, &k2, dt * 0.5f, &tmp);
    compute_derivatives(&tmp, params, target_rpms, &k3);
    step(state, &k3, dt, &tmp);
    compute_derivatives(&tmp, params, target_rpms, &k4);

    float dt6 = dt / 6.0f;

    state->pos.x += (k1.vel.x + 2.0f * k2.vel.x + 2.0f * k3.vel.x + k4.vel.x) * dt6;
    state->pos.y += (k1.vel.y + 2.0f * k2.vel.y + 2.0f * k3.vel.y + k4.vel.y) * dt6;
    state->pos.z += (k1.vel.z + 2.0f * k2.vel.z + 2.0f * k3.vel.z + k4.vel.z) * dt6;

    state->vel.x += (k1.v_dot.x + 2.0f * k2.v_dot.x + 2.0f * k3.v_dot.x + k4.v_dot.x) * dt6;
    state->vel.y += (k1.v_dot.y + 2.0f * k2.v_dot.y + 2.0f * k3.v_dot.y + k4.v_dot.y) * dt6;
    state->vel.z += (k1.v_dot.z + 2.0f * k2.v_dot.z + 2.0f * k3.v_dot.z + k4.v_dot.z) * dt6;

    state->quat.w += (k1.q_dot.w + 2.0f * k2.q_dot.w + 2.0f * k3.q_dot.w + k4.q_dot.w) * dt6;
    state->quat.x += (k1.q_dot.x + 2.0f * k2.q_dot.x + 2.0f * k3.q_dot.x + k4.q_dot.x) * dt6;
    state->quat.y += (k1.q_dot.y + 2.0f * k2.q_dot.y + 2.0f * k3.q_dot.y + k4.q_dot.y) * dt6;
    state->quat.z += (k1.q_dot.z + 2.0f * k2.q_dot.z + 2.0f * k3.q_dot.z + k4.q_dot.z) * dt6;

    state->omega.x += (k1.w_dot.x + 2.0f * k2.w_dot.x + 2.0f * k3.w_dot.x + k4.w_dot.x) * dt6;
    state->omega.y += (k1.w_dot.y + 2.0f * k2.w_dot.y + 2.0f * k3.w_dot.y + k4.w_dot.y) * dt6;
    state->omega.z += (k1.w_dot.z + 2.0f * k2.w_dot.z + 2.0f * k3.w_dot.z + k4.w_dot.z) * dt6;

    for (int i = 0; i < 4; i++) {
        state->rpms[i] += (k1.rpm_dot[i] + 2.0f * k2.rpm_dot[i] + 2.0f * k3.rpm_dot[i] + k4.rpm_dot[i]) * dt6;
    }

    vquat_normalize(&state->quat);
}

// soa access

static inline void set3(Vec3v* v, int l, Vec3 a) { v->x[l] = a.x; v->y[l] = a.y; v->z[l] = a.z; }
static inline Vec3 get3(const Vec3v* v, int l) { return (Vec3){v->x[l], v->y[l], v->z[l]}; }
static inline void setq(Quatv* q, int l, Quat a) { q->w[l] = a.w; q->x[l] = a.x; q->y[l] = a.y; q->z[l] = a.z; }
static inline Quat getq(const Quatv* q, int l) { return (Quat){q->w[l], q->x[l], q->y[l], q->z[l]}; }

// engine

typedef struct {
    int num_drones;
    Statev* state;
    Paramsv* params;
    int integrator;
} Physics;

static inline void physics_init(Physics* phys, int num_drones, int integrator) {
    int num_blocks = (num_drones + DRONE_LANES - 1) / DRONE_LANES;
    phys->num_drones = num_drones;
    phys->integrator = integrator;

    phys->params = (Paramsv*)aligned_alloc(32, num_blocks * sizeof(Paramsv));
    memset(phys->params, 0, num_blocks * sizeof(Paramsv));

    phys->state = (Statev*)aligned_alloc(32, num_blocks * sizeof(Statev));
    memset(phys->state, 0, num_blocks * sizeof(Statev));
    for (int b = 0; b < num_blocks; b++)
        for (int l = 0; l < DRONE_LANES; l++)
            phys->state[b].quat.w[l] = 1.0f;
}

static inline void physics_close(Physics* phys) {
    free(phys->params);
    free(phys->state);
}

static inline void physics_set_drone(Physics* phys, int i, const Params* p, const State* st) {
    int b = i / DRONE_LANES;
    int l = i % DRONE_LANES;

    Paramsv* pv = &phys->params[b];
    pv->mass[l] = p->mass;
    pv->ixx[l] = p->ixx;
    pv->iyy[l] = p->iyy;
    pv->izz[l] = p->izz;
    pv->arm_len[l] = p->arm_len;
    pv->k_thrust[l] = p->k_thrust;
    pv->k_ang_damp[l] = p->k_ang_damp;
    pv->k_drag[l] = p->k_drag;
    pv->b_drag[l] = p->b_drag;
    pv->b_drag2[l] = p->b_drag2;
    pv->gravity[l] = p->gravity;
    pv->max_rpm[l] = p->max_rpm;
    pv->max_vel[l] = p->max_vel;
    pv->max_omega[l] = p->max_omega;
    pv->k_mot[l] = p->k_mot;
    pv->inv_mass[l] = p->inv_mass;
    pv->inv_ixx[l] = p->inv_ixx;
    pv->inv_iyy[l] = p->inv_iyy;
    pv->inv_izz[l] = p->inv_izz;
    pv->inv_k_mot[l] = p->inv_k_mot;
    pv->ext_fx[l] = p->ext_fx;
    pv->ext_fy[l] = p->ext_fy;
    pv->ext_fz[l] = p->ext_fz;
    pv->ext_tx[l] = p->ext_tx;
    pv->ext_ty[l] = p->ext_ty;
    pv->ext_tz[l] = p->ext_tz;

    Statev* sv = &phys->state[b];
    set3(&sv->pos, l, st->pos);
    set3(&sv->vel, l, st->vel);
    setq(&sv->quat, l, st->quat);
    set3(&sv->omega, l, st->omega);
    for (int k = 0; k < 4; k++) sv->rpms[k][l] = st->rpms[k];
}

// Change the thrust coefficient of one drone mid-episode (battery sag drift).
static inline void physics_set_k_thrust(Physics* phys, int i, float k_thrust) {
    phys->params[i / DRONE_LANES].k_thrust[i % DRONE_LANES] = k_thrust;
}

static inline void physics_set_ext_force(Physics* phys, int i, float fx, float fy, float fz) {
    Paramsv* pv = &phys->params[i / DRONE_LANES];
    int l = i % DRONE_LANES;
    pv->ext_fx[l] = fx;
    pv->ext_fy[l] = fy;
    pv->ext_fz[l] = fz;
}

static inline State physics_get_state(const Physics* phys, int i) {
    const Statev* sv = &phys->state[i / DRONE_LANES];
    int l = i % DRONE_LANES;
    State st;
    st.pos = get3(&sv->pos, l);
    st.vel = get3(&sv->vel, l);
    st.quat = getq(&sv->quat, l);
    st.omega = get3(&sv->omega, l);
    for (int k = 0; k < 4; k++) st.rpms[k] = sv->rpms[k][l];
    return st;
}

static inline void physics_step(Physics* phys, float* actions) {
    for (int base = 0; base < phys->num_drones; base += DRONE_LANES) {
        int lanes = phys->num_drones - base;
        if (lanes > DRONE_LANES) lanes = DRONE_LANES;

        Statev* s = &phys->state[base / DRONE_LANES];
        const Paramsv* p = &phys->params[base / DRONE_LANES];

        vf act[4];
        for (int l = 0; l < DRONE_LANES; l++) {
            int idx = base + (l < lanes ? l : 0);
            float* a = &actions[4 * idx];
            clamp4(a, -1.0f, 1.0f);
            for (int k = 0; k < 4; k++) act[k][l] = a[k];
        }

        vf min_rpm = vrpm_min_for_centered_hover(p);
        vf target_rpms[4];
        for (int k = 0; k < 4; k++) {
            vf u = (act[k] + 1.0f) * 0.5f;
            target_rpms[k] = min_rpm + u * (p->max_rpm - min_rpm);
        }

        for (int sub = 0; sub < ACTION_SUBSTEPS; sub++) {
            if (phys->integrator == INTEGRATOR_RK2) {
                rk2_step(s, p, target_rpms, DT);
            } else {
                rk4_step(s, p, target_rpms, DT);
            }
        
            vclamp3(&s->vel, -p->max_vel, p->max_vel);
            vclamp3(&s->omega, -p->max_omega, p->max_omega);
        
            for (int k = 0; k < 4; k++) {
                s->rpms[k] = vclampf(s->rpms[k], (vf){0}, p->max_rpm);
            }
        }
    }
}

// CTBR: collective thrust + body rates, the interface of a Betaflight-style flight
// controller. The policy outputs [thrust, roll rate, pitch rate, yaw rate] in [-1, 1];
// a rate controller runs at the physics rate (every DT) and mixes into per-motor
// thrust. It uses the airframe's NOMINAL constants, while the simulated drone is
// domain-randomized around them, like real firmware.
//
// thrust: 0 = hover (nominal m*g), +1 = all motors at max_rpm, -1 = zero thrust.
// rates:  +-1 = +-max_rate rad/s.

typedef struct {
    float mass, ixx, iyy, izz, arm_len, k_thrust, k_drag, max_rpm;
    float max_rate;   // rad/s at action +-1
    float kp;         // 1/s: angular accel per rad/s of rate error
    float ki;         // 1/s^2
    float kd;         // dimensionless, D on measured rate
    float i_limit;    // rad/s*s, integrator clamp
    float idle_frac;  // minimum motor RPM as a fraction of max_rpm (ESC idle)
    // Optional (0 = off): cap on collective thrust in units of m*g, so action +1 means
    // max_thrust_ratio * m g instead of all motors at max_rpm.
    float max_thrust_ratio;
    // Optional (0 or 1 = exact): thrust curve error. The thrust the drone produces is
    // t_hover * (requested / t_hover)^thrust_curve, like a wrong throttle->thrust model.
    float thrust_curve;
} CtbrConfig;

// Per-drone controller memory (integrator and previous measured rate), SoA like Statev.
typedef struct {
    vf ix, iy, iz;
    vf pwx, pwy, pwz;
} CtbrStatev;

static inline CtbrStatev* ctbr_alloc(int num_drones) {
    int num_blocks = (num_drones + DRONE_LANES - 1) / DRONE_LANES;
    CtbrStatev* c = (CtbrStatev*)aligned_alloc(32, num_blocks * sizeof(CtbrStatev));
    memset(c, 0, num_blocks * sizeof(CtbrStatev));
    return c;
}

static inline void ctbr_reset_drone(CtbrStatev* c, int i, Vec3 omega) {
    CtbrStatev* cb = &c[i / DRONE_LANES];
    int l = i % DRONE_LANES;
    cb->ix[l] = 0.0f;
    cb->iy[l] = 0.0f;
    cb->iz[l] = 0.0f;
    cb->pwx[l] = omega.x;
    cb->pwy[l] = omega.y;
    cb->pwz[l] = omega.z;
}

static inline float ctbr_clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// One controller update for one drone: action + measured rate -> 4 target RPMs.
// Motor layout and torque signs match compute_derivatives().
static inline void ctbr_motor_rpms(const CtbrConfig* cfg, const float a[4],
        float wx, float wy, float wz, float* ix, float* iy, float* iz,
        float* pwx, float* pwy, float* pwz, float out_rpm[4]) {
    float t_hover = cfg->mass * BASE_GRAVITY;
    float t_motor_max = cfg->k_thrust * cfg->max_rpm * cfg->max_rpm;
    float t_motor_min = cfg->k_thrust * (cfg->idle_frac * cfg->max_rpm) * (cfg->idle_frac * cfg->max_rpm);
    float t_max = 4.0f * t_motor_max;
    if (cfg->max_thrust_ratio > 0.0f && cfg->max_thrust_ratio * t_hover < t_max)
        t_max = cfg->max_thrust_ratio * t_hover;
    float thrust = a[0] >= 0.0f ? t_hover + a[0] * (t_max - t_hover) : t_hover * (1.0f + a[0]);
    if (cfg->thrust_curve > 0.0f && cfg->thrust_curve != 1.0f && thrust > 0.0f)
        thrust = t_hover * powf(thrust / t_hover, cfg->thrust_curve);

    float ex = a[1] * cfg->max_rate - wx;
    float ey = a[2] * cfg->max_rate - wy;
    float ez = a[3] * cfg->max_rate - wz;
    *ix = ctbr_clampf(*ix + ex * DT, -cfg->i_limit, cfg->i_limit);
    *iy = ctbr_clampf(*iy + ey * DT, -cfg->i_limit, cfg->i_limit);
    *iz = ctbr_clampf(*iz + ez * DT, -cfg->i_limit, cfg->i_limit);
    float dwx = (wx - *pwx) / DT, dwy = (wy - *pwy) / DT, dwz = (wz - *pwz) / DT;
    *pwx = wx; *pwy = wy; *pwz = wz;

    // Desired angular acceleration -> torque with nominal inertia + gyroscopic feedforward.
    float alx = cfg->kp * ex + cfg->ki * *ix - cfg->kd * dwx;
    float aly = cfg->kp * ey + cfg->ki * *iy - cfg->kd * dwy;
    float alz = cfg->kp * ez + cfg->ki * *iz - cfg->kd * dwz;
    float tx = cfg->ixx * alx - (cfg->iyy - cfg->izz) * wy * wz;
    float ty = cfg->iyy * aly - (cfg->izz - cfg->ixx) * wz * wx;
    float tz = cfg->izz * alz - (cfg->ixx - cfg->iyy) * wx * wy;

    // Invert the mixer: tau_x = af*(T2+T3-T0-T1), tau_y = af*(T1+T2-T0-T3),
    // tau_z = k_drag*(-T0+T1-T2+T3), thrust = sum(T).
    float af = cfg->arm_len * 0.70710678f;
    float ra = tx / af, rb = ty / af, rc = tz / cfg->k_drag;
    float T[4] = {
        0.25f * (thrust - ra - rb - rc),
        0.25f * (thrust - ra + rb + rc),
        0.25f * (thrust + ra + rb - rc),
        0.25f * (thrust + ra - rb + rc),
    };

    // Airmode-style desaturation: shift all motors together to keep the torque
    // (attitude authority) and give up collective thrust first; if the spread itself
    // exceeds the motor range, scale the torque part down.
    float lo = T[0], hi = T[0];
    for (int k = 1; k < 4; k++) {
        lo = T[k] < lo ? T[k] : lo;
        hi = T[k] > hi ? T[k] : hi;
    }
    float span = hi - lo, range = t_motor_max - t_motor_min;
    if (span > range) {
        float mean = 0.25f * (T[0] + T[1] + T[2] + T[3]);
        float s = range / span;
        for (int k = 0; k < 4; k++) T[k] = mean + (T[k] - mean) * s;
        lo = mean + (lo - mean) * s;
        hi = mean + (hi - mean) * s;
    }
    float shift = 0.0f;
    if (hi > t_motor_max) shift = t_motor_max - hi;
    if (lo + shift < t_motor_min) shift = t_motor_min - lo;
    for (int k = 0; k < 4; k++) {
        float t = ctbr_clampf(T[k] + shift, t_motor_min, t_motor_max);
        out_rpm[k] = sqrtf(t / cfg->k_thrust);
    }
}

// cfgs[i] is drone i's controller config (per-drone randomization of gains/thrust).
static inline void physics_step_ctbr(Physics* phys, float* actions, CtbrStatev* ctrl,
        const CtbrConfig* cfgs) {
    for (int base = 0; base < phys->num_drones; base += DRONE_LANES) {
        int lanes = phys->num_drones - base;
        if (lanes > DRONE_LANES) lanes = DRONE_LANES;

        Statev* s = &phys->state[base / DRONE_LANES];
        const Paramsv* p = &phys->params[base / DRONE_LANES];
        CtbrStatev* c = &ctrl[base / DRONE_LANES];

        float act[DRONE_LANES][4];
        for (int l = 0; l < DRONE_LANES; l++) {
            int idx = base + (l < lanes ? l : 0);
            float* a = &actions[4 * idx];
            clamp4(a, -1.0f, 1.0f);
            for (int k = 0; k < 4; k++) act[l][k] = a[k];
        }

        for (int sub = 0; sub < ACTION_SUBSTEPS; sub++) {
            vf target_rpms[4];
            for (int l = 0; l < DRONE_LANES; l++) {
                // Vector lanes are not addressable: copy controller memory out and back.
                float rpm[4];
                float ix = c->ix[l], iy = c->iy[l], iz = c->iz[l];
                float pwx = c->pwx[l], pwy = c->pwy[l], pwz = c->pwz[l];
                const CtbrConfig* cfg = &cfgs[base + (l < lanes ? l : 0)];
                ctbr_motor_rpms(cfg, act[l], s->omega.x[l], s->omega.y[l], s->omega.z[l],
                    &ix, &iy, &iz, &pwx, &pwy, &pwz, rpm);
                c->ix[l] = ix; c->iy[l] = iy; c->iz[l] = iz;
                c->pwx[l] = pwx; c->pwy[l] = pwy; c->pwz[l] = pwz;
                for (int k = 0; k < 4; k++) target_rpms[k][l] = rpm[k];
            }

            if (phys->integrator == INTEGRATOR_RK2) {
                rk2_step(s, p, target_rpms, DT);
            } else {
                rk4_step(s, p, target_rpms, DT);
            }

            vclamp3(&s->vel, -p->max_vel, p->max_vel);
            vclamp3(&s->omega, -p->max_omega, p->max_omega);

            for (int k = 0; k < 4; k++) {
                s->rpms[k] = vclampf(s->rpms[k], (vf){0}, p->max_rpm);
            }
        }
    }
}

// Betaflight ANGLE mode: a[0] = collective thrust, a[1] = roll angle (+-angle_limit_rad),
// a[2] = pitch angle (+-angle_limit_rad), a[3] = yaw rate (+-max_rate). Uses FLU Euler
// ZYX (+roll = roll right, +pitch = nose down) matching ground/sitl/sim.py, feeding the
// inner CTBR rate loop at the 500 Hz physics rate.
static inline void physics_step_angle(Physics* phys, float* actions, CtbrStatev* ctrl,
        const CtbrConfig* cfgs, float angle_limit_rad, float angle_kp) {
    for (int base = 0; base < phys->num_drones; base += DRONE_LANES) {
        int lanes = phys->num_drones - base;
        if (lanes > DRONE_LANES) lanes = DRONE_LANES;

        Statev* s = &phys->state[base / DRONE_LANES];
        const Paramsv* p = &phys->params[base / DRONE_LANES];
        CtbrStatev* c = &ctrl[base / DRONE_LANES];

        float act[DRONE_LANES][4];
        for (int l = 0; l < DRONE_LANES; l++) {
            int idx = base + (l < lanes ? l : 0);
            float* a = &actions[4 * idx];
            clamp4(a, -1.0f, 1.0f);
            for (int k = 0; k < 4; k++) act[l][k] = a[k];
        }

        for (int sub = 0; sub < ACTION_SUBSTEPS; sub++) {
            vf target_rpms[4];
            for (int l = 0; l < DRONE_LANES; l++) {
                float qw = s->quat.w[l], qx = s->quat.x[l];
                float qy = s->quat.y[l], qz = s->quat.z[l];
                float r20 = 2.0f * (qx * qz - qw * qy);
                float r21 = 2.0f * (qy * qz + qw * qx);
                float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);
                float pitch = -asinf(ctbr_clampf(r20, -1.0f, 1.0f));
                float roll = atan2f(r21, r22);

                const CtbrConfig* cfg = &cfgs[base + (l < lanes ? l : 0)];
                float wx_des = angle_kp * (act[l][1] * angle_limit_rad - roll);
                float wy_des = angle_kp * (act[l][2] * angle_limit_rad - pitch);
                float rate_act[4] = {
                    act[l][0],
                    ctbr_clampf(wx_des / cfg->max_rate, -1.0f, 1.0f),
                    ctbr_clampf(wy_des / cfg->max_rate, -1.0f, 1.0f),
                    act[l][3],
                };

                float rpm[4];
                float ix = c->ix[l], iy = c->iy[l], iz = c->iz[l];
                float pwx = c->pwx[l], pwy = c->pwy[l], pwz = c->pwz[l];
                ctbr_motor_rpms(cfg, rate_act, s->omega.x[l], s->omega.y[l], s->omega.z[l],
                    &ix, &iy, &iz, &pwx, &pwy, &pwz, rpm);
                c->ix[l] = ix; c->iy[l] = iy; c->iz[l] = iz;
                c->pwx[l] = pwx; c->pwy[l] = pwy; c->pwz[l] = pwz;
                for (int k = 0; k < 4; k++) target_rpms[k][l] = rpm[k];
            }

            if (phys->integrator == INTEGRATOR_RK2) {
                rk2_step(s, p, target_rpms, DT);
            } else {
                rk4_step(s, p, target_rpms, DT);
            }

            vclamp3(&s->vel, -p->max_vel, p->max_vel);
            vclamp3(&s->omega, -p->max_omega, p->max_omega);

            for (int k = 0; k < 4; k++) {
                s->rpms[k] = vclampf(s->rpms[k], (vf){0}, p->max_rpm);
            }
        }
    }
}
