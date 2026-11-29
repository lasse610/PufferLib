"""Independent MuJoCo 4.0 furnished-apartment tinywhoop world (true blind sim-to-sim test).

Completely separate physics engine and 3D OpenGL PBR renderer from ocean/drone/physics.h:
- Independent 500 Hz MuJoCo RK4 rigid-body + contact/bounce solver
- Hidden realistic tinywhoop aerodynamics NOT in physics.h:
  * asymmetric ESC motor spin-up vs spin-down time constants (25 ms up / 42 ms down)
  * anisotropic body-frame quadratic duct drag (Cd_xy ~ 0.0045, Cd_z ~ 0.009) + linear rotor drag
  * blade-flapping aerodynamic pitch-up/roll moments proportional to body airspeed
  * ground effect (+22% thrust near floor z < 0.35 m)
  * OU indoor turbulence gusts, battery sag, non-linear throttle curve, shifted CoM
  * Betaflight PID rate loop with I-term + iterm_relax + RC smoothing
  * solid 3D gate-frame & furniture contacts (real physical crashes/bounces!)
- Real 3D OpenGL PBR furnished apartment:
  * textured specular hardwood floor (real OpenGL mirror reflections!)
  * sunlit windows, sofa with colored cushions, coffee table, bookshelf, TV, ceiling lamps, fake frame
  * 6 glowing 3D tubular RGB LED gates with realistic map/lean errors
  * onboard 640x480 wide-angle camera with crooked mount + analog NTSC + AE highlight clipping!
"""

import cv2
import mujoco
import numpy as np

from fpv_sitl.analog_render import GATE_BGR, gate_axes, gate_corners

W, H = 640, 480
FOVY_DEG = 95.0
FY_NOM = (0.5 * H) / np.tan(np.radians(0.5 * FOVY_DEG))
FX_NOM = FY_NOM  # MuJoCo uses square pixels -> HFOV = 111.0 deg for 640x480


def _bgr_to_rgba(bgr, a=1.0, scale=1.0):
    b, g, r = bgr
    return f"{min(1.0, r/255.0*scale):.3f} {min(1.0, g/255.0*scale):.3f} {min(1.0, b/255.0*scale):.3f} {a:.2f}"


def _mat_to_quat_wxyz(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def build_apartment_xml(gates_true, room=(7.0, 6.0, 2.5), mass=0.030, inertia=(1.5e-5, 1.5e-5, 2.6e-5),
                        com_off=(0.0, 0.0, 0.0), cam_pitch_deg=20.0, mount_yaw_deg=0.0, mount_roll_deg=0.0,
                        hard_lighting=False, all_white_gates=False, partition_wall=False):
    hx, hy, hz = 0.5 * room[0], 0.5 * room[1], room[2]

    # Compute onboard camera xyaxes in MuJoCo body FLU frame:
    # MuJoCo camera looks along -Z_cam, +X_cam is image right, +Y_cam is image up!
    # Our FLU body: +x forward, +y left, +z up.
    cp, sp = np.cos(np.radians(cam_pitch_deg)), np.sin(np.radians(cam_pitch_deg))
    cy, sy = np.cos(np.radians(mount_yaw_deg)), np.sin(np.radians(mount_yaw_deg))
    cr, sr = np.cos(np.radians(mount_roll_deg)), np.sin(np.radians(mount_roll_deg))
    # Rotate body axes by mount_yaw about body z, then pitch upward by cam_pitch, then mount_roll about optical axis
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    cam_fwd = Rz @ np.array([cp, 0.0, sp])
    cam_right = Rz @ np.array([0.0, -1.0, 0.0])
    cam_up = Rz @ np.array([-sp, 0.0, cp])
    # Roll about optical axis (cam_fwd): matches fpv_project_point roll sign
    cam_right_r = cr * cam_right - sr * (-cam_up)
    cam_up_r = cr * cam_up - sr * cam_right
    xyaxes = f"{cam_right_r[0]:.5f} {cam_right_r[1]:.5f} {cam_right_r[2]:.5f} {cam_up_r[0]:.5f} {cam_up_r[1]:.5f} {cam_up_r[2]:.5f}"

    gate_xml = []
    for gid, g in enumerate(gates_true):
        cc = gate_corners(g["pos"], g["normal"], g["radius"], g.get("roll", 0.0))
        col_rgba = "0.96 0.96 0.96 1.0" if all_white_gates else _bgr_to_rgba(GATE_BGR[gid % len(GATE_BGR)], 1.0, 1.0)
        # 4 physical 3D tubular bars (bar radius = 0.022 m -> clear inner opening ~0.656 m)
        bar_r = 0.022
        # Top (0-1), Right (1-2), Left (3-0) in RGB color; Bottom (2-3) in bright white!
        bars = [
            (cc[0], cc[1], col_rgba, f"g{gid}_top"),
            (cc[1], cc[2], col_rgba, f"g{gid}_right"),
            (cc[3], cc[0], col_rgba, f"g{gid}_left"),
            (cc[2], cc[3], "0.96 0.97 0.99 1.0", f"g{gid}_bot"),
        ]
        for a, b, rgba, bname in bars:
            # Visual glowing bar + physical collision capsule!
            gate_xml.append(
                f'<geom name="{bname}" type="capsule" fromto="{a[0]:.4f} {a[1]:.4f} {a[2]:.4f} '
                f'{b[0]:.4f} {b[1]:.4f} {b[2]:.4f}" size="{bar_r}" rgba="{rgba}" '
                f'material="led_mat" contype="1" conaffinity="1"/>'
            )
        # Thin dark support legs down to the floor so gates look physically real (visual only)
        for leg_i, pt in enumerate([cc[2], cc[3]]):
            if pt[2] > 0.05:
                gate_xml.append(
                    f'<geom name="g{gid}_leg{leg_i}" type="capsule" fromto="{pt[0]:.4f} {pt[1]:.4f} 0.0 '
                    f'{pt[0]:.4f} {pt[1]:.4f} {pt[2]:.4f}" size="0.012" rgba="0.12 0.12 0.14 1.0" '
                    f'contype="0" conaffinity="0"/>'
                )

    wall_rgb = "0.66 0.65 0.62 1.0" if hard_lighting else "0.28 0.29 0.31 1.0"
    amb_rgb = "0.52 0.52 0.50" if hard_lighting else "0.18 0.19 0.21"
    diff_rgb = "0.68 0.66 0.62" if hard_lighting else "0.35 0.35 0.35"
    ceil_rgb = "0.72 0.72 0.70 1" if hard_lighting else "0.24 0.24 0.26 1"
    floor_rgb1 = "0.52 0.38 0.26" if hard_lighting else "0.24 0.17 0.12"
    floor_rgb2 = "0.45 0.32 0.22" if hard_lighting else "0.20 0.14 0.10"
    extra_clutter = ""
    if hard_lighting:
        # Bright colored posters, green plant, bright colored rugs/cushions (HSV nightmares!)
        extra_clutter = f"""
    <geom name="poster_red" type="box" pos="{hx - 0.015:.3f} -2.1 1.55" size="0.01 0.32 0.32" rgba="0.92 0.12 0.12 1" contype="0" conaffinity="0"/>
    <geom name="poster_grn" type="box" pos="{-hx + 0.015:.3f} 0.4 1.50" size="0.01 0.30 0.30" rgba="0.15 0.88 0.18 1" contype="0" conaffinity="0"/>
    <geom name="poster_blu" type="box" pos="1.5 {hy - 0.015:.3f} 1.55" size="0.34 0.01 0.28" rgba="0.12 0.28 0.94 1" contype="0" conaffinity="0"/>
    <geom name="poster_yel" type="box" pos="-1.7 {-hy + 0.015:.3f} 1.50" size="0.32 0.01 0.30" rgba="0.95 0.86 0.10 1" contype="0" conaffinity="0"/>
    <geom name="rug_cyn" type="box" pos="0.0 0.0 0.005" size="0.95 0.70 0.005" rgba="0.18 0.75 0.82 1" contype="0" conaffinity="0"/>
"""

    if partition_wall:
        # Solid central room-divider wall / pillar (creates real doorway occlusions between room halves!)
        extra_clutter += f"""
    <geom name="center_partition" type="box" pos="0.0 0.0 {0.5 * hz:.3f}" size="0.48 0.14 {0.5 * hz:.3f}" rgba="{wall_rgb}" contype="1" conaffinity="1"/>
    <geom name="partition_art" type="box" pos="0.0 0.148 1.35" size="0.30 0.008 0.30" rgba="0.85 0.25 0.20 1" contype="0" conaffinity="0"/>
"""

    xml = f"""<mujoco model="apartment_whoop">
  <option timestep="0.002" integrator="RK4" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="{W}" offheight="{H}"/>
    <headlight ambient="{amb_rgb}" diffuse="{diff_rgb}" specular="0.25 0.25 0.25"/>
    <quality shadowsize="1024"/>
  </visual>
  <asset>
    <texture name="wood_tex" type="2d" builtin="checker" rgb1="{floor_rgb1}" rgb2="{floor_rgb2}" width="256" height="256"/>
    <material name="wood_floor" texture="wood_tex" texrepeat="12 10" reflectance="0.38" shininess="0.6" specular="0.5"/>
    <material name="wall_mat" rgba="{wall_rgb}" reflectance="0.02" shininess="0.1"/>
    <material name="led_mat" emission="0.95" specular="0.1" shininess="0.1"/>
    <material name="window_mat" rgba="0.94 0.96 1.00 1.0" emission="0.85"/>
    <material name="sofa_mat" rgba="0.22 0.25 0.32 1.0"/>
    <material name="cushion_r" rgba="0.82 0.15 0.15 1.0"/>
    <material name="cushion_y" rgba="0.88 0.78 0.14 1.0"/>
    <material name="table_mat" rgba="0.38 0.27 0.18 1.0"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.38" dir="0 0 -1" diffuse="0.72 0.70 0.66" specular="0.30 0.30 0.30" castshadow="true"/>
    <light pos="2.0 1.5 2.2" dir="-0.5 -0.3 -1" diffuse="0.45 0.45 0.48"/>

    <!-- Room enclosure: glossy hardwood floor, ceiling, 4 walls -->
    <geom name="floor" type="plane" pos="0 0 0" size="{hx} {hy} 0.1" material="wood_floor"/>
    <geom name="ceiling" type="box" pos="0 0 {hz + 0.05:.3f}" size="{hx} {hy} 0.05" rgba="{ceil_rgb}"/>
    <geom name="wall_px" type="box" pos="{hx + 0.05:.3f} 0 {0.5*hz:.3f}" size="0.05 {hy} {0.5*hz:.3f}" material="wall_mat"/>
    <geom name="wall_nx" type="box" pos="{-hx - 0.05:.3f} 0 {0.5*hz:.3f}" size="0.05 {hy} {0.5*hz:.3f}" material="wall_mat"/>
    <geom name="wall_py" type="box" pos="0 {hy + 0.05:.3f} {0.5*hz:.3f}" size="{hx} 0.05 {0.5*hz:.3f}" material="wall_mat"/>
    <geom name="wall_ny" type="box" pos="0 {-hy - 0.05:.3f} {0.5*hz:.3f}" size="{hx} 0.05 {0.5*hz:.3f}" material="wall_mat"/>
    {extra_clutter}

    <!-- Sunlit apartment windows (bright daylight clutter!) -->
    <geom name="win_1" type="box" pos="{hx - 0.01:.3f} 0.9 1.45" size="0.015 0.65 0.55" material="window_mat" contype="0" conaffinity="0"/>
    <geom name="win_2" type="box" pos="{-hx + 0.01:.3f} -0.8 1.45" size="0.015 0.60 0.50" material="window_mat" contype="0" conaffinity="0"/>

    <!-- Real apartment furniture pushed near walls (outside racing lane, real visual clutter!) -->
    <geom name="sofa_base" type="box" pos="0.0 {hy - 0.38:.3f} 0.22" size="1.10 0.36 0.22" material="sofa_mat"/>
    <geom name="sofa_back" type="box" pos="0.0 {hy - 0.08:.3f} 0.52" size="1.10 0.08 0.32" material="sofa_mat"/>
    <geom name="pillow_1" type="box" pos="-0.65 {hy - 0.25:.3f} 0.52" size="0.18 0.09 0.16" material="cushion_r" contype="0" conaffinity="0"/>
    <geom name="pillow_2" type="box" pos="0.60 {hy - 0.25:.3f} 0.52" size="0.18 0.09 0.16" material="cushion_y" contype="0" conaffinity="0"/>
    <geom name="tv_screen" type="box" pos="0.0 {-hy + 0.03:.3f} 1.15" size="0.58 0.02 0.34" rgba="0.72 0.76 0.84 1" material="window_mat" contype="0" conaffinity="0"/>
    <geom name="tv_stand" type="box" pos="0.0 {-hy + 0.22:.3f} 0.24" size="0.75 0.20 0.24" material="table_mat"/>
    <geom name="bookshelf" type="box" pos="{-hx + 0.18:.3f} 1.55 0.90" size="0.16 0.45 0.90" material="table_mat"/>
    <geom name="coffee_tbl" type="box" pos="0.0 0.0 0.18" size="0.45 0.30 0.03" material="table_mat" contype="0" conaffinity="0"/>
    <geom name="ceiling_lamp" type="cylinder" pos="0.0 0.0 {hz - 0.03:.3f}" size="0.22 0.02" rgba="0.95 0.94 0.88 1" material="led_mat" contype="0" conaffinity="0"/>

    <!-- Adversarial white square wall frame (fake gate clutter!) -->
    <geom name="fake_t" type="capsule" fromto="{hx - 0.03:.3f} -1.4 1.55 {hx - 0.03:.3f} -0.7 1.55" size="0.02" rgba="0.88 0.90 0.92 1" material="window_mat" contype="0" conaffinity="0"/>
    <geom name="fake_b" type="capsule" fromto="{hx - 0.03:.3f} -1.4 0.85 {hx - 0.03:.3f} -0.7 0.85" size="0.02" rgba="0.88 0.90 0.92 1" material="window_mat" contype="0" conaffinity="0"/>
    <geom name="fake_l" type="capsule" fromto="{hx - 0.03:.3f} -1.4 0.85 {hx - 0.03:.3f} -1.4 1.55" size="0.02" rgba="0.88 0.90 0.92 1" material="window_mat" contype="0" conaffinity="0"/>
    <geom name="fake_r" type="capsule" fromto="{hx - 0.03:.3f} -0.7 0.85 {hx - 0.03:.3f} -0.7 1.55" size="0.02" rgba="0.88 0.90 0.92 1" material="window_mat" contype="0" conaffinity="0"/>

    <!-- Spectator 3rd-person corner camera -->
    <camera name="spectator" pos="{-hx + 0.35:.2f} {-hy + 0.35:.2f} {hz - 0.30:.2f}" xyaxes="0.70 -0.71 0.00 0.25 0.25 0.93" fovy="70"/>

    <!-- 6 Glowing RGB LED Racing Gates (physical 3D collision capsules!) -->
    {''.join(gate_xml)}

    <!-- 65 mm Tinywhoop Rigid Body -->
    <body name="whoop" pos="0 0 0.15">
      <freejoint name="whoop_free"/>
      <inertial pos="{com_off[0]:.5f} {com_off[1]:.5f} {com_off[2]:.5f}" mass="{mass:.5f}" diaginertia="{inertia[0]:.7f} {inertia[1]:.7f} {inertia[2]:.7f}"/>
      <geom name="whoop_frame" type="cylinder" size="0.048 0.016" rgba="0.15 0.85 0.95 1" contype="1" conaffinity="1"/>
      <geom name="whoop_nose" type="box" pos="0.035 0 0.01" size="0.012 0.012 0.01" rgba="1 0.2 0.2 1" contype="0" conaffinity="0"/>
      <camera name="fpv" pos="0.025 0 0.012" xyaxes="{xyaxes}" fovy="{FOVY_DEG}"/>
    </body>
  </worldbody>
</mujoco>"""
    return xml


class MuJoCoWhoopWorld:
    """Black-box MuJoCo tinywhoop simulator with hidden real-world aerodynamics & PBR camera."""

    def __init__(self, gates_true, seed=0, room=(7.0, 6.0, 2.5), analog_fx=True, hard_lighting=False,
                 all_white_gates=False, monochrome=False, brutal_analog=False, partition_wall=False):
        self.rng = np.random.default_rng(seed)
        self.room = room
        self.gates_true = gates_true
        self.analog_fx = analog_fx
        self.hard_lighting = hard_lighting
        self.all_white_gates = all_white_gates
        self.monochrome = monochrome
        self.brutal_analog = brutal_analog
        self._agc_luma = 128.0
        # Real 140-deg tinywhoop lens barrel distortion coefficients (only active when brutal_analog=True!)
        self.k_dist = np.array([-0.26, 0.07, 0.0, 0.0], dtype=np.float64) if brutal_analog else None
        self._dist_map_x = self._dist_map_y = None
        if brutal_analog:
            K = np.array([[FX_NOM, 0.0, 0.5 * W], [0.0, FY_NOM, 0.5 * H], [0.0, 0.0, 1.0]], dtype=np.float64)
            # Precompute forward-distortion remap LUT: distorted pixel (u,v) -> pinhole source (x,y)!
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
            pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
            und = cv2.undistortPoints(pts, K, self.k_dist, P=K).reshape(H, W, 2)
            self._dist_map_x = und[:, :, 0].astype(np.float32)
            self._dist_map_y = und[:, :, 1].astype(np.float32)

        # Hidden airframe physics (unknown to our EKF & policy!)
        self.mass = 0.030 * float(self.rng.uniform(0.90, 1.10))
        self.inertia = np.array([1.5e-5, 1.5e-5, 2.6e-5]) * self.rng.uniform(0.88, 1.12, 3)
        self.inertia[2] = min(self.inertia[2], 0.95 * (self.inertia[0] + self.inertia[1]))
        self.com_off = self.rng.uniform(-0.002, 0.002, 3)
        self.arm_len = 0.0375 * float(self.rng.uniform(0.95, 1.05))
        self.k_thrust = 1.38e-10 * float(self.rng.uniform(0.90, 1.10))
        self.k_yaw = 0.006 * float(self.rng.uniform(0.90, 1.10))
        self.max_rpm = 45000.0
        self.tau_up = float(self.rng.uniform(0.022, 0.032))     # fast spin-up
        self.tau_down = float(self.rng.uniform(0.036, 0.050))   # slower spin-down (asymmetric ESC!)

        # Hidden aerodynamics NOT in ocean/drone/physics.h:
        self.b_drag_lin = float(self.rng.uniform(0.018, 0.032))       # linear rotor induced drag
        self.cd2_xy = float(self.rng.uniform(0.0025, 0.0050))         # realistic 65mm duct frontal drag
        self.cd2_z = float(self.rng.uniform(0.006, 0.011))            # vertical duct drag
        self.k_flap = float(self.rng.uniform(0.00012, 0.00028))       # blade-flapping pitch-up moment
        self.ge_gain = float(self.rng.uniform(0.15, 0.25))            # ground effect near z < 0.35 m
        self.gust_std = float(self.rng.uniform(0.04, 0.09))           # OU turbulence (g)
        self.gust_f = np.zeros(3)

        # Hidden Betaflight / battery params
        self.sag_start = float(self.rng.uniform(0.90, 1.06))
        self.sag_end = self.sag_start - float(self.rng.uniform(0.01, 0.05))
        self.gamma_true = float(self.rng.uniform(1.80, 2.20))
        self.kp_rate = 60.0 * float(self.rng.uniform(0.85, 1.15))
        self.kd_rate = 1.0 * float(self.rng.uniform(0.85, 1.15))
        self.ki_rate = self.kp_rate * float(self.rng.uniform(6.0, 11.0))
        self.rc_tau = float(self.rng.uniform(0.005, 0.014))
        self.act_delay_ms = float(self.rng.uniform(12.0, 20.0))

        # Hidden crooked camera mount
        self.cam_pitch_true = 20.0 + float(self.rng.uniform(-2.0, 2.0))
        self.mount_yaw_true = float(self.rng.normal(0.0, 1.5))
        self.mount_roll_true = float(self.rng.normal(0.0, 1.5))

        xml = build_apartment_xml(
            gates_true, room=room, mass=self.mass, inertia=self.inertia,
            com_off=self.com_off, cam_pitch_deg=self.cam_pitch_true,
            mount_yaw_deg=self.mount_yaw_true, mount_roll_deg=self.mount_roll_true,
            hard_lighting=hard_lighting, all_white_gates=all_white_gates,
            partition_wall=partition_wall,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=H, width=W)
        self.whoop_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "whoop")

        # Internal actuator & Betaflight controller states
        self.rpms = np.full(4, np.sqrt(self.mass * 9.81 / (4.0 * self.k_thrust)), dtype=np.float64)
        self.iterm = np.zeros(3)
        self.prev_w = np.zeros(3)
        self.sp_lpf = np.zeros(2)
        self._prev_field = None

    def close(self):
        self.renderer.close()

    def set_state(self, pos, vel, quat_wxyz, omega):
        self.data.qpos[0:3] = pos
        self.data.qpos[3:7] = quat_wxyz / np.linalg.norm(quat_wxyz)
        self.data.qvel[0:3] = vel
        self.data.qvel[3:6] = omega
        self.iterm[:] = 0.0
        self.prev_w[:] = omega
        self.sp_lpf[:] = 0.0
        self.rpms[:] = np.sqrt(self.mass * 9.81 / (4.0 * self.k_thrust))
        mujoco.mj_forward(self.model, self.data)

    def get_state(self):
        pos = self.data.qpos[0:3].copy()
        quat = self.data.qpos[3:7].copy()
        vel = self.data.qvel[0:3].copy()
        omega = self.data.qvel[3:6].copy()  # MuJoCo freejoint qvel[3:6] is ALREADY in body frame!
        return pos, vel, quat, omega

    def step_2ms(self, cmd_ctbr, twr_cap=2.8, sag=1.0):
        """Step MuJoCo 2 ms with hidden Betaflight PID + asymmetric ESCs + real duct aero."""
        dt = 0.002
        pos, vel_w, quat, omega = self.get_state()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        R = R.reshape(3, 3)  # body -> world

        # 1. Betaflight CTBR PID with iterm_relax + airmode desaturation + non-linear throttle curve
        nom_mass = float(getattr(self, "nom_mass", 0.030))
        nom_k_thrust = float(getattr(self, "nom_k_thrust", 1.38e-10))
        nom_arm = float(getattr(self, "nom_arm", 0.0375))
        t_nom_hover = nom_mass * 9.81
        t_req_ratio = 1.0 + cmd_ctbr[0] * (twr_cap - 1.0) if cmd_ctbr[0] >= 0.0 else (1.0 + cmd_ctbr[0])
        if t_req_ratio > 0.01:
            t_req_ratio = t_req_ratio ** (self.gamma_true / 2.0)
        thrust_req = t_nom_hover * max(0.0, t_req_ratio)

        w_des = cmd_ctbr[1:4] * 10.0
        err = w_des - omega
        # Betaflight iterm_relax on roll & pitch
        alpha_rlx = 1.0 - np.exp(-2.0 * np.pi * 15.0 * dt)
        relax = np.ones(3)
        for k in range(2):
            self.sp_lpf[k] += alpha_rlx * (w_des[k] - self.sp_lpf[k])
            relax[k] = max(0.0, 1.0 - abs(w_des[k] - self.sp_lpf[k]) / np.radians(40.0))
        self.iterm = np.clip(self.iterm + err * relax * dt, -0.3, 0.3)
        dw = (omega - self.prev_w) / dt
        self.prev_w = omega.copy()

        # Nominal Betaflight mixer (uses nominal inertia, like real firmware!)
        nom_I = getattr(self, "nom_I", np.array([1.5e-5, 1.5e-5, 2.6e-5]))
        al = self.kp_rate * err + self.ki_rate * self.iterm - self.kd_rate * dw
        tau_des = nom_I * al - np.cross(omega, nom_I * omega)
        af_nom = nom_arm * 0.70710678
        ra, rb, rc = tau_des[0] / af_nom, tau_des[1] / af_nom, tau_des[2] / 0.006
        T_des = 0.25 * np.array([
            thrust_req - ra - rb - rc,
            thrust_req - ra + rb + rc,
            thrust_req + ra + rb - rc,
            thrust_req + ra - rb + rc,
        ])
        t_mmax = nom_k_thrust * self.max_rpm ** 2
        t_mmin = nom_k_thrust * (0.05 * self.max_rpm) ** 2
        span = T_des.max() - T_des.min()
        if span > (t_mmax - t_mmin):
            mean = T_des.mean()
            T_des = mean + (T_des - mean) * ((t_mmax - t_mmin) / span)
        shift = 0.0
        if T_des.max() > t_mmax:
            shift = t_mmax - T_des.max()
        if T_des.min() + shift < t_mmin:
            shift = t_mmin - T_des.min()
        T_des = np.clip(T_des + shift, t_mmin, t_mmax)
        rpm_tgt = np.sqrt(T_des / nom_k_thrust)

        # 2. Asymmetric ESC motor dynamics (faster spin-up than spin-down!)
        tau_m = np.where(rpm_tgt >= self.rpms, self.tau_up, self.tau_down)
        self.rpms += (rpm_tgt - self.rpms) * np.minimum(1.0, dt / tau_m)

        # 3. True motor forces + ground effect + battery sag
        ge = 1.0 + self.ge_gain * max(0.0, 1.0 - pos[2] / 0.35) ** 2
        T_true = (self.k_thrust * sag * ge) * (self.rpms ** 2)
        F_prop_b = np.array([0.0, 0.0, T_true.sum()])
        af_true = self.arm_len * 0.70710678
        tau_prop_b = np.array([
            af_true * ((T_true[2] + T_true[3]) - (T_true[0] + T_true[1])),
            af_true * ((T_true[1] + T_true[2]) - (T_true[0] + T_true[3])),
            self.k_yaw * (-T_true[0] + T_true[1] - T_true[2] + T_true[3]),
        ])

        # 4. Hidden aerodynamics: anisotropic body-frame quadratic duct drag + blade-flapping pitch-up!
        v_body = R.T @ vel_w
        vm = float(np.linalg.norm(v_body))
        F_drag_b = np.array([
            -(self.b_drag_lin + self.cd2_xy * vm) * v_body[0],
            -(self.b_drag_lin + self.cd2_xy * vm) * v_body[1],
            -(self.b_drag_lin + self.cd2_z * vm) * v_body[2],
        ])
        # Blade flapping pitches nose UP (negative body y) proportional to forward airspeed!
        tau_flap_b = np.array([self.k_flap * v_body[1], -self.k_flap * v_body[0], 0.0])

        # OU indoor gust force
        a_ou = np.exp(-dt / 0.35)
        self.gust_f = a_ou * self.gust_f + np.sqrt(1.0 - a_ou * a_ou) * (self.gust_std * self.mass * 9.81) * self.rng.normal(size=3)

        # Apply world-frame force & torque to MuJoCo body
        F_world = R @ (F_prop_b + F_drag_b) + self.gust_f
        tau_world = R @ (tau_prop_b + tau_flap_b)
        self.data.xfrc_applied[self.whoop_id, 0:3] = F_world
        self.data.xfrc_applied[self.whoop_id, 3:6] = tau_world

        mujoco.mj_step(self.model, self.data)
        return self.data.ncon

    def step_bf_motors_2ms(self, bf_motors_01, max_twr_phys=4.2, sag=1.0):
        """Drive MuJoCo's 4 physical rotors directly from REAL Betaflight SITL motor outputs
        bf_motors_01 = [M1_RR, M2_FR, M3_RL, M4_FL] in [0, 1]. Returns (ncon, f_body_accel)."""
        dt = 0.002
        pos, vel_w, q, _ = self.get_state()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        R = R.reshape(3, 3)

        # Map Betaflight Quad-X [RR, FR, RL, FL] -> MuJoCo [FR, RR, RL, FL]
        u = np.clip([bf_motors_01[1], bf_motors_01[0], bf_motors_01[2], bf_motors_01[3]], 0.0, 1.0)
        # Real 65mm tinywhoop physical max TWR (~4.2g on nominal 0.030 kg mass; zero RPM when disarmed!)
        t_mmax = 0.25 * max_twr_phys * (0.030 * 9.81)
        rpm_max_cap = np.sqrt(t_mmax / 1.38e-10)
        rpm_tgt = np.where(u > 1e-3, rpm_max_cap * (0.04 + 0.96 * u), 0.0)

        tau_m = np.where(rpm_tgt >= self.rpms, self.tau_up, self.tau_down)
        self.rpms += (rpm_tgt - self.rpms) * np.minimum(1.0, dt / tau_m)

        ge = 1.0 + self.ge_gain * max(0.0, 1.0 - pos[2] / 0.35) ** 2
        T_true = (self.k_thrust * sag * ge) * (self.rpms ** 2)
        F_prop_b = np.array([0.0, 0.0, T_true.sum()])
        af_true = self.arm_len * 0.70710678
        tau_prop_b = np.array([
            af_true * ((T_true[2] + T_true[3]) - (T_true[0] + T_true[1])),
            af_true * ((T_true[1] + T_true[2]) - (T_true[0] + T_true[3])),
            self.k_yaw * (-T_true[0] + T_true[1] - T_true[2] + T_true[3]),
        ])

        v_body = R.T @ vel_w
        vm = float(np.linalg.norm(v_body))
        F_drag_b = np.array([
            -(self.b_drag_lin + self.cd2_xy * vm) * v_body[0],
            -(self.b_drag_lin + self.cd2_xy * vm) * v_body[1],
            -(self.b_drag_lin + self.cd2_z * vm) * v_body[2],
        ])
        tau_flap_b = np.array([self.k_flap * v_body[1], -self.k_flap * v_body[0], 0.0])

        a_ou = np.exp(-dt / 0.35)
        self.gust_f = a_ou * self.gust_f + np.sqrt(1.0 - a_ou * a_ou) * (self.gust_std * self.mass * 9.81) * self.rng.normal(size=3)

        F_world = R @ (F_prop_b + F_drag_b) + self.gust_f
        tau_world = R @ (tau_prop_b + tau_flap_b)
        self.data.xfrc_applied[self.whoop_id, 0:3] = F_world
        self.data.xfrc_applied[self.whoop_id, 3:6] = tau_world

        mujoco.mj_step(self.model, self.data)
        # Accelerometer specific force in body FLU frame (hover = [0, 0, +9.81], high-G turn = [0, 0, +25]!)
        f_body = R.T @ (F_world / self.mass)
        if pos[2] <= 0.055 and f_body[2] < 9.81:
            f_body = R.T @ np.array([0.0, 0.0, 9.81])  # floor normal reaction when sitting on ground
        return self.data.ncon, f_body

    def render_fpv(self, omega, data=None):
        """Render 640x480 OpenGL PBR FPV frame + realistic analog 5.8 GHz NTSC post-processing."""
        self.renderer.update_scene(self.data if data is None else data, camera="fpv")
        rgb = self.renderer.render()
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not self.analog_fx:
            return img

        # 1. Optical bloom around bright LEDs + realistic auto-exposure highlight blow-out
        # (in hard_lighting mode, cheap analog AE blows bright LED cores toward pure white!)
        bright = np.where(img > 165, img, 0).astype(np.uint8)
        bloom = cv2.GaussianBlur(bright, (0, 0), 4.0)
        if self.hard_lighting:
            # Blow out bright LED cores toward white (destroys naive HSV saturation masks!)
            max_c = img.max(axis=2, keepdims=True).astype(np.float32)
            over = np.clip((max_c - 185.0) / 70.0, 0.0, 1.0)
            img = np.clip(img.astype(np.float32) * (1.0 - 0.72 * over) + 255.0 * (0.72 * over), 0, 255).astype(np.uint8)
            img = cv2.addWeighted(img, 1.0, bloom, 0.55, 0)
        else:
            img = cv2.addWeighted(img, 1.0, bloom, 0.45, 0)

        # 1b. Real optical 136-deg fisheye lens + 300ms AGC happen BEFORE 480i sensor interlacing!
        if self.brutal_analog:
            cur_luma = float(img.mean())
            self._agc_luma += 0.06 * (cur_luma - self._agc_luma)
            agc_gain = float(np.clip(122.0 / max(self._agc_luma, 35.0), 0.72, 1.45))
            img = np.clip(img.astype(np.float32) * agc_gain, 0, 255).astype(np.uint8)
            img = cv2.remap(img, self._dist_map_x, self._dist_map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # 2. Angular-rate motion blur
        w_mag = float(np.linalg.norm(omega))
        klen = int(min(11, round(w_mag * 1.1)))
        if klen >= 3:
            klen |= 1
            ker = np.zeros((klen, klen), dtype=np.float32)
            ker[klen // 2, :] = 1.0 / klen
            img = cv2.filter2D(img, -1, ker)

        # 3. NTSC horizontal chroma bleed
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 1] = cv2.GaussianBlur(ycrcb[:, :, 1], (7, 1), 0)
        ycrcb[:, :, 2] = cv2.GaussianBlur(ycrcb[:, :, 2], (7, 1), 0)
        img = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

        # 4. 480i interlacing (mix odd scanlines from previous fresh field — AFTER optical fisheye!)
        fresh = img.copy()
        if self._prev_field is not None:
            img[1::2] = self._prev_field[1::2]
        self._prev_field = fresh

        # 5. 5.8 GHz RF noise + occasional tear line + 4% static dropout
        noise = self.rng.normal(0.0, 10.0, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        if self.rng.random() < 0.20:
            y0 = int(self.rng.integers(0, H - 10))
            bh = int(self.rng.integers(2, 8))
            img[y0:y0 + bh] = self.rng.integers(40, 230, (bh, W, 3), dtype=np.uint8)
        if self.rng.random() < 0.04:
            img = self.rng.integers(20, 240, (H, W, 3), dtype=np.uint8)

        # 6. Monochrome / dropped 5.8 GHz colorburst (zero color info!)
        if self.monochrome:
            g_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.cvtColor(g_img, cv2.COLOR_GRAY2BGR)
        return img

    def render_spectator(self):
        self.renderer.update_scene(self.data, camera="spectator")
        return cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
