"""Photorealistic 3D-Scanned Real Apartment FPV Racing Simulator (Meta Replica Dataset + MuJoCo 500 Hz).

Loads a REAL photographed 3D-scanned apartment mesh (`apartment_1.obj` + 2K baked photogrammetry
texture — real sectional sofa, throw pillows, coffee table, potted plant, big-screen TV, sunlit
blinds, ceiling lights, cluttered walls — or any user-supplied Polycam/Scaniverse living-room scan!),
places 6 physical 3D racing gates inside the living room, and tests our full blind stack
(140-deg fisheye + 480i interlacing + 300ms AGC + 100% color-agnostic CornerNet-Geo + 16-state
ES-EKF + F12 ACRO policy — ZERO oracle, ZERO training on Replica!).

Usage (from ground/):
    uv run python replica_sitl/run_replica.py --checkpoint ../checkpoints/... --all-white --brutal-analog --detector geo
"""

import argparse
import ctypes
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import mujoco
import numpy as np

GROUND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GROUND))

from fpv_sitl.analog_render import GATE_BGR, TAN_HFOV2, TAN_VFOV2, gate_corners  # noqa: E402
from fpv_sitl.detector import GateCornerDetector  # noqa: E402
from fpv_sitl.run_sitl import (  # noqa: E402
    _check_gate_cross,
    _load_ekf_lib,
    _quat_to_rpy,
    _rpy_to_quat,
)
from mujoco_sitl.cnn_detector import CnnGateDetector  # noqa: E402
from mujoco_sitl.geo_detector import GeoGateDetector  # noqa: E402
from mujoco_sitl.world import FOVY_DEG, FX_NOM, FY_NOM, H, W, MuJoCoWhoopWorld  # noqa: E402
from policy import Policy  # noqa: E402

REPLICA_DIR = Path("/private/var/folders/c5/53f9jh794xb4gmr2mb02brsc0000gn/T/opencode/replica")

# Exact static 3D furniture boxes in apartment_1.obj living room (cx, cy, cz, hx, hy, hz)
# Used both for MuJoCo solid collision AND (with +-3 cm tape-measure error!) for the 29-D SDF policy.
REPLICA_FURNITURE_BOXES = np.array([
    [ 0.25, 3.92, 0.60, 1.80, 0.54, 0.60],  # sofa_main
    [ 1.62, 2.67, 0.41, 0.48, 0.72, 0.41],  # sofa_chaise
    [-0.11, 2.51, 0.44, 0.48, 0.45, 0.44],  # coffee_tbl
    [ 0.21, 1.02, 0.54, 0.78, 0.21, 0.54],  # tv_console
    [-1.75, 4.05, 0.70, 0.24, 0.24, 0.70],  # side_lamp
    [-3.40, 4.45, 0.95, 0.45, 0.40, 0.95],  # corner_plant
], dtype=np.float32)


def _px_to_ekf_norm(px_corners):
    xn = (px_corners[:, 0] - 0.5 * W) / FX_NOM
    yn = (px_corners[:, 1] - 0.5 * H) / FY_NOM
    return np.column_stack([xn / TAN_HFOV2, yn / TAN_VFOV2]).reshape(-1).astype(np.float32)


def build_replica_living_room_track(rng, track="oval", map_pos_err=0.03, map_ang_err_deg=2.0, gate_roll_err_deg=1.5):
    """Build 6-gate indoor tinywhoop circuits inside Meta Replica apartment_1's real living room:
      - oval:       mid-height sweeping oval (original baseline)
      - floor_oval: realistic floor-standing PVC gates (z = 0.48..0.55m, 1 sofa-height gate)
      - figure8:    true Figure-8 S-turn reversal (left-hand & right-hand loops + height change)
      - hairpin:    concave L-shaped corridor with tight 150-deg hairpins & floor-standing gates
    """
    if track == "floor_oval":
        waypoints = [
            np.array([-2.60, 1.95, 0.50]),  # left open floor
            np.array([-2.35, 3.05, 0.55]),  # left-back open floor (clear of sofa & lamp!)
            np.array([ 0.15, 2.80, 1.52]),  # high over coffee table (30+ cm above sofa!)
            np.array([ 2.65, 3.00, 1.38]),  # right-back open lane (clears chaise & sofa!)
            np.array([ 2.55, 1.62, 0.50]),  # right-front floor
            np.array([-0.55, 1.62, 0.50]),  # front floor in front of TV
        ]
    elif track == "figure8":
        waypoints = [
            np.array([-2.60, 3.35, 0.55]),  # left-back floor-standing
            np.array([ 0.00, 2.60, 1.52]),  # center upper crossing (over coffee table)
            np.array([ 2.65, 1.60, 1.10]),  # right-front (clears sofa chaise cleanly!)
            np.array([ 2.65, 3.45, 1.52]),  # right-back high
            np.array([ 0.50, 1.60, 0.95]),  # front-center (clears coffee table & chaise!)
            np.array([-2.55, 1.62, 0.52]),  # left-front floor-standing
        ]
    elif track == "hairpin":
        waypoints = [
            np.array([-2.60, 1.62, 0.52]),  # left-front floor-standing
            np.array([ 0.10, 1.65, 0.52]),  # front straight floor-standing
            np.array([ 2.60, 1.65, 0.54]),  # right-front floor-standing
            np.array([ 2.65, 3.75, 1.52]),  # right-back climb (30+ cm above sofa!)
            np.array([-0.15, 2.70, 1.48]),  # concave inner apex over coffee table
            np.array([-2.50, 3.40, 0.58]),  # left-back dive to floor-standing gate!
        ]
    elif track == "all_floor_5g":
        # 5-gate 100% ALL-FLOOR open-carpet loop (EVERY gate stands directly on floor at z=0.48m, ZERO furniture crossed!)
        waypoints = [
            np.array([-2.65, 1.58, 0.48]),  # left-front open floor
            np.array([-2.45, 3.25, 0.48]),  # left-back open floor
            np.array([-1.15, 3.05, 0.48]),  # carpet between sofa arm & coffee table
            np.array([-0.95, 1.75, 0.48]),  # left-front of coffee table
            np.array([ 0.85, 1.60, 0.48]),  # front-right carpet (hairpin back along front lane!)
        ]
    elif track == "acrobat":
        # Mega-Demo Phase 2: Knife-Edge Narrow Slot (G2) + Flat Horizontal Split-S Dive Ring (G3) + Floor Pull-Out (G4)!
        waypoints = [
            np.array([-2.35, 2.20, 1.48]),  # G0: left lane
            np.array([-1.25, 3.20, 1.68]),  # G1: climb over sofa/table
            np.array([ 0.60, 3.15, 1.72]),  # G2: KNIFE-EDGE NARROW SLOT (flanked by 2 solid vertical pillars!)
            np.array([ 2.55, 2.55, 1.45]),  # G3: FLAT HORIZONTAL SPLIT-S DIVE RING (normal = [0, 0, -1]!)
            np.array([ 2.35, 1.62, 0.52]),  # G4: floor-standing pull-out gate right after dive!
            np.array([-0.55, 1.62, 0.52]),  # G5: floor sprint in front of TV
        ]
    else:  # "oval"
        waypoints = [
            np.array([-2.25, 2.15, 1.45]),
            np.array([-1.35, 3.25, 1.55]),
            np.array([ 0.55, 3.25, 1.50]),
            np.array([ 2.25, 2.55, 1.45]),
            np.array([ 1.25, 1.75, 1.45]),
            np.array([-0.65, 1.75, 1.45]),
        ]
    gates_true = []
    for k, wp in enumerate(waypoints):
        jitter = rng.uniform([-0.10, -0.08, -0.04], [0.10, 0.08, 0.04])
        pos = wp + jitter
        pos[2] = max(pos[2], 0.43)  # never clip bottom PVC bar into floor
        gates_true.append({
            "pos": pos,
            "radius": 0.35,
            "roll": float(np.radians(gate_roll_err_deg) * rng.normal()),
        })
    n = len(gates_true)
    for k in range(n):
        t = gates_true[(k + 1) % n]["pos"] - gates_true[(k - 1) % n]["pos"]
        t = t / max(np.linalg.norm(t), 1e-6)
        t[2] = np.clip(t[2], -0.15, 0.15)
        gates_true[k]["normal"] = t / np.linalg.norm(t)
    if track == "acrobat":
        # 52 deg camera-visible steep Split-S dive ring directly above the floor pull-out gate!
        nh = gates_true[3]["normal"].copy(); nh[2] = 0.0
        nh /= max(float(np.linalg.norm(nh)), 1e-6)
        gates_true[3]["normal"] = np.array([0.62 * nh[0], 0.62 * nh[1], -0.785], dtype=np.float64)

    # Corrupted tape-measured gate map (what our EKF receives — ZERO truth!)
    gates_map = []
    for gt in gates_true:
        dp = rng.normal(0.0, map_pos_err, 3) if map_pos_err > 0 else np.zeros(3)
        nrm = gt["normal"].copy()
        if map_ang_err_deg > 0:
            dy = np.radians(map_ang_err_deg) * rng.normal()
            dp_a = np.radians(map_ang_err_deg) * rng.normal()
            cy, sy = np.cos(dy), np.sin(dy)
            nrm = np.array([cy * nrm[0] - sy * nrm[1], sy * nrm[0] + cy * nrm[1], nrm[2] + dp_a])
            nrm = nrm / np.linalg.norm(nrm)
        gates_map.append({
            "pos": gt["pos"] + dp,
            "normal": nrm,
            "radius": gt["radius"],
            "roll": 0.0,
        })
    return gates_true, gates_map


class ReplicaApartmentWorld(MuJoCoWhoopWorld):
    """Real 3D-scanned photorealistic Replica apartment mesh + 500 Hz MuJoCo whoop physics."""

    def __init__(self, gates_true, obj_path, tex_path, seed=0, analog_fx=True,
                 all_white_gates=False, ugly_gates=False, monochrome=False, brutal_analog=True,
                 extra_table_box=None, extra_pillars=None, moving_gate_idx=-1, drone_radius=0.048,
                 profile_id=1):
        self.rng = np.random.default_rng(seed)
        self.room = (6.8, 4.0, 2.8)
        self.gates_true = gates_true
        self.analog_fx = analog_fx
        self.hard_lighting = True
        self.all_white_gates = all_white_gates
        self.ugly_gates = ugly_gates
        self.monochrome = monochrome
        self.brutal_analog = brutal_analog
        self._agc_luma = 122.0
        # Exact equidistant OpenCV fisheye model: render at wider pinhole FOV (~122 deg VFOV)
        # and barrel-project onto 640x480 with K_fish so ALL 640x480 pixels are real scene (zero border stretch!)
        self.fisheye_D = np.array([-0.04, 0.005, 0.0, 0.0], dtype=np.float64) if brutal_analog else None
        self._dist_map_x = self._dist_map_y = None
        self._fovy_render = 122.0 if brutal_analog else FOVY_DEG
        if brutal_analog:
            fy_src = 0.5 * H / np.tan(np.radians(0.5 * self._fovy_render))
            fx_src = fy_src * (FX_NOM / FY_NOM)
            K_src = np.array([[fx_src, 0.0, 0.5 * W], [0.0, fy_src, 0.5 * H], [0.0, 0.0, 1.0]], dtype=np.float64)
            # Fisheye camera intrinsics scaled so corner ray angle theta ~ 68 deg (136 deg DFOV, clean GoPro/C03 curve!)
            K_fish = np.array([[FX_NOM * 1.45, 0.0, 0.5 * W], [0.0, FY_NOM * 1.45, 0.5 * H], [0.0, 0.0, 1.0]], dtype=np.float64)
            self.K_fish = K_fish
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
            pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
            # Map each output fisheye pixel -> unit pinhole ray -> source wide-FOV pinhole pixel!
            und = cv2.fisheye.undistortPoints(pts, K_fish, self.fisheye_D, P=K_src).reshape(H, W, 2)
            self._dist_map_x = und[:, :, 0].astype(np.float32)
            self._dist_map_y = und[:, :, 1].astype(np.float32)

        # Hidden randomized airframe physics matching profile_id (1=75mm 1S whoop, 3=Mobula8 V3 85mm 2S!)
        if profile_id == 3:
            self.nom_mass = 0.072
            self.nom_I = np.array([4.5e-5, 4.5e-5, 7.8e-5])
            self.nom_arm = 0.0425
            self.nom_k_thrust = 5.0e-10
            self.mass = self.nom_mass * float(self.rng.uniform(0.90, 1.10))
            self.inertia = self.nom_I * self.rng.uniform(0.88, 1.12, 3)
            self.arm_len = self.nom_arm * float(self.rng.uniform(0.95, 1.05))
            self.k_thrust = self.nom_k_thrust * float(self.rng.uniform(0.90, 1.10))
            self.max_rpm = 40000.0
            self.tau_up = float(self.rng.uniform(0.028, 0.040))
            self.tau_down = float(self.rng.uniform(0.044, 0.060))
        else:
            self.nom_mass = 0.030
            self.nom_I = np.array([1.5e-5, 1.5e-5, 2.6e-5])
            self.nom_arm = 0.0375
            self.nom_k_thrust = 1.38e-10
            self.mass = self.nom_mass * float(self.rng.uniform(0.90, 1.10))
            self.inertia = self.nom_I * self.rng.uniform(0.88, 1.12, 3)
            self.arm_len = self.nom_arm * float(self.rng.uniform(0.95, 1.05))
            self.k_thrust = self.nom_k_thrust * float(self.rng.uniform(0.90, 1.10))
            self.max_rpm = 45000.0
            self.tau_up = float(self.rng.uniform(0.022, 0.032))
            self.tau_down = float(self.rng.uniform(0.036, 0.050))
        self.inertia[2] = min(self.inertia[2], 0.95 * (self.inertia[0] + self.inertia[1]))
        self.com_off = self.rng.uniform(-0.002, 0.002, 3)
        self.k_yaw = 0.006 * float(self.rng.uniform(0.90, 1.10))
        self.b_drag_lin = float(self.rng.uniform(0.018, 0.032))
        self.cd2_xy = float(self.rng.uniform(0.0025, 0.0050))
        self.cd2_z = float(self.rng.uniform(0.006, 0.011))
        self.k_flap = float(self.rng.uniform(0.00012, 0.00028))
        self.ge_gain = float(self.rng.uniform(0.15, 0.25))
        self.gust_std = float(self.rng.uniform(0.04, 0.08))
        self.gust_f = np.zeros(3)
        self.sag_start = float(self.rng.uniform(0.92, 1.06))
        self.sag_end = self.sag_start - float(self.rng.uniform(0.01, 0.05))
        self.gamma_true = float(self.rng.uniform(1.80, 2.20))
        self.kp_rate = 60.0 * float(self.rng.uniform(0.85, 1.15))
        self.kd_rate = 1.0 * float(self.rng.uniform(0.85, 1.15))
        self.ki_rate = self.kp_rate * float(self.rng.uniform(6.0, 11.0))
        self.rc_tau = float(self.rng.uniform(0.005, 0.014))
        self.act_delay_ms = float(self.rng.uniform(12.0, 20.0))
        self.cam_pitch_true = 20.0 + float(self.rng.uniform(-2.0, 2.0))
        self.mount_yaw_true = float(self.rng.normal(0.0, 1.5))
        self.mount_roll_true = float(self.rng.normal(0.0, 1.5))

        cp, sp = np.cos(np.radians(self.cam_pitch_true)), np.sin(np.radians(self.cam_pitch_true))
        cy, sy = np.cos(np.radians(self.mount_yaw_true)), np.sin(np.radians(self.mount_yaw_true))
        cr, sr = np.cos(np.radians(self.mount_roll_true)), np.sin(np.radians(self.mount_roll_true))
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        cam_right = Rz @ np.array([0.0, -1.0, 0.0])
        cam_up = Rz @ np.array([-sp, 0.0, cp])
        cam_right_r = cr * cam_right - sr * (-cam_up)
        cam_up_r = cr * cam_up - sr * cam_right
        xyaxes = f"{cam_right_r[0]:.5f} {cam_right_r[1]:.5f} {cam_right_r[2]:.5f} {cam_up_r[0]:.5f} {cam_up_r[1]:.5f} {cam_up_r[2]:.5f}"

        gate_xml = []
        moving_xml = []
        for gid, g in enumerate(gates_true):
            dst = moving_xml if gid == moving_gate_idx else gate_xml
            cc = gate_corners(g["pos"], g["normal"], g["radius"], g.get("roll", 0.0))
            bgr = GATE_BGR[gid % len(GATE_BGR)]
            led_rgba = "0.97 0.97 0.97 1.0" if all_white_gates else f"{bgr[2]/255:.3f} {bgr[1]/255:.3f} {bgr[0]/255:.3f} 1.0"
            if ugly_gates:
                pvc_rgba = "0.24 0.25 0.27 1.0"
                bars = [
                    (cc[0], cc[1], pvc_rgba, f"g{gid}_t"),
                    (cc[1], cc[2], pvc_rgba, f"g{gid}_r"),
                    (cc[3], cc[0], pvc_rgba, f"g{gid}_l"),
                    (cc[2], cc[3], pvc_rgba, f"g{gid}_b"),
                ]
                for a, b, rgba, bname in bars:
                    mid = 0.5 * (a + b) + self.rng.normal(0.0, 0.008, 3)
                    dst.append(
                        f'<geom name="{bname}_1" type="capsule" fromto="{a[0]:.4f} {a[1]:.4f} {a[2]:.4f} '
                        f'{mid[0]:.4f} {mid[1]:.4f} {mid[2]:.4f}" size="0.022" rgba="{rgba}" contype="1" conaffinity="1"/>'
                    )
                    dst.append(
                        f'<geom name="{bname}_2" type="capsule" fromto="{mid[0]:.4f} {mid[1]:.4f} {mid[2]:.4f} '
                        f'{b[0]:.4f} {b[1]:.4f} {b[2]:.4f}" size="0.022" rgba="{rgba}" contype="1" conaffinity="1"/>'
                    )
                    for bi in range(8):
                        t_b = (bi + 0.5) / 8.0
                        bp = (1.0 - t_b) * a + t_b * b
                        if self.rng.random() < 0.06:
                            continue
                        dst.append(
                            f'<geom name="{bname}_led{bi}" type="sphere" pos="{bp[0]:.4f} {bp[1]:.4f} {bp[2]:.4f}" '
                            f'size="0.025" rgba="{led_rgba}" material="led_mat" contype="0" conaffinity="0"/>'
                        )
                for ci, pt in enumerate(cc):
                    dst.append(
                        f'<geom name="g{gid}_elb{ci}" type="sphere" pos="{pt[0]:.4f} {pt[1]:.4f} {pt[2]:.4f}" '
                        f'size="0.026" rgba="0.14 0.14 0.16 1.0" contype="0" conaffinity="0"/>'
                    )
            else:
                bars = [
                    (cc[0], cc[1], led_rgba, f"g{gid}_t"),
                    (cc[1], cc[2], led_rgba, f"g{gid}_r"),
                    (cc[3], cc[0], led_rgba, f"g{gid}_l"),
                    (cc[2], cc[3], "0.97 0.97 0.99 1.0", f"g{gid}_b"),
                ]
                for a, b, rgba, bname in bars:
                    dst.append(
                        f'<geom name="{bname}" type="capsule" fromto="{a[0]:.4f} {a[1]:.4f} {a[2]:.4f} '
                        f'{b[0]:.4f} {b[1]:.4f} {b[2]:.4f}" size="0.022" rgba="{rgba}" '
                        f'material="led_mat" contype="1" conaffinity="1"/>'
                    )
            if gid != moving_gate_idx:
                for li, pt in enumerate([cc[2], cc[3]]):
                    if pt[2] > 0.05:
                        dst.append(
                            f'<geom name="g{gid}_leg{li}" type="capsule" fromto="{pt[0]:.4f} {pt[1]:.4f} 0.0 '
                            f'{pt[0]:.4f} {pt[1]:.4f} {pt[2]:.4f}" size="0.015" rgba="0.16 0.16 0.18 1.0" '
                            f'contype="0" conaffinity="0"/>'
                        )
        if moving_xml:
            gate_xml.append(f'<body name="moving_hoop" mocap="true" pos="0 0 0">{"".join(moving_xml)}</body>')

        table_xml = ""
        if extra_table_box is not None:
            tx, ty, tz, thx, thy, thz = extra_table_box
            leg_h = max(0.05, tz - thz)
            legs = []
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    lx, ly = tx + sx * (thx - 0.06), ty + sy * (thy - 0.06)
                    legs.append(
                        f'<geom name="furn_table_leg_{int(sx+1)}_{int(sy+1)}" type="box" '
                        f'pos="{lx:.3f} {ly:.3f} {0.5*leg_h:.3f}" size="0.025 0.025 {0.5*leg_h:.3f}" '
                        f'rgba="0.38 0.25 0.14 1.0" contype="1" conaffinity="1"/>'
                    )
            table_xml = (
                f'<geom name="furn_over_table" type="box" pos="{tx:.3f} {ty:.3f} {tz:.3f}" '
                f'size="{thx:.3f} {thy:.3f} {thz:.3f}" rgba="0.54 0.36 0.21 1.0" contype="1" conaffinity="1"/>'
                + "".join(legs)
            )

        if extra_pillars is not None:
            for pi, pb in enumerate(extra_pillars):
                px, py, pz, phx, phy, phz = pb
                table_xml += (
                    f'<geom name="furn_slot_pillar_{pi}" type="box" pos="{px:.3f} {py:.3f} {pz:.3f}" '
                    f'size="{phx:.3f} {phy:.3f} {phz:.3f}" rgba="0.88 0.34 0.12 1.0" contype="1" conaffinity="1"/>'
                )

        xml = f"""<mujoco model="replica_apartment_whoop">
  <option timestep="0.002" integrator="RK4" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="{W}" offheight="{H}"/>
    <headlight ambient="0.96 0.96 0.96" diffuse="0.10 0.10 0.10" specular="0 0 0"/>
  </visual>
  <asset>
    <mesh name="replica_mesh" file="{obj_path}"/>
    <texture name="replica_tex" type="2d" file="{tex_path}"/>
    <material name="replica_mat" texture="replica_tex" reflectance="0.0" specular="0.0" shininess="0.0"/>
    <material name="led_mat" emission="0.95" specular="0.0" shininess="0.0"/>
  </asset>
  <worldbody>
    <!-- Real Photogrammetry 3D-Scanned Apartment Visual Mesh (carpet shifted to z=0.00m!) -->
    <geom name="replica_apt" type="mesh" mesh="replica_mesh" pos="0 0 -0.176" material="replica_mat" contype="0" conaffinity="0"/>
    <!-- Physical room bounds + SOLID furniture colliders matching apartment_1.obj (ZERO flying through sofa/table!) -->
    <geom name="floor" type="plane" pos="0 0 0" size="10 10 0.1" rgba="0 0 0 0" contype="1" conaffinity="1"/>
    <geom name="ceil" type="box" pos="0 2.5 2.78" size="5 5 0.05" rgba="0 0 0 0" contype="1" conaffinity="1"/>
    <geom name="w_l" type="box" pos="-3.65 2.5 1.45" size="0.05 4.0 1.5" rgba="0 0 0 0" contype="1" conaffinity="1"/>
    <geom name="w_r" type="box" pos="3.45 2.5 1.45" size="0.05 4.0 1.5" rgba="0 0 0 0" contype="1" conaffinity="1"/>
    <geom name="w_n" type="box" pos="0.0 4.85 1.45" size="4.0 0.05 1.5" rgba="0 0 0 0" contype="1" conaffinity="1"/>
    <geom name="w_s" type="box" pos="0.0 0.85 1.45" size="4.0 0.05 1.5" rgba="0 0 0 0" contype="1" conaffinity="1"/>
    <!-- Solid furniture measured directly from apartment_1.obj vertices -->
    <geom name="furn_sofa_main" type="box" pos="0.25 3.92 0.60" size="1.80 0.54 0.60" rgba="0 0 0 0" contype="1" conaffinity="1"/>
    <geom name="furn_sofa_chaise" type="box" pos="1.62 2.67 0.41" size="0.48 0.72 0.41" rgba="0 0 0 0" contype="1" conaffinity="1"/>
    <geom name="furn_coffee_tbl" type="box" pos="-0.11 2.51 0.44" size="0.48 0.45 0.44" rgba="0 0 0 0" contype="1" conaffinity="1"/>
    <geom name="furn_tv_console" type="box" pos="0.21 1.02 0.54" size="0.78 0.21 0.54" rgba="0 0 0 0" contype="1" conaffinity="1"/>
    <geom name="furn_side_lamp" type="box" pos="-1.75 4.05 0.70" size="0.24 0.24 0.70" rgba="0 0 0 0" contype="1" conaffinity="1"/>
    <geom name="furn_plant" type="box" pos="-3.40 4.45 0.95" size="0.45 0.40 0.95" rgba="0 0 0 0" contype="1" conaffinity="1"/>
    {table_xml}
    <!-- Spectator camera inside the real living room overlooking sofa, TV, coffee table & gates -->
    <camera name="spectator" pos="-3.25 1.35 2.35" xyaxes="0.55 -0.83 0.00 0.30 0.20 0.93" fovy="72"/>
    {''.join(gate_xml)}
    <body name="whoop" pos="0 2.5 0.15">
      <freejoint name="whoop_free"/>
      <inertial pos="{self.com_off[0]:.5f} {self.com_off[1]:.5f} {self.com_off[2]:.5f}" mass="{self.mass:.5f}" diaginertia="{self.inertia[0]:.7f} {self.inertia[1]:.7f} {self.inertia[2]:.7f}"/>
      <geom name="whoop_frame" type="cylinder" size="{drone_radius:.3f} 0.016" rgba="0.15 0.85 0.95 1" contype="1" conaffinity="1"/>
      <camera name="fpv" pos="0.025 0 0.012" xyaxes="{xyaxes}" fovy="{self._fovy_render:.2f}"/>
    </body>
  </worldbody>
</mujoco>"""
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=H, width=W)
        self.whoop_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "whoop")
        self.rpms = np.full(4, np.sqrt(self.mass * 9.81 / (4.0 * self.k_thrust)))
        self.iterm = np.zeros(3)
        self.prev_w = np.zeros(3)
        self.sp_lpf = np.zeros(2)
        self._prev_field = None
        self.moving_gate_idx = moving_gate_idx

    def set_moving_hoop_offset(self, dpos_xyz):
        if self.moving_gate_idx >= 0 and self.model.nmocap > 0:
            self.data.mocap_pos[0] = dpos_xyz


def run_replica_episode(seed, policy, ekf_lib, twr_cap=2.3, duration_s=12.0, takeoff_s=1.5,
                        track="oval", under_table=False, land_after_gates=0, hand_toss=False,
                        moving_hoop=False, profile_id=1, all_white=False, ugly_gates=False, monochrome=False,
                        brutal_analog=True, crsf_drop_prob=0.0, detector_kind="geo", onnx_path=None,
                        cnn_thresh=0.25, erase_color=False, save_snap=False, record_mp4=""):
    rng = np.random.default_rng(seed)
    gates_true, gates_map = build_replica_living_room_track(rng, track=track)
    extra_table_box = None
    extra_pillars = None
    if under_table:
        # Place a solid wooden table directly ABOVE a floor-standing gate away from the takeoff/landing pad!
        cands = [i for i in range(len(gates_true)) if i not in (0, 1)]
        low_idx = min(cands, key=lambda i: gates_true[i]["pos"][2])
        gp = gates_true[low_idx]["pos"]
        extra_table_box = np.array([gp[0], gp[1], gp[2] + 0.35 + 0.22, 0.62, 0.48, 0.04], dtype=np.float32)
    if track == "acrobat":
        # Two slim solid visible orange vertical Knife-Edge Slot Bars inside G2 (24.4 cm clear gap,
        # leaving G2's outer 70x70 cm glowing LED corners 100% unoccluded for CornerNet!)
        g2 = gates_true[2]
        n2 = g2["normal"]
        gr = np.array([n2[1], -n2[0], 0.0], dtype=np.float64)
        gr = gr / max(float(np.linalg.norm(gr)), 1e-6)
        ph = 0.018
        proj_r = ph * (abs(gr[0]) + abs(gr[1]))
        off = 0.122 + proj_r  # exact 24.4 cm knife-edge gap between inner bar faces!
        extra_pillars = np.array([
            [g2["pos"][0] - gr[0] * off, g2["pos"][1] - gr[1] * off, 1.39, ph, ph, 1.39],
            [g2["pos"][0] + gr[0] * off, g2["pos"][1] + gr[1] * off, 1.39, ph, ph, 1.39],
        ], dtype=np.float32)
    dyn_idx = min(5, len(gates_true) - 1) if moving_hoop else -1  # Human standing on open carpet holding moving hoop!
    dyn_home = gates_true[dyn_idx]["pos"].copy() if dyn_idx >= 0 else None
    dyn_right = None
    if dyn_idx >= 0:
        n_d = gates_true[dyn_idx]["normal"]
        dyn_right = np.array([n_d[1], -n_d[0], 0.0], dtype=np.float64)
        dyn_right /= max(float(np.linalg.norm(dyn_right)), 1e-6)
    world = ReplicaApartmentWorld(
        gates_true, REPLICA_DIR / "apartment_1.obj", REPLICA_DIR / "apartment_1.png",
        seed=int(seed + 4000), analog_fx=True, all_white_gates=all_white,
        ugly_gates=ugly_gates, monochrome=monochrome, brutal_analog=brutal_analog,
        extra_table_box=extra_table_box, extra_pillars=extra_pillars, moving_gate_idx=dyn_idx,
        drone_radius=0.112 if track == "acrobat" else 0.048, profile_id=profile_id,
    )
    # Realistic 1S LiHV battery voltage sag scaled to episode length (~13% sag over 30s!)
    world.sag_end = world.sag_start - float(rng.uniform(0.08, 0.16)) * min(duration_s / 30.0, 1.5)
    if detector_kind == "geo":
        # Add realistic +-0.002 checkerboard fisheye calibration residual when brutal_analog is on!
        if brutal_analog:
            d_est = world.fisheye_D + np.array([rng.normal(0, 0.002), rng.normal(0, 0.001), 0.0, 0.0])
            detector = GeoGateDetector(onnx_path, conf_thresh=cnn_thresh, fisheye_D=d_est,
                                       fx=FX_NOM, fy=FY_NOM, fx_in=FX_NOM * 1.45, fy_in=FY_NOM * 1.45)
        else:
            detector = GeoGateDetector(onnx_path, conf_thresh=cnn_thresh)
    elif detector_kind == "cnn":
        detector = CnnGateDetector(onnx_path, conf_thresh=cnn_thresh)
    else:
        detector = GateCornerDetector(k_nom=0.0, min_area_half=90, sat_min=110, val_min=120)

    g0 = 1
    gt = gates_true[g0]
    p0 = gt["pos"] - gt["normal"] * 1.35
    p0[0] = np.clip(p0[0], -3.1, 2.9)
    p0[1] = np.clip(p0[1], 1.35, 4.2)
    hover_target = np.array([p0[0], p0[1], max(gates_map[g0]["pos"][2], 0.45)], dtype=np.float64)
    to_g = gates_true[g0]["pos"] - np.array([p0[0], p0[1], 0.12])
    yaw0 = float(np.arctan2(to_g[1], to_g[0]) + rng.uniform(-0.10, 0.10))
    if hand_toss:
        # MID-AIR UPSIDE-DOWN SPINNING HAND-TOSS LAUNCH!
        p0 = np.array([p0[0], p0[1], 1.65], dtype=np.float64)
        roll_t = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.55, np.pi))  # 146..180 deg inverted!
        pitch_t = float(rng.uniform(-0.65, 0.65))
        yaw_t = float(yaw0 + rng.uniform(-1.2, 1.2))
        q0 = _rpy_to_quat(roll_t, pitch_t, yaw_t)
        v0 = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(0.4, 1.4)], dtype=np.float64)
        w0 = np.array([rng.uniform(-9.0, 9.0), rng.uniform(-7.0, 7.0), rng.uniform(-5.0, 5.0)], dtype=np.float64)
        world.set_state(p0, v0, q0, w0)
        init_p = np.ascontiguousarray(p0 + rng.normal(0.0, 0.12, 3), dtype=np.float32)
        init_v = np.ascontiguousarray(v0 + rng.normal(0.0, 0.35, 3), dtype=np.float32)
        init_rpy = np.ascontiguousarray([roll_t + rng.normal(0, 0.05), pitch_t + rng.normal(0, 0.05), yaw_t + rng.normal(0, 0.08)], dtype=np.float32)
    else:
        p0 = np.array([p0[0], p0[1], 0.12], dtype=np.float64)
        q0 = _rpy_to_quat(0.0, 0.0, yaw0)
        world.set_state(p0, np.zeros(3), q0, np.zeros(3))
        init_p = np.ascontiguousarray(p0 + rng.normal(0.0, 0.04, 3), dtype=np.float32)
        init_v = np.zeros(3, dtype=np.float32)
        init_rpy = np.ascontiguousarray([0.0, 0.0, yaw0 + rng.normal(0.0, 0.05)], dtype=np.float32)

    ekf = ekf_lib.ekf_api_new(profile_id, 1, twr_cap, 10.0, 20.0, 4, 1, 2, 0.015, 2)
    ng = len(gates_map)
    m_pos = np.ascontiguousarray(np.array([g["pos"] for g in gates_map], dtype=np.float32).ravel())
    m_nrm = np.ascontiguousarray(np.array([g["normal"] for g in gates_map], dtype=np.float32).ravel())
    m_rad = np.ascontiguousarray(np.array([g["radius"] for g in gates_map], dtype=np.float32))
    ekf_lib.ekf_api_set_map(
        ekf, ng,
        m_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m_nrm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m_rad.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    # Give the 29-D obstacle-aware policy the noisy (+-3cm tape-measured!) static room furniture & wall map!
    furn_map = REPLICA_FURNITURE_BOXES.copy()
    if extra_table_box is not None:
        furn_map = np.vstack([furn_map, extra_table_box.reshape(1, 6)])
    if extra_pillars is not None:
        furn_map = np.vstack([furn_map, extra_pillars])
    furn_map[:, :3] += rng.normal(0.0, 0.03, (len(furn_map), 3)).astype(np.float32)
    furn_flat = np.ascontiguousarray(furn_map.ravel(), dtype=np.float32)
    ekf_lib.ekf_api_set_obstacles(ekf, len(furn_map), furn_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    ekf_lib.ekf_api_set_room(ekf, -3.65, 3.45, 0.85, 4.85, 0.0, 2.78)
    if dyn_idx >= 0:
        ekf_lib.ekf_api_set_dyn_gate(ekf, dyn_idx)
    ekf_lib.ekf_api_reset(
        ekf,
        init_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        init_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        init_rpy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        g0,
    )

    policy.reset()
    obs = np.zeros(23, dtype=np.float32)
    prox6 = np.zeros(6, dtype=np.float32)
    ekf_state = np.zeros(11, dtype=np.float32)
    ekf_gidx = ctypes.c_int(g0)
    ekf_lib.ekf_api_get_obs(ekf, obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    ekf_lib.ekf_api_get_prox6(ekf, prox6.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    cam_queue, crsf_queue, elrs_queue = deque(), deque(), deque()
    yaw_drift_rate = float(rng.uniform(-0.04, 0.04))
    yaw_drift_acc = 0.0
    cmd_fc = np.zeros(4, dtype=np.float32)
    cmd_smooth = np.zeros(4, dtype=np.float32)

    min_takeoff_ticks = int(round(takeoff_s * 100.0))
    max_takeoff_ticks = min_takeoff_ticks + 100
    race_ticks = int(round(duration_s * 100.0))
    n_ticks = max_takeoff_ticks + race_ticks
    cam_phase = float(rng.uniform(0.0, 1.0))
    last_cam_fidx = -1
    crsf_phase = int(rng.integers(0, 4))
    prev_true_pos = p0.copy()
    yaw_hover_ref = float(np.arctan2(gates_map[g0]["pos"][1] - hover_target[1],
                                     gates_map[g0]["pos"][0] - hover_target[0]))
    z_int = 0.0
    cap_span = twr_cap - 1.0
    true_gate_idx = g0
    gates_passed = 0
    crash_reason = "timeout"
    ekf_errs, speeds, det_ms_list = [], [], []
    snaps_fpv, snaps_spec = [], []
    snap_targets = [50, 170, 310]
    in_race = bool(hand_toss)
    phase = "ACRO_RACE" if hand_toss else "TAKEOFF"  # TAKEOFF -> ACRO_RACE -> BRAKE_RETURN -> LANDING -> LANDED
    race_start_tick = 0
    lock_streak = 0
    hover_settle = 0
    land_z_ref = float(hover_target[2])
    landed_hold = 0
    last_vis_fpv = None
    last_dets = []
    ff = None
    if record_mp4:
        ff = subprocess.Popen([
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{W * 2}x{H}", "-r", "33.333", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20",
            "-movflags", "+faststart", record_mp4,
        ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _pd_hover_cmd(target_xyz, yaw_ref, max_tilt_deg, kp_xy=1.6, kd_xy=1.4, boost=0.0):
        nonlocal z_int
        pe = ekf_state[0:3] if tick > 0 else init_p
        ve = ekf_state[3:6] if tick > 0 else init_v
        re_, pit_e, yaw_e = (ekf_state[8], ekf_state[9], ekf_state[10]) if tick > 0 else (0.0, 0.0, yaw0)
        thr_scale = float(np.clip(ekf_state[7] if tick > 0 else 1.0, 0.70, 1.35))
        ze = target_xyz[2] - pe[2]
        z_int = float(np.clip(z_int + ze * 0.01, -0.35, 0.45))
        az_des = 5.5 * ze + 3.0 * z_int - 2.8 * ve[2] + boost
        t_ratio = np.clip((1.0 + az_des / 9.81) / thr_scale, 0.45, 1.95)
        a0 = (t_ratio - 1.0) / cap_span if t_ratio >= 1.0 else (t_ratio - 1.0)
        ex_w, ey_w = target_xyz[0] - pe[0], target_xyz[1] - pe[1]
        cy, sy = np.cos(yaw_e), np.sin(yaw_e)
        ex_b, ey_b = cy * ex_w + sy * ey_w, -sy * ex_w + cy * ey_w
        vx_b, vy_b = cy * ve[0] + sy * ve[1], -sy * ve[0] + cy * ve[1]
        mt = np.radians(max_tilt_deg)
        p_des = float(np.clip((kp_xy * ex_b - kd_xy * vx_b) / 9.81, -mt, mt))
        r_des = float(np.clip(-(kp_xy * ey_b - kd_xy * vy_b) / 9.81, -mt, mt))
        dyaw = float(((yaw_ref - yaw_e) + np.pi) % (2 * np.pi) - np.pi)
        return np.clip([a0, 6.0 * (r_des - re_) / 10.0, 6.0 * (p_des - pit_e) / 10.0, 3.0 * dyaw / 10.0],
                       -1.0, 1.0).astype(np.float32)

    for tick in range(n_ticks + (800 if land_after_gates > 0 else 0)):
        t_s = tick * 0.01
        if dyn_idx >= 0 and dyn_home is not None and dyn_right is not None:
            # Smooth human-held moving glowing hoop (+-0.55m sideways, +-0.24m up/down, never clips floor!)
            dpos = dyn_right * (0.55 * np.sin(2.0 * np.pi * 0.36 * t_s)) + np.array([0.0, 0.0, 0.24 * np.sin(2.0 * np.pi * 0.27 * t_s + 0.8)])
            p_new = dyn_home + dpos
            p_new[2] = float(np.clip(p_new[2], 0.45, 2.25))
            gates_true[dyn_idx]["pos"] = p_new
            world.set_moving_hoop_offset(p_new - dyn_home)
        if phase == "TAKEOFF":
            p_std = float(ekf_lib.ekf_api_pos_std(ekf))
            blind_st = int(ekf_lib.ekf_api_blind_steps(ekf))
            lock_streak = lock_streak + 1 if (tick >= min_takeoff_ticks and p_std < 0.18 and blind_st <= 6) else 0
            if lock_streak >= 8:
                in_race = True
                phase = "ACRO_RACE"
                race_start_tick = tick
                policy.reset()
            elif tick >= max_takeoff_ticks:
                crash_reason = "takeoff_abort"
                break
        elif phase == "ACRO_RACE":
            if land_after_gates > 0 and gates_passed >= land_after_gates and ekf_gidx.value == g0:
                phase = "BRAKE_RETURN"
                z_int = 0.0
                hover_settle = 0
            elif (tick - race_start_tick) >= race_ticks:
                if land_after_gates > 0:
                    phase = "BRAKE_RETURN"
                    z_int = 0.0
                    hover_settle = 0
                else:
                    break
        elif phase == "BRAKE_RETURN":
            pe, ve = ekf_state[0:3], ekf_state[3:6]
            xy_err = float(np.hypot(pe[0] - hover_target[0], pe[1] - hover_target[1]))
            spd_e = float(np.linalg.norm(ve))
            if xy_err < 0.22 and abs(pe[2] - hover_target[2]) < 0.16 and spd_e < 0.35:
                hover_settle += 1
            else:
                hover_settle = 0
            if hover_settle >= 20:
                phase = "LANDING"
                land_z_ref = float(pe[2])
        elif phase == "LANDING":
            land_z_ref = max(0.04, land_z_ref - 0.0032)  # smooth -0.32 m/s controlled descent!
            if ekf_state[2] < 0.085 and abs(ekf_state[5]) < 0.25:
                phase = "LANDED"
                crash_reason = "landed"
                landed_hold = 0
        elif phase == "LANDED":
            landed_hold += 1
            if landed_hold >= 45:
                break

        if phase == "TAKEOFF":
            frac = min(1.0, (tick + 1) / max(0.75 * min_takeoff_ticks, 1.0))
            z_ref = 0.12 + frac * (hover_target[2] - 0.12)
            act = _pd_hover_cmd(np.array([hover_target[0], hover_target[1], z_ref]), yaw_hover_ref,
                                max_tilt_deg=12.0, boost=(1.5 if tick < 15 else 0.0))
        elif phase == "ACRO_RACE":
            if policy.obs_size == 33:
                sn = float(ekf_lib.ekf_api_get_slot_narrow(ekf))
                gvb = np.zeros(3, dtype=np.float32)
                ekf_lib.ekf_api_get_dyn_vel_body(ekf, gvb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
                p_obs = np.concatenate([obs, prox6, np.array([sn], dtype=np.float32), gvb])
            elif policy.obs_size == 30:
                sn = float(ekf_lib.ekf_api_get_slot_narrow(ekf))
                p_obs = np.concatenate([obs, prox6, np.array([sn], dtype=np.float32)])
            elif policy.obs_size == 29:
                p_obs = np.concatenate([obs, prox6])
            else:
                p_obs = obs
            act = np.clip(policy.step(p_obs)[0], -1.0, 1.0).astype(np.float32)
        elif phase == "BRAKE_RETURN":
            act = _pd_hover_cmd(hover_target, yaw_hover_ref, max_tilt_deg=26.0, kp_xy=2.0, kd_xy=2.3)
        elif phase == "LANDING":
            act = _pd_hover_cmd(np.array([hover_target[0], hover_target[1], land_z_ref]),
                                yaw_hover_ref, max_tilt_deg=12.0, kp_xy=1.8, kd_xy=1.6)
        else:  # LANDED (disarmed cleanly on floor!)
            act = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        elrs_queue.append((t_s + world.act_delay_ms * 1e-3, act.copy()))
        sag = world.sag_start + (world.sag_end - world.sag_start) * (tick / max(n_ticks, 1))
        crashed = False
        for sub in range(5):
            tsub = t_s + sub * 0.002
            while elrs_queue and elrs_queue[0][0] <= tsub + 1e-6:
                cmd_fc = elrs_queue.popleft()[1]
            cmd_smooth += (1.0 - np.exp(-0.002 / max(world.rc_tau, 1e-4))) * (cmd_fc - cmd_smooth)
            ncon = world.step_2ms(cmd_smooth, twr_cap=twr_cap, sag=sag)
            p_now, _, _, _ = world.get_state()
            if ncon > 0 and tick >= 25:
                # Inspect exact MuJoCo contact geom name (zero guessing!)
                other_name = ""
                for ci in range(int(world.data.ncon)):
                    c = world.data.contact[ci]
                    n1 = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or ""
                    n2 = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or ""
                    if n1 == "whoop_frame":
                        other_name = n2; break
                    if n2 == "whoop_frame":
                        other_name = n1; break
                _, v_now, _, _ = world.get_state()
                v_touch = float(np.linalg.norm(v_now))
                if phase == "LANDED" and other_name == "floor":
                    pass  # sitting peacefully disarmed on the landing pad!
                elif phase == "LANDING" and other_name == "floor" and v_touch < 0.75:
                    phase = "LANDED"
                    crash_reason = "landed"
                    landed_hold = 0
                else:
                    if other_name.startswith("furn_"):
                        crash_reason = other_name[5:]  # sofa_main, sofa_chaise, coffee_tbl, tv_console, side_lamp, plant
                    elif other_name == "floor" or p_now[2] < 0.08:
                        crash_reason = "floor"
                    elif other_name == "ceil" or p_now[2] > 2.70:
                        crash_reason = "ceiling"
                    elif other_name.startswith("w_"):
                        crash_reason = "wall"
                    else:
                        crash_reason = "gate_bar"
                    crashed = True
                    break
            res = _check_gate_cross(p_now, prev_true_pos, gates_true[true_gate_idx])
            prev_true_pos = p_now.copy()
            if res == 1:
                gates_passed += 1
                true_gate_idx = (true_gate_idx + 1) % ng
        if crashed:
            break

        p_true, v_true, q_true, w_true = world.get_state()
        if in_race:
            speeds.append(float(np.linalg.norm(v_true)))

        fidx = int(np.floor((tick + 1 + cam_phase) * 0.6))
        if fidx != last_cam_fidx:
            last_cam_fidx = fidx
            cam_queue.append((tick + 4, world.render_fpv(w_true)))

        yaw_drift_acc += yaw_drift_rate * 0.01
        if ((tick + 1 + crsf_phase) % 4) == 0 and rng.random() >= crsf_drop_prob:
            rt, pt, yt = _quat_to_rpy(q_true)
            crsf_queue.append((
                tick + 2,
                rt + float(0.026 * rng.normal()),
                pt + float(0.026 * rng.normal()),
                float(((yt + yaw_drift_acc + 0.015 * rng.normal()) + np.pi) % (2 * np.pi) - np.pi),
            ))
        while crsf_queue and crsf_queue[0][0] <= tick:
            _, cr, cp_, cy = crsf_queue.popleft()
            ekf_lib.ekf_api_push_crsf(ekf, cr, cp_, cy)

        has_cam = 0
        dets = []
        arrived_frame = None
        while cam_queue and cam_queue[0][0] <= tick:
            _, arrived_frame = cam_queue.popleft()
            has_cam = 1
            t0 = time.perf_counter()
            raw_dets = detector.detect(arrived_frame)
            det_ms_list.append((time.perf_counter() - t0) * 1e3)
            dets = [(_px_to_ekf_norm(px_c), val_d, (-1 if erase_color else cid_d), px_c)
                    for _, val_d, cid_d, px_c in raw_dets]
            last_vis_fpv = arrived_frame
            last_dets = dets

        nq = len(dets)
        if nq > 0:
            q_uv = np.ascontiguousarray(np.concatenate([d[0] for d in dets]), dtype=np.float32)
            q_val = np.ascontiguousarray(np.concatenate([np.array(d[1], dtype=np.int32) for d in dets]))
            q_col = np.ascontiguousarray([d[2] for d in dets], dtype=np.int32)
            ekf_lib.ekf_api_step(
                ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), has_cam, nq,
                q_uv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                q_val.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                q_col.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ekf_state.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(ekf_gidx),
            )
        else:
            ekf_lib.ekf_api_step(
                ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), has_cam, 0,
                ctypes.POINTER(ctypes.c_float)(), ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_int)(),
                obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ekf_state.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(ekf_gidx),
            )
        ekf_lib.ekf_api_get_prox6(ekf, prox6.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

        perr = float(np.linalg.norm(ekf_state[0:3] - p_true))
        if in_race:
            ekf_errs.append(perr)

        rtick = (tick - race_start_tick) if in_race else -1
        if save_snap and arrived_frame is not None and snap_targets and rtick >= snap_targets[0]:
            snap_targets.pop(0)
            vis = arrived_frame.copy()
            for _, val_d, cid_d, px_c in dets:
                ipts = np.round(px_c).astype(np.int32)
                for k in range(4):
                    if val_d[k]:
                        cv2.circle(vis, (int(ipts[k, 0]), int(ipts[k, 1])), 6, (0, 255, 0), 2)
                cv2.polylines(vis, [ipts.reshape(-1, 1, 2)], True, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(vis, f"Replica Real Apt t={rtick*0.01:.1f}s g={gates_passed} ekf={perr*100:.1f}cm",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
            snaps_fpv.append(vis)
            snaps_spec.append(world.render_spectator())

        if ff is not None and tick % 3 == 0 and last_vis_fpv is not None:
            vis = last_vis_fpv.copy()
            for _, val_d, _, px_c in last_dets:
                ipts = np.round(px_c).astype(np.int32)
                for k in range(4):
                    if val_d[k]:
                        cv2.circle(vis, (int(ipts[k, 0]), int(ipts[k, 1])), 5, (0, 255, 0), 2)
                cv2.polylines(vis, [ipts.reshape(-1, 1, 2)], True, (0, 255, 0), 1, cv2.LINE_AA)
            spd = float(np.linalg.norm(v_true))
            mode = phase.replace("_", " ")
            t_disp = max(rtick * 0.01, 0.0)
            hud_col = (0, 255, 160) if phase == "ACRO_RACE" else ((0, 220, 255) if phase in ("BRAKE_RETURN", "LANDING") else (180, 255, 180))
            cv2.rectangle(vis, (0, 0), (W, 34), (0, 0, 0), -1)
            cv2.putText(vis, f"{mode:12s} | t={t_disp:4.1f}s | G:{gates_passed:2d} | {spd:3.1f}m/s | EKF:{perr*100:4.1f}cm",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, hud_col, 2, cv2.LINE_AA)
            spec = world.render_spectator()
            cv2.rectangle(spec, (0, 0), (W, 34), (0, 0, 0), -1)
            cv2.putText(spec, f"Replica Real Apt | Track: {track} | Bat: {sag*100:.0f}%",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
            ff.stdin.write(np.hstack([vis, spec]).tobytes())

    if ff is not None:
        ff.stdin.close()
        ff.wait()
    ekf_lib.ekf_api_free(ekf)
    world.close()
    return {
        "gates": gates_passed,
        "crash_reason": crash_reason,
        "speed": float(np.mean(speeds)) if speeds else 0.0,
        "ekf_err_cm": float(np.mean(ekf_errs) * 100.0) if ekf_errs else 0.0,
        "det_ms": float(np.mean(det_ms_list)) if det_ms_list else 0.0,
        "snaps_fpv": snaps_fpv,
        "snaps_spec": snaps_spec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--twr-cap", type=float, default=2.3)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--seed0", type=int, default=9000)
    ap.add_argument("--track", choices=["oval", "floor_oval", "figure8", "hairpin", "all_floor_5g", "acrobat"], default="oval")
    ap.add_argument("--under-table", action="store_true", help="Place a solid wooden dining table directly over the lowest floor-standing gate!")
    ap.add_argument("--land-after-gates", type=int, default=0, help="Autonomously brake, return to pad, and land cleanly after N gates")
    ap.add_argument("--hand-toss", action="store_true", help="Launch upside-down & tumbling in mid-air (146-180 deg inverted!)")
    ap.add_argument("--moving-hoop", action="store_true", help="Last gate (Gate 5) smoothly moves/bobs like a human holding a glowing hoop!")
    ap.add_argument("--profile", type=int, default=1, help="Airframe profile_id (1=75mm 1S whoop, 3=Mobula8 V3 85mm 2S)")
    ap.add_argument("--all-white", action="store_true")
    ap.add_argument("--ugly-gates", action="store_true", help="DIY matte grey PVC tubes + discrete dotted LED beads + dark tape elbows + sag")
    ap.add_argument("--monochrome", action="store_true")
    ap.add_argument("--brutal-analog", action="store_true")
    ap.add_argument("--crsf-drop", type=float, default=0.0, help="ELRS CRSF telemetry packet drop probability (e.g. 0.30)")
    ap.add_argument("--detector", choices=["hsv", "cnn", "geo"], default="geo")
    ap.add_argument("--onnx", default=str(GROUND / "mujoco_sitl" / "corner_geo.onnx"))
    ap.add_argument("--cnn-thresh", type=float, default=0.25)
    ap.add_argument("--erase-color", action="store_true", help="Force color_id=-1 into unlabeled RANSAC ES-EKF")
    ap.add_argument("--save-frames", default="/private/var/folders/c5/53f9jh794xb4gmr2mb02brsc0000gn/T/opencode/replica_fpv.png")
    ap.add_argument("--record-mp4", default="", help="Record episode 0 as real-time H.264 MP4")
    args = ap.parse_args()

    ekf_lib = _load_ekf_lib()
    policy = Policy.load(args.checkpoint)
    results = []
    best_snaps = None
    for k in range(args.episodes):
        r = run_replica_episode(
            args.seed0 + k, policy, ekf_lib, twr_cap=args.twr_cap, duration_s=args.duration,
            track=args.track, under_table=args.under_table, land_after_gates=args.land_after_gates,
            hand_toss=args.hand_toss, moving_hoop=args.moving_hoop, profile_id=args.profile, all_white=args.all_white, ugly_gates=args.ugly_gates,
            monochrome=args.monochrome, brutal_analog=args.brutal_analog, crsf_drop_prob=args.crsf_drop,
            detector_kind=args.detector, onnx_path=args.onnx, cnn_thresh=args.cnn_thresh,
            erase_color=args.erase_color,
            save_snap=(best_snaps is None and bool(args.save_frames)),
            record_mp4=(args.record_mp4 if k == 0 else ""),
        )
        results.append(r)
        if len(r["snaps_fpv"]) >= 3 and best_snaps is None:
            best_snaps = (r["snaps_fpv"][:3], r["snaps_spec"][:3])
        print(f"Replica Real-Apt ep {k:2d} (seed {args.seed0+k}): gates={r['gates']:2d}  "
              f"end={r['crash_reason']:10s}  v={r['speed']:.2f}m/s  ekf={r['ekf_err_cm']:4.1f}cm  "
              f"det={r['det_ms']:.2f}ms", flush=True)

    gs = [r["gates"] for r in results]
    laps = sum(g >= 6 for g in gs)
    surv = sum(r["crash_reason"] == "timeout" for r in results)
    print(f"\n=== ZERO-SHOT REAL PHOTOGRAMMETRY APARTMENT (Meta Replica, {args.episodes} runs) ===")
    print(f"  Mean gates/ep:   {np.mean(gs):.2f}   (median {np.median(gs):.1f}, max {max(gs)})")
    print(f"  Full lap (>=6):  {100*laps/len(gs):.1f}%   Survived full {args.duration:.0f}s: {100*surv/len(gs):.1f}%")
    print(f"  Mean speed:      {np.mean([r['speed'] for r in results]):.2f} m/s")
    print(f"  Mean EKF error:  {np.mean([r['ekf_err_cm'] for r in results]):.1f} cm")
    if args.save_frames and best_snaps is not None:
        grid = np.vstack([np.hstack(best_snaps[0]), np.hstack(best_snaps[1])])
        cv2.imwrite(args.save_frames, grid)
        print(f"  Saved Real-Apartment FPV + Spectator montage -> {args.save_frames}")


if __name__ == "__main__":
    main()
