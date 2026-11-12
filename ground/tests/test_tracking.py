"""Tracking pipeline on synthetic data. Thresholds are loose bounds on the accuracy that
tools/synth_accuracy.py reports; run that script for the full numbers."""

import copy

import cv2
import numpy as np
import pytest

from quat import quat_exp, quat_to_matrix, rotation_angle_deg
from tracking import calib, synth
from tracking.detect import DetectConfig, detect_blobs
from tracking.filter import PoseFilter
from tracking.pose import estimate_pose, layout_separation
from tracking.triangulate import match_and_triangulate

import sys
from conftest import GROUND
sys.path.insert(0, str(GROUND / "tools"))
import synth_accuracy  # noqa: E402


def render_blobs(centers, size=(320, 240), sigma=1.0, peak=255.0):
    ys, xs = np.mgrid[0:size[1], 0:size[0]]
    img = np.full((size[1], size[0]), 10.0)
    for cx, cy in centers:
        img += peak * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_detect_subpixel_centroid():
    rng = np.random.default_rng(0)
    centers = rng.uniform(20, 200, (4, 2)) + np.array([[0, 0], [60, 0], [0, 30], [80, 20]])
    img = render_blobs(centers, peak=180.0)
    found, areas = detect_blobs(img, DetectConfig(threshold=60))
    assert len(found) == 4
    err = [np.min(np.linalg.norm(found - c, axis=1)) for c in centers]
    print(f"\ndetection centroid error (noise-free render): max {max(err):.3f} px")
    assert max(err) < 0.03


def test_detect_size_filter_and_clutter():
    img = render_blobs([(50.3, 60.7)], peak=200.0)
    img[150:190, 150:200] = 255  # large bright area (lamp, window)
    found, _ = detect_blobs(img, DetectConfig(threshold=100, max_area=400))
    assert len(found) == 1 and np.linalg.norm(found[0] - [50.3, 60.7]) < 0.06
    many = render_blobs([(10 + 15 * i, 20) for i in range(20)])
    assert len(detect_blobs(many, DetectConfig(threshold=100, max_blobs=16))[0]) == 0


def test_intrinsics_from_synthetic_checkerboards():
    K_true = np.array([[300.0, 0, 322.0], [0, 300.0, 238.0], [0, 0, 1]])
    pattern, square = (9, 6), 0.025
    board = np.full((7 * 60 + 120, 10 * 60 + 120), 255, np.uint8)  # 60 px squares + margin
    for r in range(7):
        for c in range(10):
            if (r + c) % 2 == 0:
                board[60 + r * 60:120 + r * 60, 60 + c * 60:120 + c * 60] = 0
    # board pixel (u, v) -> board metres; corner (0, 0) at pixel (120, 120)
    S = np.array([[square / 60, 0, -120 * square / 60], [0, square / 60, -120 * square / 60], [0, 0, 1]])
    rng = np.random.default_rng(0)
    corner_sets = []
    for _ in range(12):
        R = quat_to_matrix(quat_exp(rng.normal(0, 0.35, 3)))
        t = np.array([rng.uniform(-0.1, 0.0), rng.uniform(-0.08, 0.0), rng.uniform(0.35, 0.5)])
        H = K_true @ np.column_stack([R[:, 0], R[:, 1], t]) @ S
        img = cv2.warpPerspective(board, H, (640, 480), borderValue=128)
        found = calib.find_checkerboard(img, pattern)
        if found is not None:
            corner_sets.append(found)
    assert len(corner_sets) >= 8
    K, dist, rms = calib.calibrate_intrinsics(corner_sets, (640, 480), pattern, square)
    print(f"\nintrinsics: fx {K[0, 0]:.2f} fy {K[1, 1]:.2f} (true 300), rms {rms:.3f} px")
    assert abs(K[0, 0] - 300) < 3 and abs(K[1, 1] - 300) < 3 and rms < 0.3


def test_triangulation_true_calibration():
    rng = np.random.default_rng(0)
    cams = synth.room_cameras(3, seed=2)
    pts = synth.wand_path(200, rng)
    err = []
    for p in pts:
        obs, _ = synth.observe(cams, p[None], 0.2, rng=rng)
        found = match_and_triangulate(cams, [c.undistort(o) for c, o in zip(cams, obs)])
        err.append(np.linalg.norm(found[0][0] - p))
    print(f"\ntriangulation (true calibration, 0.2 px): mean {1000 * np.mean(err):.2f} mm")
    assert np.mean(err) < 0.005


def test_multi_led_correspondence():
    rng = np.random.default_rng(1)
    cams = synth.room_cameras(3, seed=3)
    q = quat_exp([0.2, -0.1, 1.0])
    X = synth.led_world(synth.DEFAULT_LAYOUT, np.array([1.4, 1.8, 1.1]), q)
    obs, _ = synth.observe(cams, X, 0.2, rng=rng)
    found = match_and_triangulate(cams, [c.undistort(o) for c, o in zip(cams, obs)])
    assert len(found) == 4
    for Xf, views, _ in found:
        assert len(views) == 3 and np.min(np.linalg.norm(X - Xf, axis=1)) < 0.006


def test_pose_kabsch_and_labeling():
    rng = np.random.default_rng(0)
    L = synth.DEFAULT_LAYOUT
    assert layout_separation(L) > 0.008
    for _ in range(50):
        q = quat_exp(rng.normal(0, 1.0, 3))
        p = rng.uniform(0, 2, 3)
        perm = rng.permutation(4)
        W = synth.led_world(L, p, q)[perm]
        R, t, rms, assign = estimate_pose(W, L)
        assert rms < 1e-9 and rotation_angle_deg(R, quat_to_matrix(q)) < 1e-4
        np.testing.assert_allclose(t, p, atol=1e-9)
        np.testing.assert_array_equal(perm[assign], np.arange(4))
    # three points need a prior; with one, the right pose is found
    W = synth.led_world(L, p, q)[:3] + rng.normal(0, 0.001, (3, 3))
    assert estimate_pose(W, L) is None
    R, *_ = estimate_pose(W, L, prior_R=quat_to_matrix(q) @ quat_to_matrix(quat_exp([0.05, 0, 0])))
    assert rotation_angle_deg(R, quat_to_matrix(q)) < 5


def test_filter_tracks_constant_motion():
    f = PoseFilter()
    w = np.array([0.5, -1.0, 2.0])
    v = np.array([0.3, -0.2, 0.1])
    for k in range(300):
        t = 0.01 * k
        f.update(t, v * t, quat_exp(w * t))  # constant body rate about a fixed axis
    pos, vel, q, omega = f.predict(3.0)
    np.testing.assert_allclose(vel, v, atol=1e-3)
    np.testing.assert_allclose(omega, w, atol=1e-3)


def test_filter_rate_is_body_frame():
    """Constant BODY rate from a tilted start: q(t) = q0 * exp(w t). From the identity the
    body and world rates coincide, so only a non-identity start catches a frame mix-up
    (the world-frame rate here is R(q) w, which differs from w)."""
    from quat import quat_mul
    f = PoseFilter()
    q0 = quat_exp([0.6, -0.4, 1.2])
    w = np.array([0.5, -1.0, 2.0])
    for k in range(300):
        t = 0.01 * k
        f.update(t, np.zeros(3), quat_mul(q0, quat_exp(w * t)))
    _, _, q, omega = f.predict(3.0)
    np.testing.assert_allclose(omega, w, atol=1e-3)
    world = quat_to_matrix(q) @ w
    assert np.linalg.norm(world - w) > 0.5      # the test distinguishes the two frames


@pytest.fixture(scope="module")
def calibrated():
    rng = np.random.default_rng(0)
    truth = synth.room_cameras(3, seed=0)
    cams, stats = synth_accuracy.run_calibration(truth, 0.2, rng, n_wand=1500, n_stick=200)
    return truth, cams, stats, rng


def test_calibration_recovery(calibrated):
    truth, cams, stats, _ = calibrated
    print(f"\ncalibration: BA rms {stats['ba_rms_px']:.3f} px, camera position error "
          f"{np.round(stats['cam_pos_err_mm'], 1).tolist()} mm, rotation "
          f"{np.round(stats['cam_rot_err_deg'], 3).tolist()} deg")
    assert stats["ba_rms_px"] < 0.3
    assert max(stats["cam_pos_err_mm"]) < 15 and max(stats["cam_rot_err_deg"]) < 0.2


def test_end_to_end_flight_accuracy(calibrated):
    truth, cams, _, rng = calibrated
    f = synth_accuracy.flight(cams, truth, synth.DEFAULT_LAYOUT, 0.2, rng, seconds=6.0)
    summary = {k: float(np.mean(f[k])) for k in ("pos_mm", "att_deg", "vel_mps", "omega_rps")}
    print(f"\nflight (estimated calibration): tracked {f['tracked_frac']:.2f}, "
          + ", ".join(f"{k} {v:.3f}" for k, v in summary.items()))
    assert f["tracked_frac"] > 0.8
    assert summary["pos_mm"] < 6 and np.percentile(f["pos_mm"], 95) < 15
    assert summary["att_deg"] < 4 and np.percentile(f["att_deg"], 95) < 10
    assert summary["vel_mps"] < 0.08 and summary["omega_rps"] < 1.0


@pytest.mark.parametrize("layout", sorted(synth.LAYOUTS))
def test_layout_sees_takeoff_and_target(layout):
    """Each camera layout: the take-off spot (below the target) and the target itself are in
    view of at least 2 cameras (15 px from the edge) for every placement jitter, and the
    target and waypoint range sit inside the layout's safety box."""
    L = synth.LAYOUTS[layout]
    lo, hi = (np.array(b) for b in L["box"])
    target = np.array(L["target"])
    assert np.all(target[:2] >= lo[:2] + 0.2) and np.all(target[:2] <= hi[:2] - 0.2)
    for b in L["waypoints"]:
        assert np.all(np.array(b) >= lo) and np.all(np.array(b) <= hi)
    for seed in range(20):
        cams = synth.room_cameras(3, seed=seed, layout=layout)
        for p in (target * [1, 1, 0] + [0, 0, 0.02], target):
            seen = 0
            for cam in cams:
                px, d = cam.project(p[None])
                seen += bool(d[0] > 0 and 15 <= px[0, 0] < 305 and 15 <= px[0, 1] < 225)
            assert seen >= 2, (layout, seed, p)


def test_stamp_offset_estimator_recovers_delay():
    """tools/stamp_offset.py: frames exposed at random phase, stamped D after exposure."""
    import stamp_offset
    rng = np.random.default_rng(0)
    period, D = 1 / 187, 0.0073
    t_exp = rng.uniform(0, period) + np.arange(0, 30.0, period)   # exposure times
    on = np.sort(rng.uniform(1, 29, 60))
    on = on[np.r_[True, np.diff(on) > 0.3]]                        # events >= 0.3 s apart
    lit = np.zeros(len(t_exp), bool)
    for t0 in on:
        lit |= (t_exp >= t0) & (t_exp < t0 + 0.15)
    frames = list(zip(t_exp + D, lit))
    est, delays = stamp_offset.estimate_offset(on, frames, period)
    assert len(delays) == len(on)
    assert abs(est - D) < 0.0006            # +-0.6 ms with ~40 events
    assert delays.min() >= D - 1e-9 and delays.max() <= D + period + 1e-9
    # A frame the reader skipped makes the first seen frame one period late: that event is
    # dropped, and the median shrugs off any that slip through.
    late = [(t + period if abs(t - D - on[3]) < period else t, v) for t, v in frames]
    est2, d2 = stamp_offset.estimate_offset(on, late, period, skipped=[on[3] + D])
    assert len(d2) == len(on) - 1 and abs(est2 - D) < 0.0006


def test_sitl_render_merges_close_leds_and_resolves_far_ones():
    """sitl/render.py runs the real detector on rendered spots: two LEDs 2 px apart are one
    blob, 6 px apart two unbiased blobs; an LED seen from behind is invisible."""
    from sitl import render
    from tracking.detect import DetectConfig
    rng = np.random.default_rng(0)
    c = np.array([100.3, 80.6])
    for sep, n in [(2.0, 1), (6.0, 2)]:
        px = np.array([c, c + [sep, 0]])
        b = render.render_detect(px, np.array([3.0, 3.0]), (320, 240), 0.8, 2.0, rng, DetectConfig())
        assert len(b) == n, sep
    b = b[np.argsort(b[:, 0])]
    assert np.abs(b - px).max() < 0.15
    lv = render.brightness(np.zeros((1, 3)), np.array([[0, 0, 1.0]]), [0, 0, -2.0], 3.0, 60.0)
    assert lv[0] == 0.0
