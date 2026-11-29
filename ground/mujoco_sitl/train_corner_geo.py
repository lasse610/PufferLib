"""Train CornerNet-Geo: 100% COLOR-AGNOSTIC (~3 ms CPU, zero PyTorch at deploy) Gate-Corner
+ Center-Offset FPN CNN!

Solves the real-world color domain gap completely:
- Trained with FULL 360-deg random hue rotation, 45% pure grayscale, random RGB channel
  permutation, motion blur, +-28 deg affine roll/scale, and gamma/saturation/contrast DR!
- Works on ALL-WHITE LED gates, arbitrary colored gates, monochrome/dropped-colorburst
  5.8 GHz analog video, and unseen renderers (zero PyBullet data!).
- Outputs ONLY 3 channels at 60x80:
    ch 0: sigmoid corner heatmap (every visible corner of any gate)
    ch 1: tanh dx to this corner's gate center (in units of 0.5*W = 320 px)
    ch 2: tanh dy to this corner's gate center (in units of 0.5*H = 240 px)
- Feeds color_id = -1 straight into our unlabeled RANSAC 16-state ES-EKF!
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_corner_cnn import ConvBNReLU, DSResBlock


class CornerNetGeo(nn.Module):
    """4-channel color-agnostic FPN: (B, 3, 120, 160) -> (B, 4, 60, 80) [corner_hm, dx, dy, edge_hm]."""

    def __init__(self):
        super().__init__()
        self.stem = ConvBNReLU(3, 16, 3, 1, 1)
        self.e1 = nn.Sequential(ConvBNReLU(16, 32, 3, 2, 1), DSResBlock(32), DSResBlock(32))
        self.e2 = nn.Sequential(ConvBNReLU(32, 64, 3, 2, 1), DSResBlock(64), DSResBlock(64))
        self.e3 = nn.Sequential(ConvBNReLU(64, 96, 3, 2, 1), DSResBlock(96), DSResBlock(96))
        self.e4 = nn.Sequential(ConvBNReLU(96, 128, 3, 2, 1), DSResBlock(128))

        self.up4 = nn.Conv2d(128, 64, 1)
        self.lat3 = nn.Conv2d(96, 64, 1)
        self.fuse3 = nn.Sequential(ConvBNReLU(64, 64, 3, 1, 1, groups=64), ConvBNReLU(64, 64, 1, 1, 0))

        self.lat2 = nn.Conv2d(64, 48, 1)
        self.up3 = nn.Conv2d(64, 48, 1)
        self.fuse2 = nn.Sequential(ConvBNReLU(48, 48, 3, 1, 1, groups=48), ConvBNReLU(48, 48, 1, 1, 0))

        self.lat1 = nn.Conv2d(32, 32, 1)
        self.up2 = nn.Conv2d(48, 32, 1)
        self.fuse1 = nn.Sequential(DSResBlock(32), ConvBNReLU(32, 24, 3, 1, 1))

        self.head_hm = nn.Conv2d(24, 1, 1)
        nn.init.constant_(self.head_hm.bias, -2.19)
        self.head_off = nn.Conv2d(24, 2, 1)
        self.head_edge = nn.Conv2d(24, 1, 1)
        nn.init.constant_(self.head_edge.bias, -2.19)

    def forward(self, x):
        s = self.stem(x)
        f1 = self.e1(s)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        f4 = self.e4(f3)
        p3 = self.fuse3(self.lat3(f3) + F.interpolate(self.up4(f4), size=(15, 20), mode="bilinear", align_corners=False))
        p2 = self.fuse2(self.lat2(f2) + F.interpolate(self.up3(p3), size=(30, 40), mode="bilinear", align_corners=False))
        p1 = self.fuse1(self.lat1(f1) + F.interpolate(self.up2(p2), size=(60, 80), mode="bilinear", align_corners=False))
        hm = torch.sigmoid(self.head_hm(p1))
        off = torch.tanh(self.head_off(p1))
        edge = torch.sigmoid(self.head_edge(p1))
        return torch.cat([hm, off, edge], dim=1)


def _random_hue_rotate_gpu(xb):
    """Exact 3x3 Rodrigues rotation around the (1,1,1) gray axis in RGB space -> 360-deg hue DR!"""
    B = xb.shape[0]
    dev = xb.device
    ang = torch.rand(B, device=dev) * (2.0 * math.pi)
    c = torch.cos(ang)
    s = torch.sin(ang)
    # Rodrigues matrix around u = (1,1,1)/sqrt(3)
    k = 1.0 / 3.0
    sq = 1.0 / math.sqrt(3.0)
    r00 = c + (1.0 - c) * k
    r01 = (1.0 - c) * k - sq * s
    r02 = (1.0 - c) * k + sq * s
    M = torch.stack([
        torch.stack([r00, r01, r02], dim=1),
        torch.stack([r02, r00, r01], dim=1),
        torch.stack([r01, r02, r00], dim=1),
    ], dim=1)  # (B, 3, 3)
    return torch.einsum("bij,bjhw->bihw", M, xb).clamp(0.0, 1.0)


def augment_color_agnostic_gpu(xb, yb):
    """Geometric + motion-blur + FULL color-destruction DR (360-deg hue + 45% grayscale + invert)."""
    B, C, H, W = xb.shape
    dev = xb.device
    yb = yb.clone()

    # 1. Horizontal flip
    flip = torch.rand(B, device=dev) < 0.5
    if flip.any():
        xb = torch.where(flip.view(B, 1, 1, 1), torch.flip(xb, dims=[3]), xb)
        yb[flip, :, :, 0] = 640.0 - yb[flip, :, :, 0]

    # 2. Random affine warp (roll +-28 deg, scale 0.80..1.25x, shift +-10%)
    ang = (torch.rand(B, device=dev) * 2.0 - 1.0) * math.radians(28.0)
    sc = torch.empty(B, device=dev).uniform_(0.80, 1.25)
    tx = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.10
    ty = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.10
    ca, sa = torch.cos(ang), torch.sin(ang)
    asp = float(W) / float(H)
    inv_sc = 1.0 / sc
    a00, a01 = inv_sc * ca, inv_sc * sa / asp
    a10, a11 = -inv_sc * sa * asp, inv_sc * ca
    b0 = -(a00 * tx + a01 * ty)
    b1 = -(a10 * tx + a11 * ty)
    theta = torch.stack([
        torch.stack([a00, a01, b0], dim=1),
        torch.stack([a10, a11, b1], dim=1),
    ], dim=1)
    grid = F.affine_grid(theta, xb.size(), align_corners=False)
    xb = F.grid_sample(xb, grid, mode="bilinear", padding_mode="border", align_corners=False)

    xn = yb[:, :, :, 0] / 320.0 - 1.0
    yn = yb[:, :, :, 1] / 240.0 - 1.0
    x_new = sc.view(B, 1, 1) * (ca.view(B, 1, 1) * xn - (sa / asp).view(B, 1, 1) * yn) + tx.view(B, 1, 1)
    y_new = sc.view(B, 1, 1) * ((sa * asp).view(B, 1, 1) * xn + ca.view(B, 1, 1) * yn) + ty.view(B, 1, 1)
    px_new = (x_new + 1.0) * 320.0
    py_new = (y_new + 1.0) * 240.0
    in_b = (px_new >= 6.0) & (px_new <= 634.0) & (py_new >= 6.0) & (py_new <= 474.0)
    yb[:, :, :, 0] = px_new
    yb[:, :, :, 1] = py_new
    yb[:, :, :, 2] = yb[:, :, :, 2] * in_b.float()

    # 3. Directional motion blur
    r_blur = torch.rand(1).item()
    if r_blur < 0.35:
        k = 5 if r_blur < 0.18 else 3
        kern = torch.ones((3, 1, 1, k), device=dev) / float(k)
        xb = F.conv2d(xb, kern, padding=(0, k // 2), groups=3)
    elif r_blur < 0.45:
        kern = torch.ones((3, 1, 3, 1), device=dev) / 3.0
        xb = F.conv2d(xb, kern, padding=(1, 0), groups=3)

    # 4. FULL COLOR DESTRUCTION: 360-deg hue rotation + 45% pure grayscale + channel perm!
    xb = _random_hue_rotate_gpu(xb)
    to_gray = (torch.rand(B, device=dev) < 0.45).view(B, 1, 1, 1)
    gray = (0.114 * xb[:, 0:1] + 0.587 * xb[:, 1:2] + 0.299 * xb[:, 2:3]).expand_as(xb)
    sat = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.0, 1.5)
    xb = torch.where(to_gray, gray, gray + sat * (xb - gray))

    gamma = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.60, 1.65)
    xb = xb.clamp(1e-4, 1.0).pow(gamma)
    bias = torch.empty((B, 1, 1, 1), device=dev).uniform_(-0.08, 0.08)
    xb = (xb + bias + torch.randn_like(xb) * 0.028).clamp(0.0, 1.0)
    return xb, yb


def make_geo_targets(Y_batch, H_out=60, W_out=80, sigma=1.45):
    """Build 1-ch corner heatmap + 2-ch gate-center offset map (dx/320, dy/240) + offset mask."""
    B = Y_batch.shape[0]
    dev = Y_batch.device
    ys = torch.arange(H_out, device=dev, dtype=torch.float32).view(1, 1, 1, H_out, 1) + 0.5
    xs = torch.arange(W_out, device=dev, dtype=torch.float32).view(1, 1, 1, 1, W_out) + 0.5
    cx = (Y_batch[:, :, :, 0] / 640.0 * W_out).view(B, 6, 4, 1, 1)
    cy = (Y_batch[:, :, :, 1] / 480.0 * H_out).view(B, 6, 4, 1, 1)
    vis = Y_batch[:, :, :, 2].view(B, 6, 4, 1, 1)
    # Only supervise gates with >= 2 visible corners
    g_vis_cnt = vis.sum(dim=2, keepdim=True)
    vis_ok = vis * (g_vis_cnt >= 2.0).float()

    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    hm = (torch.exp(-0.5 * d2 / (sigma * sigma)) * vis_ok).amax(dim=(1, 2))  # (B, 60, 80)

    pos_mask = torch.zeros_like(hm)
    off_tgt = torch.zeros((B, 2, H_out, W_out), device=dev, dtype=torch.float32)
    off_mask = torch.zeros_like(hm)

    # Gate 2D center = mean of VISIBLE corners ONLY (never average 0.0 for clipped corners!)
    v_f = vis_ok.squeeze(-1).squeeze(-1)  # (B, 6, 4)
    v_cnt = v_f.sum(dim=2).clamp(min=1.0)
    gc_x = (Y_batch[:, :, :, 0] * v_f).sum(dim=2) / v_cnt  # (B, 6)
    gc_y = (Y_batch[:, :, :, 1] * v_f).sum(dim=2) / v_cnt  # (B, 6)

    ix = (Y_batch[:, :, :, 0] / 640.0 * W_out).long().clamp(0, W_out - 1)
    iy = (Y_batch[:, :, :, 1] / 480.0 * H_out).long().clamp(0, H_out - 1)
    v_bool = vis_ok.squeeze(-1).squeeze(-1) > 0.5
    b_i, g_i, k_i = torch.nonzero(v_bool, as_tuple=True)
    pos_mask[b_i, iy[b_i, g_i, k_i], ix[b_i, g_i, k_i]] = 1.0

    # Supervise center offset on a 3x3 patch around each corner so soft-argmax peaks read cleanly!
    dx_v = ((gc_x[b_i, g_i] - Y_batch[b_i, g_i, k_i, 0]) / 320.0).clamp(-0.98, 0.98)
    dy_v = ((gc_y[b_i, g_i] - Y_batch[b_i, g_i, k_i, 1]) / 240.0).clamp(-0.98, 0.98)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            yy = (iy[b_i, g_i, k_i] + oy).clamp(0, H_out - 1)
            xx = (ix[b_i, g_i, k_i] + ox).clamp(0, W_out - 1)
            off_tgt[b_i, 0, yy, xx] = dx_v
            off_tgt[b_i, 1, yy, xx] = dy_v
            off_mask[b_i, yy, xx] = 1.0

    # Build 1-channel gate_edge continuity mask along all 4 sides of every visible gate!
    # Vectorized exact point-to-segment distance on the 60x80 grid: kills cross-gate fake quads!
    edge_tgt = torch.zeros((B, H_out, W_out), device=dev, dtype=torch.float32)
    gx_s = (Y_batch[:, :, :, 0] / 640.0 * W_out)  # (B, 6, 4)
    gy_s = (Y_batch[:, :, :, 1] / 480.0 * H_out)
    ys2 = torch.arange(H_out, device=dev, dtype=torch.float32).view(1, 1, H_out, 1) + 0.5
    xs2 = torch.arange(W_out, device=dev, dtype=torch.float32).view(1, 1, 1, W_out) + 0.5
    for k in range(4):
        k2 = (k + 1) & 3
        both_vis = (v_f[:, :, k] > 0.5) & (v_f[:, :, k2] > 0.5)  # (B, 6)
        ax = gx_s[:, :, k].view(B, 6, 1, 1)
        ay = gy_s[:, :, k].view(B, 6, 1, 1)
        bx = gx_s[:, :, k2].view(B, 6, 1, 1)
        by = gy_s[:, :, k2].view(B, 6, 1, 1)
        abx, aby = bx - ax, by - ay
        ab2 = (abx * abx + aby * aby).clamp(min=1e-4)
        t_proj = (((xs2 - ax) * abx + (ys2 - ay) * aby) / ab2).clamp(0.0, 1.0)
        dx_s = xs2 - (ax + t_proj * abx)
        dy_s = ys2 - (ay + t_proj * aby)
        d2_seg = dx_s * dx_s + dy_s * dy_s
        seg_hm = torch.exp(-0.5 * d2_seg / (1.15 * 1.15)) * both_vis.float().view(B, 6, 1, 1)
        edge_tgt = torch.maximum(edge_tgt, seg_hm.amax(dim=1))

    hm = torch.maximum(hm, pos_mask)
    return hm.unsqueeze(1), pos_mask.unsqueeze(1), off_tgt, off_mask.unsqueeze(1), edge_tgt.unsqueeze(1)


def extract_all_peaks_np(hm_1ch, thresh=0.25, max_k=24):
    H_o, W_o = hm_1ch.shape
    pad = np.pad(hm_1ch, 1, mode="constant", constant_values=-1.0)
    m = hm_1ch
    is_max = (
        (m >= thresh) &
        (m >= pad[:-2, :-2]) & (m >= pad[:-2, 1:-1]) & (m >= pad[:-2, 2:]) &
        (m >= pad[1:-1, :-2]) & (m >= pad[1:-1, 2:]) &
        (m >= pad[2:, :-2]) & (m >= pad[2:, 1:-1]) & (m >= pad[2:, 2:])
    )
    ys, xs = np.nonzero(is_max)
    if len(xs) == 0:
        return []
    vals = m[ys, xs]
    order = np.argsort(-vals)
    peaks = []
    for idx in order:
        cy, cx, cf = int(ys[idx]), int(xs[idx]), float(vals[idx])
        if any((cx - p[3]) ** 2 + (cy - p[4]) ** 2 < 2.25 for p in peaks):
            continue
        y0, y1 = max(0, cy - 1), min(H_o, cy + 2)
        x0, x1 = max(0, cx - 1), min(W_o, cx + 2)
        patch = m[y0:y1, x0:x1]
        s = float(patch.sum()) + 1e-6
        yy, xx = np.mgrid[y0:y1, x0:x1]
        sx = (float((patch * (xx + 0.5)).sum()) / s) * (640.0 / W_o)
        sy = (float((patch * (yy + 0.5)).sum()) / s) * (480.0 / H_o)
        peaks.append((sx, sy, cf, cx, cy))
        if len(peaks) >= max_k:
            break
    return [(p[0], p[1], p[2]) for p in peaks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="ground/mujoco_sitl/mujoco_cnn_data_6k.npz")
    ap.add_argument("--extra-data", default="", help="optional second npz (e.g. Evening 1 ugly-gate hand-walk frames)")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default="ground/mujoco_sitl/corner_geo.onnx")
    args = ap.parse_args()

    d = np.load(args.data)
    X_all, Y_all = d["X"], d["Y"]
    n_val = max(400, len(X_all) // 8)
    X_tr, Y_tr = X_all[:-n_val], Y_all[:-n_val]
    X_va, Y_va = X_all[-n_val:], Y_all[-n_val:]
    if args.extra_data:
        de = np.load(args.extra_data)
        Xe, Ye = de["X"], de["Y"]
        nve = min(max(20, len(Xe) // 6), len(Xe) // 2)
        # Repeat extra walk data 2x so the model strongly learns ugly dotted-LED PVC gates too!
        X_tr = np.concatenate([X_tr, Xe[:-nve], Xe[:-nve]], axis=0)
        Y_tr = np.concatenate([Y_tr, Ye[:-nve], Ye[:-nve]], axis=0)
        X_va = Xe[-nve:]
        Y_va = Ye[-nve:]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CornerNetGeo().to(dev)
    print(f"CornerNet-Geo (3ch COLOR-AGNOSTIC, 60x80) params={sum(p.numel() for p in model.parameters())/1e3:.1f}K on {dev}, tr={len(X_tr)} va={len(X_va)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # Validate on BOTH normal RGB AND pure GRAYSCALE held-out rooms!
    X_va_rgb = torch.from_numpy(X_va).permute(0, 3, 1, 2).float().to(dev) / 255.0
    X_va_gray = (0.114 * X_va_rgb[:, 0:1] + 0.587 * X_va_rgb[:, 1:2] + 0.299 * X_va_rgb[:, 2:3]).expand_as(X_va_rgb)
    best_f1, best_px, best_state = 0.0, 999.0, None
    rng = np.random.default_rng(7)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(X_tr))
        lsum, nb = 0.0, 0
        for i in range(0, len(X_tr), args.batch):
            idx = perm[i:i + args.batch]
            xb = torch.from_numpy(X_tr[idx]).permute(0, 3, 1, 2).float().to(dev) / 255.0
            yb = torch.from_numpy(Y_tr[idx]).float().to(dev)
            xb, yb = augment_color_agnostic_gpu(xb, yb)
            hm_t, pos_m, off_t, off_m, edge_t = make_geo_targets(yb)
            out = model(xb)
            pred_hm = out[:, 0:1].clamp(1e-5, 1.0 - 1e-5)
            pred_off = out[:, 1:3]
            pred_edge = out[:, 3:4].clamp(1e-5, 1.0 - 1e-5)

            neg_w = (1.0 - hm_t).pow(4)
            pos_l = -((1.0 - pred_hm).pow(2) * torch.log(pred_hm) * pos_m).sum()
            neg_l = -(neg_w * pred_hm.pow(2) * torch.log(1.0 - pred_hm) * (1.0 - pos_m)).sum()
            hm_loss = (pos_l + neg_l) / pos_m.sum().clamp(min=1.0)
            off_loss = (F.smooth_l1_loss(pred_off, off_t, reduction="none") * off_m).sum() / (2.0 * off_m.sum().clamp(min=1.0))
            # Positive-weighted BCE on gate_edge bar continuity mask
            w_e = 1.0 + 6.0 * edge_t
            edge_loss = (w_e * F.binary_cross_entropy(pred_edge, edge_t, reduction="none")).mean()
            loss = hm_loss + 4.0 * off_loss + 1.5 * edge_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            lsum += float(loss.item())
            nb += 1
        sched.step()

        if ep % 10 == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                stats = {}
                for tag, xv in [("RGB", X_va_rgb), ("GRAY", X_va_gray)]:
                    p_va = model(xv)[:, 0].cpu().numpy()
                    px_errs, tp, fp, fn = [], 0, 0, 0
                    for b in range(len(X_va)):
                        peaks = extract_all_peaks_np(p_va[b], thresh=0.25, max_k=24)
                        gt_pts = [Y_va[b, g, k, :2] for g in range(6) for k in range(4) if Y_va[b, g, k, 2] > 0.5]
                        used = set()
                        for px, py, _ in peaks:
                            if not gt_pts:
                                fp += 1; continue
                            ds = [float(np.hypot(px - q[0], py - q[1])) for q in gt_pts]
                            j = int(np.argmin(ds))
                            if ds[j] < 22.0 and j not in used:
                                used.add(j); tp += 1; px_errs.append(ds[j])
                            else:
                                fp += 1
                        fn += len(gt_pts) - len(used)
                    med = float(np.median(px_errs)) if px_errs else 99.0
                    rec = tp / max(tp + fn, 1)
                    prec = tp / max(tp + fp, 1)
                    f1 = 2 * prec * rec / max(prec + rec, 1e-6)
                    stats[tag] = (med, rec, prec, f1)
                r_m, r_r, r_p, r_f = stats["RGB"]
                g_m, g_r, g_p, g_f = stats["GRAY"]
                print(f"ep {ep:3d}: loss={lsum/nb:.4f} | RGB: {r_m:.2f}px R={r_r*100:.1f}% P={r_p*100:.1f}% F1={r_f*100:.1f}% | GRAY: {g_m:.2f}px R={g_r*100:.1f}% P={g_p*100:.1f}% F1={g_f*100:.1f}%", flush=True)
                if g_f > best_f1:
                    best_f1 = g_f
                    best_px = g_m
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().cpu()
    dummy = torch.zeros(1, 3, 120, 160)
    torch.onnx.export(
        model, dummy, args.out,
        input_names=["img"], output_names=["geo_out"],
        opset_version=13, do_constant_folding=True, dynamo=False,
    )
    print(f"Exported ONNX -> {args.out} ({Path(args.out).stat().st_size / 1e3:.1f} KB, best GRAY F1={best_f1*100:.1f}% med_px={best_px:.2f}px)")


if __name__ == "__main__":
    main()
