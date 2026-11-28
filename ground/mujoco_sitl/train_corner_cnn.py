"""Train CornerNet v3: fast (~3 ms CPU, zero PyTorch at deploy) 6-channel Gate-Corner FPN CNN
at 60x80 resolution with full-res 120x160 stem, residual depthwise-separable blocks,
real-time GPU geometric + photometric domain randomization (motion blur, affine roll/scale,
saturation/gamma/contrast/color-balance DR), and exact CenterNet focal loss.

Trained strictly on MuJoCo frames (zero PyBullet data) to prove genuine cross-engine
vision generalization!
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, ci, co, k=3, s=1, p=1, groups=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, k, stride=s, padding=p, groups=groups, bias=False),
            nn.BatchNorm2d(co),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class DSResBlock(nn.Module):
    """Fast depthwise-separable residual block (high receptive field, tiny CPU cost)."""

    def __init__(self, ch):
        super().__init__()
        self.dw = ConvBNReLU(ch, ch, k=3, s=1, p=1, groups=ch)
        self.pw = nn.Sequential(
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.pw(self.dw(x)))


class CornerNet(nn.Module):
    """CornerNet v3: full-res 120x160 stem -> 4-stage DS-Res FPN -> (B, 6, 60, 80) heatmaps."""

    def __init__(self, out_ch=6):
        super().__init__()
        # Full-res 120x160 stem preserves thin 2-px gate bars before first stride-2!
        self.stem = ConvBNReLU(3, 16, 3, 1, 1)                                             # 120x160
        self.e1 = nn.Sequential(ConvBNReLU(16, 32, 3, 2, 1), DSResBlock(32), DSResBlock(32))  # 60x80
        self.e2 = nn.Sequential(ConvBNReLU(32, 64, 3, 2, 1), DSResBlock(64), DSResBlock(64))  # 30x40
        self.e3 = nn.Sequential(ConvBNReLU(64, 96, 3, 2, 1), DSResBlock(96), DSResBlock(96))  # 15x20
        self.e4 = nn.Sequential(ConvBNReLU(96, 128, 3, 2, 1), DSResBlock(128))                # 8x10

        self.up4 = nn.Conv2d(128, 64, 1)
        self.lat3 = nn.Conv2d(96, 64, 1)
        self.fuse3 = nn.Sequential(ConvBNReLU(64, 64, 3, 1, 1, groups=64), ConvBNReLU(64, 64, 1, 1, 0))

        self.lat2 = nn.Conv2d(64, 48, 1)
        self.up3 = nn.Conv2d(64, 48, 1)
        self.fuse2 = nn.Sequential(ConvBNReLU(48, 48, 3, 1, 1, groups=48), ConvBNReLU(48, 48, 1, 1, 0))

        self.lat1 = nn.Conv2d(32, 32, 1)
        self.up2 = nn.Conv2d(48, 32, 1)
        self.fuse1 = nn.Sequential(DSResBlock(32), ConvBNReLU(32, 24, 3, 1, 1))

        self.head = nn.Conv2d(24, out_ch, 1)
        nn.init.constant_(self.head.bias, -2.19)  # sigmoid(-2.19) ~ 0.10 (CenterNet init)

    def forward(self, x):
        s = self.stem(x)   # 120x160
        f1 = self.e1(s)    # 60x80
        f2 = self.e2(f1)   # 30x40
        f3 = self.e3(f2)   # 15x20
        f4 = self.e4(f3)   # 8x10
        p3 = self.fuse3(self.lat3(f3) + F.interpolate(self.up4(f4), size=(15, 20), mode="bilinear", align_corners=False))
        p2 = self.fuse2(self.lat2(f2) + F.interpolate(self.up3(p3), size=(30, 40), mode="bilinear", align_corners=False))
        p1 = self.fuse1(self.lat1(f1) + F.interpolate(self.up2(p2), size=(60, 80), mode="bilinear", align_corners=False))
        return torch.sigmoid(self.head(p1))


def augment_batch_gpu(xb, yb):
    """Real-time GPU geometric + photometric DR (affine roll/scale/shift + directional blur +
    gamma/contrast/saturation/color-balance/noise) with exact corner label transform!"""
    B, C, H, W = xb.shape
    dev = xb.device
    yb = yb.clone()

    # 1. Random horizontal flip (per-sample!)
    flip = torch.rand(B, device=dev) < 0.5
    if flip.any():
        xb = torch.where(flip.view(B, 1, 1, 1), torch.flip(xb, dims=[3]), xb)
        yb[flip, :, :, 0] = 640.0 - yb[flip, :, :, 0]

    # 2. Random affine warp (roll +-28 deg, scale 0.80..1.25x, shift +-10%)
    ang = (torch.rand(B, device=dev) * 2.0 - 1.0) * math.radians(28.0)
    sc = torch.empty(B, device=dev).uniform_(0.80, 1.25)
    tx = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.10  # normalized [-1, 1]
    ty = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.10
    ca, sa = torch.cos(ang), torch.sin(ang)

    # Pixel-aspect-corrected 2D rotation + scale in normalized [-1, 1] coords (aspect = W/H = 4/3)
    asp = float(W) / float(H)
    # Forward map x_out = M_fwd * x_in + t; grid_sample needs inverse map x_in = M_inv * (x_out - t)
    inv_sc = 1.0 / sc
    a00 = inv_sc * ca
    a01 = inv_sc * sa / asp
    a10 = -inv_sc * sa * asp
    a11 = inv_sc * ca
    b0 = -(a00 * tx + a01 * ty)
    b1 = -(a10 * tx + a11 * ty)
    theta = torch.stack([
        torch.stack([a00, a01, b0], dim=1),
        torch.stack([a10, a11, b1], dim=1),
    ], dim=1)  # (B, 2, 3)
    grid = F.affine_grid(theta, xb.size(), align_corners=False)
    xb = F.grid_sample(xb, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Apply exact forward map to corner labels in normalized [-1, 1] coords!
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

    # 3. Directional motion blur (horizontal yaw-turn smear & mild vertical blur!)
    r_blur = torch.rand(1).item()
    if r_blur < 0.35:
        k = 5 if r_blur < 0.18 else 3
        kern = torch.ones((3, 1, 1, k), device=dev) / float(k)
        xb = F.conv2d(xb, kern, padding=(0, k // 2), groups=3)
    elif r_blur < 0.45:
        kern = torch.ones((3, 1, 3, 1), device=dev) / 3.0
        xb = F.conv2d(xb, kern, padding=(1, 0), groups=3)

    # 4. Photometric DR: gamma, saturation, contrast, per-channel white-balance, analog noise
    gamma = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.65, 1.55)
    xb = xb.clamp(1e-4, 1.0).pow(gamma)

    gray = xb.mean(dim=1, keepdim=True)
    sat = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.45, 1.45)
    xb = gray + sat * (xb - gray)

    ch_gain = torch.empty((B, 3, 1, 1), device=dev).uniform_(0.85, 1.18)
    bias = torch.empty((B, 1, 1, 1), device=dev).uniform_(-0.08, 0.08)
    xb = (xb * ch_gain + bias + torch.randn_like(xb) * 0.028).clamp(0.0, 1.0)
    return xb, yb


def make_heatmaps(Y_batch, H_out=60, W_out=80, sigma=1.45):
    """(B, 6, 4, 3) pixel corners -> (target[B,6,60,80], pos_mask[B,6,60,80])."""
    B = Y_batch.shape[0]
    dev = Y_batch.device
    ys = torch.arange(H_out, device=dev, dtype=torch.float32).view(1, 1, 1, H_out, 1) + 0.5
    xs = torch.arange(W_out, device=dev, dtype=torch.float32).view(1, 1, 1, 1, W_out) + 0.5
    cx = (Y_batch[:, :, :, 0] / 640.0 * W_out).view(B, 6, 4, 1, 1)
    cy = (Y_batch[:, :, :, 1] / 480.0 * H_out).view(B, 6, 4, 1, 1)
    vis = Y_batch[:, :, :, 2].view(B, 6, 4, 1, 1)
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    hm = (torch.exp(-0.5 * d2 / (sigma * sigma)) * vis).max(dim=2).values

    pos_mask = torch.zeros_like(hm)
    ix = (Y_batch[:, :, :, 0] / 640.0 * W_out).long().clamp(0, W_out - 1)
    iy = (Y_batch[:, :, :, 1] / 480.0 * H_out).long().clamp(0, H_out - 1)
    v_bool = Y_batch[:, :, :, 2] > 0.5
    b_idx, g_idx, k_idx = torch.nonzero(v_bool, as_tuple=True)
    pos_mask[b_idx, g_idx, iy[b_idx, g_idx, k_idx], ix[b_idx, g_idx, k_idx]] = 1.0
    hm = torch.maximum(hm, pos_mask)
    return hm, pos_mask


def extract_peaks_np(hm_1ch, thresh=0.25, max_k=4):
    """3x3 NMS (1.5-cell min spacing so distant/oblique gates stay sharp!) + soft-argmax."""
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
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default="ground/mujoco_sitl/corner_net.onnx")
    args = ap.parse_args()

    d = np.load(args.data)
    X_all, Y_all = d["X"], d["Y"]
    N = len(X_all)
    n_val = max(400, N // 8)
    X_tr, Y_tr = X_all[:-n_val], Y_all[:-n_val]
    X_va, Y_va = X_all[-n_val:], Y_all[-n_val:]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CornerNet(6).to(dev)
    print(f"CornerNet v3 (6ch, 60x80, DS-Res FPN) params={sum(p.numel() for p in model.parameters())/1e3:.1f}K on {dev}, tr={len(X_tr)} va={len(X_va)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    X_va_t = torch.from_numpy(X_va).permute(0, 3, 1, 2).float().to(dev) / 255.0
    best_f1, best_px, best_state = 0.0, 999.0, None
    rng = np.random.default_rng(42)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(X_tr))
        lsum, nb = 0.0, 0
        for i in range(0, len(X_tr), args.batch):
            idx = perm[i:i + args.batch]
            xb = torch.from_numpy(X_tr[idx]).permute(0, 3, 1, 2).float().to(dev) / 255.0
            yb = torch.from_numpy(Y_tr[idx]).float().to(dev)
            xb, yb = augment_batch_gpu(xb, yb)
            target, pos_mask = make_heatmaps(yb)
            pred = model(xb).clamp(1e-5, 1.0 - 1e-5)
            neg_weight = (1.0 - target).pow(4)
            pos_loss = -((1.0 - pred).pow(2) * torch.log(pred) * pos_mask).sum()
            neg_loss = -(neg_weight * pred.pow(2) * torch.log(1.0 - pred) * (1.0 - pos_mask)).sum()
            num_pos = pos_mask.sum().clamp(min=1.0)
            loss = (pos_loss + neg_loss) / num_pos
            opt.zero_grad()
            loss.backward()
            opt.step()
            lsum += float(loss.item())
            nb += 1
        sched.step()

        if ep % 10 == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                p_va = model(X_va_t).cpu().numpy()
                px_errs = []
                tp = fp = fn = 0
                for b in range(len(X_va)):
                    for g in range(6):
                        peaks = extract_peaks_np(p_va[b, g], thresh=0.25, max_k=4)
                        gt_pts = [Y_va[b, g, k, :2] for k in range(4) if Y_va[b, g, k, 2] > 0.5]
                        used = set()
                        for px, py, _ in peaks:
                            if not gt_pts:
                                fp += 1
                                continue
                            ds = [float(np.hypot(px - q[0], py - q[1])) for q in gt_pts]
                            j = int(np.argmin(ds))
                            if ds[j] < 22.0 and j not in used:
                                used.add(j)
                                tp += 1
                                px_errs.append(ds[j])
                            else:
                                fp += 1
                        fn += len(gt_pts) - len(used)
                med_px = float(np.median(px_errs)) if px_errs else 99.0
                rec = tp / max(tp + fn, 1)
                prec = tp / max(tp + fp, 1)
                f1 = 2.0 * prec * rec / max(prec + rec, 1e-6)
                print(f"ep {ep:3d}: loss={lsum/nb:.5f} | med_px={med_px:.2f}px  rec={rec*100:.1f}%  prec={prec*100:.1f}%  F1={f1*100:.1f}%", flush=True)
                if f1 > best_f1:
                    best_f1 = f1
                    best_px = med_px
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().cpu()
    dummy = torch.zeros(1, 3, 120, 160)
    torch.onnx.export(
        model, dummy, args.out,
        input_names=["img"], output_names=["heatmaps"],
        opset_version=13, do_constant_folding=True, dynamo=False,
    )
    print(f"Exported ONNX -> {args.out} ({Path(args.out).stat().st_size / 1e3:.1f} KB, best F1={best_f1*100:.1f}% med_px={best_px:.2f}px)")


if __name__ == "__main__":
    main()
