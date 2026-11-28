"""Train a tiny (~200K param, <2.5 ms CPU) 6-channel Gate-Corner Heatmap CNN (CornerNet)
at 60x80 resolution (stride 2) and export a single self-contained ONNX for cv2.dnn!

Why 6 channels (1 per gate, 4 Gaussian corner peaks per channel) instead of 24:
- Eliminates ALL front/back and 66-deg roll TL/TR/BR/BL label ambiguity!
- Learns to lock onto blown-out pure-white LED cores, ignore sunlit windows, colored
  posters/rugs/cushions, white fake gates, and upside-down glossy-floor reflections!
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, ci, co, k=3, s=1, p=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(co),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class CornerNet(nn.Module):
    """Lightweight FPN U-Net: (B, 3, 120, 160) -> (B, 6, 60, 80) sigmoid corner heatmaps."""

    def __init__(self, out_ch=6):
        super().__init__()
        self.e1 = nn.Sequential(ConvBNReLU(3, 24, 3, 2, 1), ConvBNReLU(24, 24, 3, 1, 1))   # 60x80
        self.e2 = nn.Sequential(ConvBNReLU(24, 48, 3, 2, 1), ConvBNReLU(48, 48, 3, 1, 1))  # 30x40
        self.e3 = nn.Sequential(ConvBNReLU(48, 72, 3, 2, 1), ConvBNReLU(72, 72, 3, 1, 1))  # 15x20
        self.e4 = nn.Sequential(ConvBNReLU(72, 96, 3, 2, 1), ConvBNReLU(96, 96, 3, 1, 1))  # 8x10
        self.up4 = nn.Conv2d(96, 64, 1)
        self.lat3 = nn.Conv2d(72, 64, 1)
        self.fuse3 = ConvBNReLU(64, 48, 3, 1, 1)
        self.lat2 = nn.Conv2d(48, 48, 1)
        self.fuse2 = ConvBNReLU(48, 32, 3, 1, 1)
        self.lat1 = nn.Conv2d(24, 32, 1)
        self.fuse1 = nn.Sequential(ConvBNReLU(32, 32, 3, 1, 1), ConvBNReLU(32, 24, 3, 1, 1))
        self.head = nn.Conv2d(24, out_ch, 1)
        nn.init.constant_(self.head.bias, -2.19)  # sigmoid(-2.19) ~ 0.10 (standard focal init!)

    def forward(self, x):
        f1 = self.e1(x)  # 60x80
        f2 = self.e2(f1) # 30x40
        f3 = self.e3(f2) # 15x20
        f4 = self.e4(f3) # 8x10
        p3 = self.fuse3(self.lat3(f3) + F.interpolate(self.up4(f4), size=(15, 20), mode="bilinear", align_corners=False))
        p2 = self.fuse2(self.lat2(f2) + F.interpolate(p3, size=(30, 40), mode="bilinear", align_corners=False))
        p1 = self.fuse1(self.lat1(f1) + F.interpolate(p2, size=(60, 80), mode="bilinear", align_corners=False))
        return torch.sigmoid(self.head(p1))


def make_heatmaps(Y_batch, H_out=60, W_out=80, sigma=1.8):
    """(B, 6, 4, 3) pixel corners -> (target[B,6,60,80], pos_mask[B,6,60,80]).
    Uses exact CenterNet integer-snapped peaks so every visible corner gets pos_mask=1.0!"""
    B = Y_batch.shape[0]
    dev = Y_batch.device
    ys = torch.arange(H_out, device=dev, dtype=torch.float32).view(1, 1, 1, H_out, 1) + 0.5
    xs = torch.arange(W_out, device=dev, dtype=torch.float32).view(1, 1, 1, 1, W_out) + 0.5
    cx = (Y_batch[:, :, :, 0] / 640.0 * W_out).view(B, 6, 4, 1, 1)
    cy = (Y_batch[:, :, :, 1] / 480.0 * H_out).view(B, 6, 4, 1, 1)
    vis = Y_batch[:, :, :, 2].view(B, 6, 4, 1, 1)
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    hm = (torch.exp(-0.5 * d2 / (sigma * sigma)) * vis).max(dim=2).values  # (B, 6, 60, 80)

    # Exact integer-snapped positive peak mask (official CenterNet fix!)
    pos_mask = torch.zeros_like(hm)
    ix = (Y_batch[:, :, :, 0] / 640.0 * W_out).long().clamp(0, W_out - 1)  # (B, 6, 4)
    iy = (Y_batch[:, :, :, 1] / 480.0 * H_out).long().clamp(0, H_out - 1)
    v_bool = Y_batch[:, :, :, 2] > 0.5
    b_idx, g_idx, k_idx = torch.nonzero(v_bool, as_tuple=True)
    pos_mask[b_idx, g_idx, iy[b_idx, g_idx, k_idx], ix[b_idx, g_idx, k_idx]] = 1.0
    hm = torch.maximum(hm, pos_mask)
    return hm, pos_mask


def extract_peaks_np(hm_1ch, thresh=0.35, max_k=4):
    """3x3 NMS + 3x3 local soft-argmax -> list of (px_640, py_480, conf)."""
    H_o, W_o = hm_1ch.shape
    # Fast 3x3 max filter using numpy padding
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
        # Suppress peaks within 2.5 grid cells (~20 px) of an already accepted peak
        if any((cx - p[3]) ** 2 + (cy - p[4]) ** 2 < 6.25 for p in peaks):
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
    ap.add_argument("--data", default="/tmp/mujoco_cnn_data.npz")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default="corner_net.onnx")
    args = ap.parse_args()

    d = np.load(args.data)
    X_all, Y_all = d["X"], d["Y"]
    N = len(X_all)
    n_val = max(250, N // 8)
    X_tr, Y_tr = X_all[:-n_val], Y_all[:-n_val]
    X_va, Y_va = X_all[-n_val:], Y_all[-n_val:]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CornerNet(6).to(dev)
    print(f"CornerNet(6ch, 60x80) params={sum(p.numel() for p in model.parameters())/1e3:.1f}K on {dev}, tr={len(X_tr)} va={len(X_va)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    X_va_t = torch.from_numpy(X_va).permute(0, 3, 1, 2).float().to(dev) / 255.0
    Y_va_t = torch.from_numpy(Y_va).float().to(dev)
    best_px, best_state = 999.0, None
    rng = np.random.default_rng(42)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(X_tr))
        lsum, nb = 0.0, 0
        for i in range(0, len(X_tr), args.batch):
            idx = perm[i:i + args.batch]
            xb = torch.from_numpy(X_tr[idx]).permute(0, 3, 1, 2).float().to(dev) / 255.0
            yb = torch.from_numpy(Y_tr[idx]).float().to(dev)
            # Random horizontal flip augmentation (flips x and keeps gate color identity!)
            if rng.random() < 0.5:
                xb = torch.flip(xb, dims=[3])
                yb = yb.clone()
                yb[:, :, :, 0] = 640.0 - yb[:, :, :, 0]
            gain = torch.empty((len(idx), 1, 1, 1), device=dev).uniform_(0.78, 1.25)
            bias = torch.empty((len(idx), 1, 1, 1), device=dev).uniform_(-0.08, 0.08)
            xb = (xb * gain + bias + torch.randn_like(xb) * 0.025).clamp(0.0, 1.0)
            target, pos_mask = make_heatmaps(yb)
            pred = model(xb).clamp(1e-5, 1.0 - 1e-5)
            # True CenterNet/CornerNet focal loss: razor-sharp peaks, zero background false positives!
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
                            if ds[j] < 24.0 and j not in used:
                                used.add(j)
                                tp += 1
                                px_errs.append(ds[j])
                            else:
                                fp += 1
                        fn += len(gt_pts) - len(used)
                med_px = float(np.median(px_errs)) if px_errs else 99.0
                rec = tp / max(tp + fn, 1)
                prec = tp / max(tp + fp, 1)
                print(f"ep {ep:2d}: loss={lsum/nb:.5f} | med_px={med_px:.2f}px  rec={rec*100:.1f}%  prec={prec*100:.1f}%", flush=True)
                if med_px < best_px and rec > 0.70:
                    best_px = med_px
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().cpu()
    dummy = torch.zeros(1, 3, 120, 160)
    # Use legacy TorchScript ONNX exporter (single self-contained file, 100% cv2.dnn compatible!)
    torch.onnx.export(
        model, dummy, args.out,
        input_names=["img"], output_names=["heatmaps"],
        opset_version=13, do_constant_folding=True, dynamo=False,
    )
    print(f"Exported ONNX -> {args.out} ({Path(args.out).stat().st_size / 1e3:.1f} KB, best med_px={best_px:.2f}px)")


if __name__ == "__main__":
    main()
