#!/usr/bin/env python3
"""Pure-python PNG snapshots (no numpy/matplotlib): top-down room + side view + camera view.
usage: snap.py in.json drone tick [tick ...] -> ./snap_<drone>_<tick>.png"""
import json, math, struct, sys, zlib

class Img:
    def __init__(s, w, h, bg=(12, 14, 18)):
        s.w, s.h = w, h
        s.px = bytearray(bytes(bg) * (w * h))
    def set(s, x, y, c):
        if 0 <= x < s.w and 0 <= y < s.h:
            i = 3 * (y * s.w + x); s.px[i:i + 3] = bytes(c)
    def line(s, x0, y0, x1, y1, c, w=1, dash=0):
        x0, y0, x1, y1 = float(x0), float(y0), float(x1), float(y1)
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        if n > 20000: return
        for i in range(n + 1):
            if dash and (i // dash) % 2: continue
            t = i / max(n, 1); x = x0 + (x1 - x0) * t; y = y0 + (y1 - y0) * t
            for dx in range(-(w // 2), w - w // 2):
                for dy in range(-(w // 2), w - w // 2):
                    s.set(int(round(x)) + dx, int(round(y)) + dy, c)
    def disk(s, x, y, r, c, fill=True):
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                d = dx * dx + dy * dy
                if d <= r * r and (fill or d >= (r - 1.5) ** 2): s.set(int(x) + dx, int(y) + dy, c)
    def rect(s, x0, y0, x1, y1, c):
        s.line(x0, y0, x1, y0, c); s.line(x1, y0, x1, y1, c); s.line(x1, y1, x0, y1, c); s.line(x0, y1, x0, y0, c)
    def blit(s, o, ox, oy):
        for y in range(o.h):
            i = 3 * ((y + oy) * s.w + ox); j = 3 * y * o.w
            s.px[i:i + 3 * o.w] = o.px[j:j + 3 * o.w]
    def png(s, path):
        raw = b''.join(b'\x00' + bytes(s.px[3 * y * s.w:3 * (y + 1) * s.w]) for y in range(s.h))
        def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
        with open(path, 'wb') as f:
            f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', s.w, s.h, 8, 2, 0, 0, 0))
                    + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))

GATE, CLUT, FAKE, REFL, PRED, TRUE, EST, GRID = (61, 220, 132), (255, 93, 93), (255, 159, 28), (180, 140, 255), (56, 200, 255), (255, 255, 255), (255, 179, 71), (32, 37, 46)

def top(D, ticks, idx, W=560, H=480):
    im = Img(W, H); rx, ry, rz = D['room']; s = min((W - 30) / rx, (H - 30) / ry)
    X = lambda x: W / 2 + x * s; Y = lambda y: H / 2 - y * s
    for x in range(-4, 5): im.line(X(x), Y(-ry / 2), X(x), Y(ry / 2), GRID)
    for y in range(-3, 4): im.line(X(-rx / 2), Y(y), X(rx / 2), Y(y), GRID)
    im.rect(X(-rx / 2), Y(ry / 2), X(rx / 2), Y(-ry / 2), (70, 80, 95))
    t = ticks[idx]
    for o in D['clutter']:
        c = o['c']; im.line(X(c[0][0]), Y(c[0][1]), X(c[1][0]), Y(c[1][1]), FAKE if o['kind'] == 'fake' else CLUT, 3)
    for i, g in enumerate(D['gates']):
        c = g['c']; im.line(X(c[0][0]), Y(c[0][1]), X(c[1][0]), Y(c[1][1]), GATE, 5 if i == t['g'] else 3)
        im.line(X(g['p'][0]), Y(g['p'][1]), X(g['p'][0] + 0.45 * g['n'][0]), Y(g['p'][1] + 0.45 * g['n'][1]), GATE, 1)
        im.disk(X(g['p'][0] + 0.45 * g['n'][0]), Y(g['p'][1] + 0.45 * g['n'][1]), 3, GATE)
    for key, col in (('p', TRUE), ('pe', EST)):
        pts = [ticks[k][key] for k in range(max(0, idx - 300), idx + 1) if ticks[k]['ep'] <= t['ep']]
        for a, b in zip(pts, pts[1:]): im.line(X(a[0]), Y(a[1]), X(b[0]), Y(b[1]), tuple(int(v * .6) for v in col))
    yaw = t['rpy'][2]
    for a in (yaw + 1.047, yaw - 1.047):
        im.line(X(t['p'][0]), Y(t['p'][1]), X(t['p'][0] + 1.0 * math.cos(a)), Y(t['p'][1] + 1.0 * math.sin(a)), (110, 110, 110))
    im.disk(X(t['p'][0]), Y(t['p'][1]), 5, TRUE); im.disk(X(t['pe'][0]), Y(t['pe'][1]), 4, EST)
    return im

def side(D, ticks, idx, W=560, H=200):
    im = Img(W, H); rx, ry, rz = D['room']; s = min((W - 30) / rx, (H - 20) / rz)
    X = lambda x: W / 2 + x * s; Z = lambda z: H - 10 - z * s
    im.rect(X(-rx / 2), Z(rz), X(rx / 2), Z(0), (70, 80, 95)); t = ticks[idx]
    def quad(cs, col, w):
        for k in range(4):
            a, b = cs[k], cs[(k + 1) % 4]; im.line(X(a[0]), Z(a[2]), X(b[0]), Z(b[2]), col, w)
    for o in D['clutter']: quad(o['c'], FAKE if o['kind'] == 'fake' else CLUT, 1)
    for i, g in enumerate(D['gates']): quad(g['c'], GATE, 2 if i == t['g'] else 1)
    im.disk(X(t['p'][0]), Z(t['p'][2]), 4, TRUE); im.disk(X(t['pe'][0]), Z(t['pe'][2]), 3, EST)
    return im

def cam(ticks, idx, W=640, H=480):
    im = Img(W, H, (6, 7, 10)); U = lambda u: (u + 1) / 2 * W; V = lambda v: (v + 1) / 2 * H
    im.line(W / 2, 0, W / 2, H, GRID); im.line(0, H / 2, W, H / 2, GRID); im.rect(0, 0, W - 1, H - 1, (70, 80, 95))
    f = None
    for k in range(idx, max(-1, idx - 3), -1):
        if 'det' in ticks[k]: f = ticks[k]; break
    if not f: return im
    for p in f.get('pred', []):
        c = p['c']; col = REFL if p['refl'] else PRED
        for k in range(4): im.line(U(c[2 * k]), V(c[2 * k + 1]), U(c[2 * ((k + 1) % 4)]), V(c[2 * ((k + 1) % 4) + 1]), col, 1, dash=6)
    for q in f['det']:
        c = q['c']; col = GATE if q['tr'] >= 0 else (REFL if q['tr'] == -2 else CLUT)
        for k in range(4): im.line(U(c[2 * k]), V(c[2 * k + 1]), U(c[2 * ((k + 1) % 4)]), V(c[2 * ((k + 1) % 4) + 1]), col, 2)
        for k in range(4): im.disk(U(c[2 * k]), V(c[2 * k + 1]), 4, col, fill=bool(q['v'][k]))
    return im

D = json.load(open(sys.argv[1])); di = int(sys.argv[2])
ticks = [t for t in D['ticks'] if t['d'] == di]
for a in sys.argv[3:]:
    idx = int(a); t = ticks[idx]
    im = Img(560 + 640 + 30, 700)
    im.blit(top(D, ticks, idx), 10, 10); im.blit(side(D, ticks, idx), 10, 500); im.blit(cam(ticks, idx), 580, 10)
    out = 'snap_%d_%d.png' % (di, idx); im.png(out)  # written to the current directory
    print(out, 't=%.2f err=%.2f gate=%d rpy=%s rpye=%s ndet=%d' % (t['t'] / 100, t['err'], t['g'],
          [round(v * 57.3, 1) for v in t['rpy']], [round(v * 57.3, 1) for v in t['rpye']], len(t.get('det', []))))
