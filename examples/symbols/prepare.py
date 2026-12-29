"""手書き風の記号 ○ □ ☆ △ × を生成して特徴量にし、data/train.npz (6000枚) と data/test.npz (3000枚) に書く。

使い方: python prepare.py
"""
from pathlib import Path

import numpy as np

from features import features

DATA = Path(__file__).parent / "data"
GRID = np.arange(112) / 4 + 0.125  # 4倍の解像度の画素の中心


def bent(r, pts, closed, jitter):
    """頂点と辺の中点をずらす。閉じた図形は半分の確率で始点を少し行き過ぎる。"""
    pts = pts + r.normal(0, jitter, pts.shape)
    ends = np.vstack([pts, pts[:1]]) if closed else pts
    mid = (ends[:-1] + ends[1:]) / 2 + r.normal(0, jitter / 2, (len(ends) - 1, 2))
    line = np.empty((2 * len(ends) - 1, 2))
    line[::2], line[1::2] = ends, mid
    if closed and r.random() < 0.5:
        line = np.vstack([line, line[0] + (line[1] - line[0]) * r.uniform(0.1, 0.4)])
    return line


def strokes(r, kind):
    """大きさ1ほどの図形を、折れ線のリストで返す。"""
    jitter = r.uniform(0.07, 0.1)
    if kind == 0:  # ○
        t = r.uniform(0, 2 * np.pi) + np.linspace(0, 2 * np.pi * r.uniform(0.93, 1.07), 25)
        rad = 0.5 * (1 + 0.05 * np.sin(2 * t + r.uniform(0, 7)) + 0.03 * np.sin(3 * t + r.uniform(0, 7)))
        lines, turn = [np.c_[rad * np.cos(t) * r.uniform(0.75, 1.25), rad * np.sin(t)]], 180
    elif kind == 1:  # □
        w = r.uniform(0.7, 1.3)
        lines, turn = [bent(r, np.array([[-w, -1], [w, -1], [w, 1], [-w, 1]]) / 2, True, jitter)], 20
    elif kind == 2:  # ☆ 輪郭と一筆書きを半々
        a = -np.pi / 2 + np.arange(10) * np.pi / 5
        rad = np.where(np.arange(10) % 2, r.uniform(0.38, 0.5), 1) / 2
        pts = np.c_[rad * np.cos(a), rad * np.sin(a)]
        if r.random() < 0.5:
            pts = pts[[0, 4, 8, 2, 6]]
        lines, turn = [bent(r, pts, True, 0.02)], 20
    elif kind == 3:  # △
        w = r.uniform(0.8, 1.2)
        lines, turn = [bent(r, np.array([[0, -0.5], [w / 2, 0.4], [-w / 2, 0.4]]), True, jitter)], 23
    else:  # ×
        w = r.uniform(0.75, 1.25)
        ends = np.array([[[-w, -1], [w, 1]], [[w, -1], [-w, 1]]]) / 2
        lines, turn = [bent(r, e, False, jitter) for e in ends], 20
    q = np.radians(r.uniform(-turn, turn))
    m = np.array([[np.cos(q), np.sin(q)], [-np.sin(q), np.cos(q)]])
    return [line @ m for line in lines]


def draw(r, lines):
    """外接枠を16〜20ピクセルにして中央に置き、端の丸い線で描く。値は 0〜255。"""
    every = np.vstack(lines)
    low, high = every.min(0), every.max(0)
    scale, center = r.uniform(16, 20) / (high - low).max(), (low + high) / 2
    shift, half = 14 + r.uniform(-1, 1, 2), r.uniform(1.8, 2.6) / 2
    big = np.zeros((112, 112), bool)
    for line in lines:
        p = (line - center) * scale + shift
        for a, b in zip(p, p[1:]):
            x0, y0 = np.clip((np.minimum(a, b) - half) * 4, 0, 112).astype(int)
            x1, y1 = np.clip((np.maximum(a, b) + half) * 4 + 1, 0, 112).astype(int)
            gx, gy = GRID[x0:x1][None], GRID[y0:y1][:, None]
            d = b - a
            t = np.clip(((gx - a[0]) * d[0] + (gy - a[1]) * d[1]) / (d @ d + 1e-12), 0, 1)
            big[y0:y1, x0:x1] |= (gx - a[0] - t * d[0]) ** 2 + (gy - a[1] - t * d[1]) ** 2 <= half**2
    return big.reshape(28, 4, 28, 4).mean((1, 3)) * 255


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, count, seed in (("train", 6000, 0), ("test", 3000, 1)):
        r = np.random.default_rng(seed)
        y = r.integers(5, size=count)
        x = np.array([draw(r, strokes(r, k)) for k in y])
        np.savez(DATA / f"{name}.npz", x=x.astype(np.float32), y=y, f=np.array([features(i) for i in x]))
        print(name, count)
