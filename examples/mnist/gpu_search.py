"""入れ替え探索 (search.py の partial と同じ方式) を、GPUで多数同時に進める。

1文字を乱数で替え、残りの位置から順に、全候補の中で手がかりが最良の文字へ替える。良くなった系列だけ残す。
一定回数ごとに、成績の悪い系列を良い系列の写しに置き換える (悪い出発点を捨ててやり直すのと同じ)。
--temp を付けると、入れ替えのときに乱数を足して温度を下げていく (焼きなまし)。

手がかりは scorer.py と同じクロスエントロピー、採用は学習用6万枚すべての正解率で決める。テスト用は読まない。

使い方 (CUDA の使える PyTorch が要る。先に prepare.py を実行しておく):
  python gpu_search.py --seconds 240 --guide 2000 --scales 10,14,18 --out first.json
  python gpu_search.py --seconds 900 --guide 4000 --scales 12,15 --seed 1 --start first.json --out second.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

a = argparse.ArgumentParser()
a.add_argument("--seconds", type=float, default=300); a.add_argument("--chains", type=int, default=512)
a.add_argument("--guide", type=int, default=4000); a.add_argument("--scales", default="10,14,18")
a.add_argument("--seed", type=int, default=0); a.add_argument("--islands", type=int, default=8)
a.add_argument("--temp", type=float, default=0); a.add_argument("--start", default=""); a.add_argument("--out", default="out.json")
a = a.parse_args()
dev = "cuda"; torch.manual_seed(a.seed); torch.backends.cuda.matmul.allow_tf32 = True
z = np.load(Path(__file__).parent / "data/train.npz")
F = torch.tensor((z["f"] / np.abs(z["f"]).max()).astype(np.float32), device=dev); Y = torch.tensor(z["y"].astype(np.int64), device=dev)
codes = np.array([c for c in range(32, 127) if c not in (34, 92)])
T = torch.tensor(((codes[:, None] ** np.r_[11:21]) / 2.0**63).astype(np.float32), device=dev)  # 93 x 10
P, A, B, N = 57, len(T), a.chains, a.guide
perm = torch.randperm(len(Y), device=dev)[:N]; f, y = F[perm], Y[perm]
text = lambda c: "".join(chr(codes[i]) for i in c.tolist())

def tables(scale):
    G = torch.exp(-scale * f.T[:, :, None, None] * T.T[None, None])  # P N 10 A
    cls = torch.zeros(P, 10, device=dev).index_add_(1, y, f.T)       # クラスごとの特徴量の和
    return G, -scale * cls @ T.T                                     # P A

def scores(c, scale):  # B 系列の点数 S (N B 10) と手がかり (B)
    S = -scale * torch.einsum("np,bpk->nbk", f, T[c])
    return S, (S[torch.arange(N, device=dev), :, y].sum(0) - S.logsumexp(2).sum(0)) / N

def accuracy(c):
    out = []
    for w in T[c].split(64):
        hit = 0
        for i in range(0, len(Y), 10000):
            hit = hit + ((F[i:i + 10000] @ w).argmin(2) == Y[i:i + 10000]).sum(1)
        out.append(hit / len(Y))
    return torch.cat(out)

def sweep(c, S, order, G, own, scale, temp):
    v = None
    for p in order:
        rest = S + scale * f[:, p, None, None] * T[c[:, p]]
        m = rest.amax(2, keepdim=True)
        L = torch.bmm(torch.exp(rest - m), G[p])                     # N B A
        L = L[:N // 2] * L[N // 2:]; L = (L[:N // 4] * L[N // 4:]).log_().sum(0)  # 4枚ぶん掛けてから log
        base = rest[torch.arange(N, device=dev), :, y].sum(0) - m[:, :, 0].sum(0)
        q = (base[:, None] + own[p] - L) / N
        if temp:
            k = (q - temp * torch.log(-torch.log(torch.rand_like(q).clamp_(1e-12)))).argmax(1)
        else:
            k = q.argmax(1)
        v = q.gather(1, k[:, None])[:, 0]
        c[:, p] = k; S = rest - scale * f[:, p, None, None] * T[k]
    return c, S, v

best = torch.randint(A, (B, P), device=dev)
record = {}  # 途中で見つかった、正解率の高い文字列
if a.start:
    lookup = {chr(x): i for i, x in enumerate(codes)}
    rows = torch.tensor([[lookup[ch] for ch in s] for _, s in json.load(open(a.start))["top"]], device=dev)
    best = rows[torch.arange(B, device=dev) % len(rows)]
t0 = time.time(); scales = [float(x) for x in a.scales.split(",")]; rounds = 0
for stage, scale in enumerate(scales):
    G, own = tables(scale); end = a.seconds * (stage + 1) / len(scales); begin = a.seconds * stage / len(scales)
    S, val = scores(best, scale)
    if a.temp:
        c = best.clone(); S, v = scores(c, scale); n = 0
        while time.time() - t0 < end:
            x = (time.time() - t0 - begin) / (end - begin); temp = a.temp * (0.01 ** x)
            c, S, v = sweep(c, S, torch.randperm(P).tolist(), G, own, scale, temp); n += 1; rounds += 1
            better = v > val; best[better] = c[better]; val = torch.maximum(v, val)
            if n % 10 == 0:
                S, _ = scores(c, scale)
            if n % 100 == 0:
                acc = accuracy(best); record[text(best[acc.argmax()])] = float(acc.max()); print(f"{time.time()-t0:6.0f}s scale {scale:g} temp {temp:.1e} now {v.mean():.4f} guide {val.max():.4f} mean {val.mean():.4f} acc {acc.max():.4f}", flush=True)
        continue
    if not a.start and stage == 0:
        for _ in range(6):
            best, S, val = sweep(best, S, torch.randperm(P).tolist(), G, own, scale, 0)
        print(f"{time.time()-t0:6.0f}s first descent guide {val.max():.4f} mean {val.mean():.4f}", flush=True)
    while time.time() - t0 < end:
        rounds += 1; order = torch.randperm(P).tolist(); p0 = order.pop()
        c = best.clone(); c[:, p0] = torch.randint(A, (B,), device=dev)
        S, _ = scores(c, scale)
        c, S, v = sweep(c, S, order + [p0], G, own, scale, 0)
        c, S, v = sweep(c, S, torch.randperm(P).tolist(), G, own, scale, 0)
        better = v > val; best[better] = c[better]; val = torch.maximum(v, val)
        if rounds % 15 == 0:
            isl = a.islands if stage < len(scales) - 1 else 1
            idx = torch.arange(B, device=dev).view(isl, -1); o = val[idx].argsort(1, descending=True); q = idx.shape[1] // 4
            good, bad = idx.gather(1, o[:, :q]).ravel(), idx.gather(1, o[:, -q:]).ravel()
            best[bad] = best[good]; val[bad] = val[good]
        if rounds % 60 == 0:
            acc = accuracy(best); record[text(best[acc.argmax()])] = float(acc.max()); print(f"{time.time()-t0:6.0f}s scale {scale:g} round {rounds} guide {val.max():.4f} mean {val.mean():.4f} acc {acc.max():.4f} {text(best[acc.argmax()])}", flush=True)
for s, c in zip(accuracy(best).tolist(), best):
    record[text(c)] = s
top = sorted(((round(s, 5), c) for c, s in record.items()), reverse=True)[:64]
json.dump({"args": vars(a), "rounds": rounds, "top": top}, open(a.out, "w"), indent=1)
print("DONE", round(time.time() - t0), "s rounds", rounds, top[:3], flush=True)
