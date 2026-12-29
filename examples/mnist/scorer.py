"""指標: 正解率。特徴量57個 x 重み10クラスの積が最小のクラスを答えとし、ラベルと一致した割合。

理由: 使われるときに効くのは「どの数字と答えるか」だけで、重みやスコアの大きさは無視される。
重みの近さや損失ではなく、答えが合った割合をそのまま測る。

探索用は学習用画像の先頭 search_count 枚、検証用はテスト用1万枚 (job.json の data)。
"""
import json
from functools import cache
from pathlib import Path

import numpy as np

CASE = Path(__file__).parent
CLASSES = 10
SCALE = 10  # クロスエントロピーを計算するときのスコアの倍率
GUIDE = 1000  # 探索の手がかりを計算する枚数。採用を決める正解率は search_count 枚すべてで数える


@cache
def load(split, limit=None):
    spec = json.loads((CASE / "job.json").read_text(encoding="utf-8"))["data"]
    d = np.load(CASE / spec[split])
    count = limit or (spec["search_count"] if split == "search" else None)
    f, y = d["f"][:count], d["y"][:count]
    order = np.argsort(y, kind="stable")  # 正解クラスごとに並べ、正解のスコアをまとめて切り出す
    edges = np.searchsorted(y[order], range(CLASSES + 1))
    f = (f[order] / np.abs(f).max()).astype(np.float32).T
    return f, [slice(a, b) for a, b in zip(edges, edges[1:])]


def weights(data):
    return (data / 2.0**63).astype(np.float32)


def accuracy(s, parts):
    """s は (クラス, 候補, 画像)。"""
    low = s.min(0)
    return sum(np.count_nonzero(s[c][:, p] <= low[:, p], axis=1) for c, p in enumerate(parts)) / s.shape[2]


def score(data, split):
    f, parts = load(split)
    s = weights(data).reshape(-1, CLASSES).T @ f
    return float(accuracy(s[:, None], parts)[0])


_tables = {}


def table(j, blocks):
    """位置 j の候補ぶんの exp。候補の表が同じ間は使い回す。形は (クラス, 候補, 画像)。"""
    if j not in _tables or not np.array_equal(_tables[j][0], blocks):
        f, parts = load("search", GUIDE)
        w = weights(blocks) * -SCALE
        own = w @ np.array([f[j][p].sum() for p in parts], dtype=np.float32)
        _tables[j] = blocks.copy(), np.exp(w.T[:, :, None] * f[j]), own
    return _tables[j][1:]


def score_swaps(data, start, blocks, split):
    """data[start:start+10] を blocks の各行に替えたときの、探索の手がかりをまとめて返す。rule.json の n が 10 のとき専用。

    正解率は1文字替えてもほとんど動かず、10クラスでは早く行き詰まるので、
    正解率の代わりにクロスエントロピー (符号反転) を使う。
    exp(残りの和 + 候補ぶん) = exp(残りの和) x exp(候補ぶん) なので、候補ぶんの exp は1回だけ計算する。
    """
    f, parts = load(split, GUIDE)
    j = start // CLASSES
    w = weights(data).reshape(-1, CLASSES)
    w[j] = 0
    rest = (w.T @ f) * -SCALE
    rest -= rest.max(0)
    own = sum(rest[c, p].sum() for c, p in enumerate(parts))
    each, own_each = table(j, blocks)
    rest = np.exp(rest)
    total = rest[0] * each[0]
    part = np.empty_like(total)
    for c in range(1, CLASSES):
        total += np.multiply(rest[c], each[c], out=part)
    return (own + own_each - np.log(total, out=total).sum(1)) / f.shape[1]
