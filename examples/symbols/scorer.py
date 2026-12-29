"""指標: 正解率。特徴量57個 x 重み5クラスの積が最小のクラスを答えとし、ラベルと一致した割合。

理由: 使われるときに効くのは「どの記号と答えるか」だけで、重みやスコアの大きさは無視される。
5クラスなので、探索の手がかりも正解率のままにする。

探索用は生成した6000枚、検証用は別のシードで生成した3000枚 (job.json の data)。
"""
import json
from functools import cache
from pathlib import Path

import numpy as np

CASE = Path(__file__).parent
CLASSES = 5


@cache
def load(split):
    d = np.load(CASE / json.loads((CASE / "job.json").read_text(encoding="utf-8"))["data"][split])
    order = np.argsort(d["y"], kind="stable")  # 正解クラスごとに並べ、正解のスコアをまとめて切り出す
    edges = np.searchsorted(d["y"][order], range(CLASSES + 1))
    f = (d["f"][order] / np.abs(d["f"]).max()).astype(np.float32).T
    return f, [slice(a, b) for a, b in zip(edges, edges[1:])]


def weights(data):
    return (data / 2.0**63).astype(np.float32).reshape(-1, CLASSES)


def accuracy(s, parts):
    """s は (クラス, 候補, 画像)。"""
    low = s.min(0)
    return sum(np.count_nonzero(s[c][:, p] <= low[:, p], axis=1) for c, p in enumerate(parts)) / s.shape[2]


def score(data, split):
    f, parts = load(split)
    return float(accuracy((weights(data).T @ f)[:, None], parts)[0])


def score_swaps(data, start, blocks, split):
    """1文字を各候補に替えたときの正解率を、まとめて返す。"""
    f, parts = load(split)
    j = start // CLASSES
    w = weights(data)
    w[j] = 0
    s = (weights(blocks).T.reshape(-1, 1) @ f[j][None]).reshape(CLASSES, len(blocks), -1)
    s += (w.T @ f)[:, None]
    return accuracy(s, parts)
