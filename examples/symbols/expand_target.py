"""記号 ○ □ ☆ △ × の判定。学習の成果物は S の57文字だけ。

使い方:
  python expand_target.py            # 確認用: 重みを JSON で出力 (verify.py が読む)
  python expand_target.py --test     # テスト用3000枚を1枚ずつ判定して正解率を出す
  python expand_target.py --show 7   # テスト用の7番目の画像と判定を表示する
"""
from numpy import *

d = gradient
S = b"3b&i*Z$OFY^~V-EC6>h:$&3B_XRt^B6{zIp>;pBCQ?CqiI/d|p$w^g~]$"


def predict(X):
    return argmin([*S] ** c_[11:16] @ fft.irfftn(X * d(d(X))).T[:, :3].flat[:57])


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    here = Path(__file__).parent
    if len(sys.argv) == 1:
        alphabet = json.loads((here / "rule.json").read_text(encoding="utf-8"))["alphabet"]
        table = array([*alphabet.encode()])[:, None] ** r_[11:16]
        weights = array([*S])[:, None] ** r_[11:16]
        print(json.dumps({
            "string": S.decode(),
            "chars": {c: [str(v) for v in row] for c, row in zip(alphabet, table.tolist())},
            "data": [str(v) for v in weights.ravel().tolist()],
        }))
    else:
        t = load(here / "data/test.npz")
        x, y = t["x"], t["y"]
        if sys.argv[1] == "--show":
            i = int(sys.argv[2])
            print("\n".join("".join(" .:*#"[int(v) // 52] * 2 for v in row) for row in x[i]))
            print("判定", "○□☆△×"[predict(x[i])], " 正解", "○□☆△×"[y[i]])
        else:
            print("正解率", mean([predict(a) == b for a, b in zip(x, y)]))
