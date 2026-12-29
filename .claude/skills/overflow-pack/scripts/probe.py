"""文字数ごとに届く点数を小さな予算で測る。合否は決めない。

使い方: python probe.py <案件の場所> [--chars 8,16,24] [--evals 20000] [--seconds 5] [--seed 0]

rule.json を元に n と combine.count だけを変えた設定を作り、1設定につき --evals 回か --seconds 秒の早い方まで探索する。
--chars を省くと max_chars の 1/4, 1/2, 3/4, 1 倍と、rule.json の文字数 (max_chars 以下のとき) を測る。
結果は <案件>/probe.json にも書く。
"""
import argparse
import json
from pathlib import Path

from search import load_rule, load_scorer, search


def settings(rule, chars):
    """ちょうど chars 文字になる (n, count) の組をすべて作る。"""
    length = rule["layout"]["length"]
    for groups in range(1, min(chars, length) + 1):
        n = -(-length // groups)
        if chars % groups == 0 and -(-length // n) == groups:
            yield {**rule, "n": n, "combine": {**rule["combine"], "count": chars // groups}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--chars")
    ap.add_argument("--evals", type=int, default=20000)
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    job = json.loads((a.case / "job.json").read_text(encoding="utf-8"))
    rule, scorer = load_rule(a.case), load_scorer(a.case)
    limit, threshold = job["max_chars"], job["threshold"]
    if a.chars:
        counts = {int(x) for x in a.chars.split(",")}
    else:
        base = -(-rule["layout"]["length"] // rule["n"]) * rule["combine"]["count"]
        counts = {max(1, limit * i // 4) for i in range(1, 5)} | ({base} if base <= limit else set())

    print(f"evals/設定 {a.evals}  秒/設定 {a.seconds:g}  seed {a.seed}  threshold {threshold}")
    print("chars     n  count         score" + ("  score-threshold" if threshold is not None else ""))
    rows = []
    for chars in sorted(counts):
        tried = [search(r, scorer, a.evals, a.seconds, a.seed) for r in settings(rule, chars)]
        top = max(tried, key=lambda r: r["score"])
        for r in tried:
            row = {"chars": chars, "n": r["rule"]["n"], "count": r["rule"]["combine"]["count"],
                   "score": r["score"], "seconds": r["seconds"], "best_for_chars": r is top}
            line = f"{chars:5d} {row['n']:5d} {row['count']:6d} {row['score']:13.6f}"
            if threshold is not None:
                row["gap"] = r["score"] - threshold
                line += f" {row['gap']:+16.6f}"
            print(line + ("  *" if r is top else ""), flush=True)
            rows.append(row)
    print("* = その文字数で最も高い設定")
    (a.case / "probe.json").write_text(
        json.dumps({"evals": a.evals, "seed": a.seed, "threshold": threshold, "rows": rows}, indent=2) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
