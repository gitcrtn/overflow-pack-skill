"""採点しながら文字列を決め、<案件>/solution.json に書く。

使い方: python search.py <案件の場所> [--seed 0] [--seconds 30] [--evals 2000000] [--restart partial|full]

1文字ずつ入れ替えて良くなれば残す。どこを替えても良くならなくなったら再スタートする。
  full    : 全部の文字を乱数で選び直す
  partial : これまでの最良から1文字だけ乱数で替え、残りの文字から先に合わせ直す
--seconds と --evals の早い方で止まる。scorer.py に score_swaps があれば、1か所の全候補を一括で採点する。
"""
import argparse
import importlib.util
import json
import random
import time
from pathlib import Path

from expand import Expander, load_rule


def load_scorer(case):
    spec = importlib.util.spec_from_file_location("scorer", Path(case) / "scorer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def search(rule, scorer, evals, seconds, seed, restart="partial", log=None):
    ex = Expander(rule)
    rng = random.Random(seed)
    size = len(ex.alphabet)
    score = scorer.score
    score_swaps = getattr(scorer, "score_swaps", None)
    score(ex.data([0] * ex.chars), "search")  # データの読み込みを時間に含めない
    started = time.perf_counter()
    used = restarts = 0
    best = best_score = None
    best_at = 0

    def more():
        return used < evals and time.perf_counter() - started < seconds

    while best is None or more():
        kicked = None
        if best is None or restart == "full":
            codes = [rng.randrange(size) for _ in range(ex.chars)]
        else:
            codes = list(best)
            kicked = rng.randrange(ex.chars)
            codes[kicked] = rng.randrange(size)
        data = ex.data(codes)
        current = score(data, "search")
        used += 1

        order = [p for p in range(ex.chars) if p != kicked]
        rng.shuffle(order)
        if kicked is not None:
            order.append(kicked)
        # 続けて ex.chars 箇所で改善がなければ局所解
        idle = i = 0
        while idle < ex.chars and more():
            p = order[i % ex.chars]
            i += 1
            idle += 1
            keep = codes[p]
            if score_swaps:
                scores = score_swaps(data, *ex.swaps(codes, p), "search")
                used += size
                c = int(scores.argmax())
                current = scores[keep]
                if scores[c] > current:
                    current, keep, idle = scores[c], c, 0
            else:
                for c in range(size):
                    if c == keep:
                        continue
                    if not more():
                        break
                    codes[p] = c
                    ex.put(data, codes, p)
                    s = score(data, "search")
                    used += 1
                    if s > current:
                        current, keep, idle = s, c, 0
            codes[p] = keep
            ex.put(data, codes, p)

        restarts += 1
        if best is None or current >= best_score:
            if best is None or current > best_score:
                best_at = used
                if log:
                    log(f"{time.perf_counter() - started:6.1f}s  restart {restarts}  evals {used}  "
                        f"score {current:.12g}  {ex.decode(codes)!r}")
            best, best_score = list(codes), current

    elapsed = time.perf_counter() - started
    return {
        "string": ex.decode(best),
        "chars": ex.chars,
        "score": float(score(ex.data(best), "search")),
        "seed": seed,
        "evals": used,
        "evals_at_best": best_at,
        "restarts": restarts,
        "restart": restart,
        "seconds": round(elapsed, 3),
        "rule": rule,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evals", type=int, default=2000000)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--restart", choices=("partial", "full"), default="partial")
    a = ap.parse_args()

    out = a.case / "solution.json"
    result = search(load_rule(a.case), load_scorer(a.case), a.evals, a.seconds, a.seed, a.restart, print)
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        result["previous"] = {k: old[k] for k in ("string", "score", "seed")}
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"score {result['score']:.12g}  chars {result['chars']}  seed {a.seed}  evals {result['evals']}  "
          f"restarts {result['restarts']}  {result['seconds']}s  "
          f"({1000 * result['seconds'] / result['evals']:.3g} ms/eval)  -> {out}")


if __name__ == "__main__":
    main()
