"""確定した文字列 (solution.json) の合否を決める。合格なら終了コード 0、不合格なら 1。

使い方: python verify.py <案件の場所>

job.json の target.command を案件の場所で実行し、標準出力の JSON を探索側の展開と比べる。
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from expand import Expander, load_rule


def load_score(case):
    spec = importlib.util.spec_from_file_location("scorer", case / "scorer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.score


def same(ours, theirs, kind):
    """値は10進の文字列で受け取る。整数は float を通さずに比べる。"""
    if not isinstance(theirs, list) or not all(isinstance(t, str) for t in theirs):
        return False, "値が10進の文字列の配列になっていない"
    if len(ours) != len(theirs):
        return False, f"個数が違う: 探索側 {len(ours)} / 復元先 {len(theirs)}"
    for i, (a, b) in enumerate(zip(ours, theirs)):
        try:
            equal = a == kind(b)
        except ValueError:
            equal = False
        if not equal:
            return False, f"{i} 番目が違う: 探索側 {a} / 復元先 {b}"
    return True, f"{len(ours)} 個が一致"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    case = Path(sys.argv[1]).resolve()
    job = json.loads((case / "job.json").read_text(encoding="utf-8"))
    sol = json.loads((case / "solution.json").read_text(encoding="utf-8"))
    rule = load_rule(case)
    ex = Expander(rule)
    results = []

    def check(name, ok, detail):
        results.append(ok)
        print(f"[{'OK' if ok else 'NG'}] {name}: {detail}")

    check("規則", sol["rule"] == rule, "solution.json を作った規則と rule.json の比較")
    check("文字数", len(sol["string"]) <= job["max_chars"], f"{len(sol['string'])} / 上限 {job['max_chars']}")
    if len(sol["string"]) != ex.chars:
        check("展開", False, f"規則が要求する文字数は {ex.chars}")
        sys.exit(1)

    run = subprocess.run(job["target"]["command"], cwd=case, capture_output=True, text=True, encoding="utf-8")
    try:
        if run.returncode:
            raise ValueError(f"終了コード {run.returncode}: {run.stderr.strip()[-500:]}")
        target = json.loads(run.stdout)
        table, data, string = target["chars"], target["data"], target["string"]
    except (ValueError, KeyError, TypeError) as e:
        check("復元先の実行", False, repr(e))
        sys.exit(1)

    check("埋め込まれた文字列", string == sol["string"], repr(string))
    bad = []
    for c, row in zip(ex.alphabet, ex.table.tolist()):
        ok, detail = same(row, table.get(c), int)
        if not ok:
            bad.append(f"{c!r} {detail}")
    check("全文字の展開", not bad,
          f"{len(ex.alphabet)} 字中 {len(bad)} 字が不一致" + (f" (最初: {bad[0]})" if bad else ""))
    ours = ex.expand(sol["string"])
    check("確定文字列の展開", *same(ours.tolist(), data, int if ex.mode == "wrap" else float))

    score = load_score(case)
    s = float(score(ours, "search"))
    print(f"探索用の点数   {s:.12g}")
    if job["data"]["holdout"] is None:
        judged, name = s, "探索用 (holdout なし)"
    else:
        judged, name = float(score(ours, "holdout")), "検証用"
        print(f"検証用の点数   {judged:.12g}  (探索用との差 {judged - s:+.6g})")
    if job["threshold"] is not None:
        check("しきい値", judged >= job["threshold"], f"{name} {judged:.12g} / しきい値 {job['threshold']}")

    print("合格" if all(results) else "不合格")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
