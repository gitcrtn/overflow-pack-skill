"""展開規則 (rule.json) をそのまま実行する解釈器。規則の値はここに書かない。

使い方: python expand.py <案件の場所> <文字列>   # 展開結果を1行に1値で出力
"""
import json
import sys
from pathlib import Path

import numpy as np


def load_rule(case):
    return json.loads((Path(case) / "rule.json").read_text(encoding="utf-8"))


class Expander:
    """文字列は combine.count 文字ずつの組に分かれ、g 番目の組が data[g*n:(g+1)*n] を作る。"""

    def __init__(self, rule):
        self.bits = rule["int_bits"]
        self.signed = rule["signed"]
        self.n = rule["n"]
        self.alphabet = rule["alphabet"]
        self.count = rule["combine"]["count"]
        self.mode = rule["combine"]["mode"]
        self.length = rule["layout"]["length"]
        if not 1 <= self.bits <= 64:
            raise ValueError("int_bits は 1〜64")
        if self.mode not in ("wrap", "float"):
            raise ValueError('combine.mode は "wrap" か "float"')
        if len(set(self.alphabet)) != len(self.alphabet):
            raise ValueError("alphabet に重複がある")
        if min(self.n, self.count, self.length) < 1:
            raise ValueError("n, combine.count, layout.length は 1 以上")
        self.groups = -(-self.length // self.n)
        self.chars = self.groups * self.count  # この規則が要求する文字数
        ks = range(rule["k0"], rule["k0"] + self.n)
        raw = [[pow(ord(c), k, 1 << self.bits) for k in ks] for c in self.alphabet]
        self._raw = np.array(raw, dtype=np.uint64)
        self.table = self._read(self._raw)  # 文字ごとの展開値 (文字数 x n)
        self._float = self.table.astype(np.float64)

    def _read(self, raw):
        """下位 int_bits ビットを、signed に従って整数として読む。"""
        if self.bits < 64:
            raw = raw & np.uint64((1 << self.bits) - 1)
        if not self.signed:
            return raw
        value = raw.astype(np.int64)
        if self.bits < 64:
            half = np.int64(1 << (self.bits - 1))
            value = (value ^ half) - half
        return value

    def encode(self, string):
        if len(string) != self.chars:
            raise ValueError(f"文字数が規則と合わない: {len(string)} (規則は {self.chars})")
        return [self.alphabet.index(c) for c in string]

    def decode(self, codes):
        return "".join(self.alphabet[i] for i in codes)

    def block(self, codes, g):
        """g 番目の組が作る n 個の値。"""
        part = codes[g * self.count:(g + 1) * self.count]
        if self.mode == "wrap":
            total = self._raw[part[0]]
            for i in part[1:]:
                total = total + self._raw[i]
            return self._read(total)
        total = self._float[part[0]]
        for i in part[1:]:
            total = total + self._float[i]
        return total

    def put(self, data, codes, position):
        """position の文字が関わる範囲だけ data を書き直す。"""
        g = position // self.count
        start = g * self.n
        stop = min(start + self.n, self.length)
        data[start:stop] = self.block(codes, g)[:stop - start]

    def swaps(self, codes, position):
        """position を文字集合の各文字に替えたときの (開始位置, 値の表 文字数 x 幅)。"""
        g = position // self.count
        start = g * self.n
        table = self._raw if self.mode == "wrap" else self._float
        total = None
        for q in range(g * self.count, (g + 1) * self.count):
            term = table if q == position else table[codes[q]]
            total = term if total is None else total + term
        if self.mode == "wrap":
            total = self._read(total)
        return start, total[:, :min(self.n, self.length - start)]

    def data(self, codes):
        blocks = [self.block(codes, g) for g in range(self.groups)]
        return np.concatenate(blocks)[:self.length]

    def expand(self, string):
        return self.data(self.encode(string))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    for v in Expander(load_rule(sys.argv[1])).expand(sys.argv[2]).tolist():
        print(v)
