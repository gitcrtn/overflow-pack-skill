"""MNIST を取得して特徴量にし、data/train.npz と data/t10k.npz に書く。

使い方: python prepare.py
"""
import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

from features import features

URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
DATA = Path(__file__).parent / "data"


def fetch(name):
    path = DATA / name
    raw = path.read_bytes() if path.exists() else urllib.request.urlopen(URL + name).read()
    if hashlib.md5(raw).hexdigest() != MD5[name]:
        raise SystemExit(f"MD5 が合わない: {name}")
    path.write_bytes(raw)
    return gzip.decompress(raw)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for split in ("train", "t10k"):
        x = np.frombuffer(fetch(f"{split}-images-idx3-ubyte.gz"), np.uint8, offset=16).reshape(-1, 28, 28)
        y = np.frombuffer(fetch(f"{split}-labels-idx1-ubyte.gz"), np.uint8, offset=8)
        np.savez(DATA / f"{split}.npz", x=x, y=y, f=np.array([features(i) for i in x]))
        print(split, len(y))
