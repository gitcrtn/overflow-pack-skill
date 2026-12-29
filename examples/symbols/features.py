"""28x28 の画像1枚を57個の特徴量にする。学習する値は持たない。"""
from numpy import fft, gradient


def features(x):
    return fft.irfftn(x * gradient(gradient(x))).T[:, :3].flat[:57]
