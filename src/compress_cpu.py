"""LiteASR (Kamahori ほか, EMNLP 2025, arXiv:2502.20583) の低ランク近似を、CPU と32ビットの浮動小数で書き直した物。

元のコード (https://github.com/efeslab/LiteASR の src/compress.py、Apache License 2.0) は CUDA と16ビットに決め打ちで、
Mac では動かない。手順は元と同じにした。
  1. 調整用の音声を流し、エンコーダの各線形層 (q, k, v, out, MLP の2つ) の出力 Y を集める
  2. Y を平均で中心化して特異値分解し、特異値の2乗の累積が閾値を越える最小の k (16の倍数) を選ぶ
  3. 重み W を W V_k と V_k^T の2つに分け、バイアスを Y_mean + (b - Y_mean) V_k V_k^T に直す
  4. k が大きすぎる層 (注意の層は次元の半分、MLP は8割を越える) は置き換えない

足した物: 層ごとの k を、特異値の2乗の分布のエントロピー (有効ランク) で決める規則 (rule="entropy")。
"""
import torch

STEP = 16


class LinearLowRank(torch.nn.Module):
    """y = (x W1) W2 + b。元の nn.Linear と同じ形の入出力。"""

    def __init__(self, weight1: torch.Tensor, weight2: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.weight1 = torch.nn.Parameter(weight1.float().contiguous())
        self.weight2 = torch.nn.Parameter(weight2.float().contiguous())
        self.bias = torch.nn.Parameter(bias.float().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.weight1.to(x.dtype)) @ self.weight2.to(x.dtype) + self.bias.to(x.dtype)


def choose_rank(s: torch.Tensor, thresh: float, step: int = STEP) -> int:
    """論文の実装の規則: 特異値の2乗の累積の割合が thresh を越える最小の step の倍数。無ければ -1。"""
    e = s.double() ** 2
    total = e.sum()
    for j in range(0, len(e), step):
        if e[:j].sum() / total > thresh:
            return j
    return -1


def entropy(s: torch.Tensor) -> float:
    """特異値の2乗を確率 p に直したシャノンのエントロピー -Σ p log p (自然対数)。
    MPS を2つに分けた時のエンタングルメントエントロピー (シュミット係数の2乗で作る) と同じ式。"""
    e = s.double() ** 2
    p = e / e.sum()
    p = p[p > 0]
    return float(-(p * p.log()).sum())


def effective_rank(s: torch.Tensor) -> float:
    """exp(エントロピー)。特異値が一様なら次元、1つだけなら1。"""
    return float(torch.exp(torch.tensor(entropy(s))))


def pca(features: torch.Tensor):
    """出力 Y (N × d_out) を中心化して特異値分解する。平均、特異値、右特異ベクトル (d_out × d_out の列) を返す。"""
    y = features.double()
    mean = y.mean(dim=0)
    _, s, vt = torch.linalg.svd(y - mean, full_matrices=False)
    return mean, s, vt.T


def low_rank_factors(weight: torch.Tensor, bias, features: torch.Tensor, k: int):
    """nn.Linear の weight (d_out × d_in) と bias を、出力の上位 k 主成分で2つに分ける。"""
    mean, _, v = pca(features)
    vk = v[:, :k]
    w = weight.detach().double().T  # d_in × d_out
    w1 = w @ vk
    w2 = vk.T
    if bias is None:
        b = mean - mean @ vk @ vk.T
    else:
        b = mean + (bias.detach().double() - mean) @ vk @ vk.T
    return w1.float(), w2.float(), b.float()
