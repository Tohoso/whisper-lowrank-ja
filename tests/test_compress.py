"""src/compress_cpu.py の試験。LiteASR (arXiv:2502.20583) の低ランク近似の規則を、CPU と32ビットで書き直した物を確かめる。"""
import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from compress_cpu import LinearLowRank, choose_rank, effective_rank, low_rank_factors  # noqa: E402

torch.manual_seed(0)


def _layer_and_features(d_in=64, d_out=48, n=500, bias=True):
    layer = torch.nn.Linear(d_in, d_out, bias=bias)
    x = torch.randn(n, d_in)
    with torch.no_grad():
        y = layer(x)
    return layer, x, y


def test_full_rank_is_exact():
    layer, x, y = _layer_and_features()
    w1, w2, b = low_rank_factors(layer.weight, layer.bias, y, k=48)
    out = LinearLowRank(w1, w2, b)(x)
    assert torch.allclose(out, y, atol=1e-4)


def test_low_rank_equals_projection_onto_top_k_subspace():
    # 論文の式: 出力 Y を Y_mean + (Y - Y_mean) V_k V_k^T で近似する (バイアスのある層)
    layer, x, y = _layer_and_features()
    k = 16
    w1, w2, b = low_rank_factors(layer.weight, layer.bias, y, k=k)
    out = LinearLowRank(w1, w2, b)(x)
    mean = y.mean(0)
    _, _, vt = torch.linalg.svd(y - mean, full_matrices=False)
    vk = vt.T[:, :k]
    want = mean + (y - mean) @ vk @ vk.T
    assert torch.allclose(out, want, atol=1e-4)


def test_no_bias_layer():
    layer, x, y = _layer_and_features(bias=False)
    w1, w2, b = low_rank_factors(layer.weight, None, y, k=48)
    assert torch.allclose(LinearLowRank(w1, w2, b)(x), y, atol=1e-4)


def test_choose_rank_is_smallest_multiple_of_16_over_threshold():
    s = torch.tensor([10.0] * 8 + [1.0] * 56)  # 2乗の和: 800 + 56
    # 16個までで 800 + 8 = 808 / 856 = 0.944。32個までで 824 / 856 = 0.963
    assert choose_rank(s, 0.95) == 32
    assert choose_rank(s, 0.90) == 16
    assert choose_rank(s, 0.9999) == -1  # 64 未満のどの16の倍数でも越えない (論文の実装と同じく -1)


def test_low_rank_reduces_parameters():
    layer, _, y = _layer_and_features(d_in=256, d_out=256)
    w1, w2, b = low_rank_factors(layer.weight, layer.bias, y, k=64)
    assert w1.numel() + w2.numel() + b.numel() < layer.weight.numel() + layer.bias.numel()


@pytest.mark.parametrize("s,want", [(np.ones(10), 10.0), (np.array([3.0] + [0.0] * 9), 1.0)])
def test_effective_rank_edge_cases(s, want):
    # 特異値の2乗を確率と見たシャノンのエントロピー H の exp(H)。一様なら次元、1つだけなら1
    assert effective_rank(torch.tensor(s)) == pytest.approx(want, rel=1e-6)


def test_norm_ja_keeps_long_vowel_and_drops_punctuation():
    from run_experiment import norm_ja
    assert norm_ja("コーヒー、ください。 Ｔｅｓｔ！") == "コーヒーくださいTest"
