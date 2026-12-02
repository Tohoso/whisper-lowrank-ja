"""src/compare_rules.py の試験。エントロピーの規則の α を、論文の規則の大きさに合わせる探索を確かめる。"""
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from compare_rules import match_alpha, params_of, plan  # noqa: E402


def _spectra(base_dim=64):
    # 有効ランクが1に近い層 (特異値が1つだけ大きい) を混ぜる。Whisper base では、この層を解くのに α が20を越えた
    sp = {}
    for i in range(4):
        for n, d_out in (("query", base_dim), ("fc1", 4 * base_dim)):
            s = torch.ones(min(d_out, base_dim)) * 1e-3 if i == 0 else torch.linspace(1.0, 0.01, min(d_out, base_dim))
            if i == 0:
                s[0] = 100.0
            sp[(i, n)] = {"s": s, "d_in": base_dim, "d_out": d_out, "bias": True}
    return sp


def test_match_alpha_reaches_a_target_that_needs_alpha_over_20():
    base_dim = 64
    sp = _spectra(base_dim)
    enc = sum(d["d_in"] * d["d_out"] + d["d_out"] for d in sp.values())
    target = params_of(enc, sp, {key: 0 for key in sp})  # 全層を縮めない時の大きさ
    alpha = match_alpha(enc, sp, target, base_dim)
    assert params_of(enc, sp, plan(sp, "entropy", alpha, base_dim)) == target
