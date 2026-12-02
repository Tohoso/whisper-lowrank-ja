"""src/paired_test.py の試験。発話ごとの誤りの数から、2つの型の CER の差のばらつきを測る。"""
import pathlib
import sys

import jiwer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from paired_test import char_errors, compare_pair  # noqa: E402

REFS = ["きょうははれ", "あしたはあめ", "ねこがいる", "いぬもいる"]


def test_char_errors_sum_matches_jiwer_corpus_cer():
    hyps = ["きょうははれ", "あしたはゆき", "ねこが", "いぬもいるよ"]
    e, n = char_errors(REFS, hyps)
    assert abs(sum(e) / sum(n) - jiwer.cer(REFS, hyps)) < 1e-12


def test_same_outputs_give_zero_difference():
    r = compare_pair(REFS, REFS, REFS, n_boot=200, seed=0)
    assert r["diff"] == 0 and r["ci95"] == [0.0, 0.0] and r["a_better"] == 0 and r["b_better"] == 0


def test_b_worse_everywhere_gives_positive_interval():
    worse = [h[:-1] for h in REFS]
    r = compare_pair(REFS, REFS, worse, n_boot=500, seed=0)
    assert r["diff"] > 0 and r["ci95"][0] > 0 and r["a_better"] == 4
