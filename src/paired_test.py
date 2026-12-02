"""近い組で、2つの型の CER の差がばらつきの中かを、発話ごとの誤りの数で確かめる。

- 対応のある bootstrap: 評価の発話を復元抽出で選び直し、CER の差 (b − a) の95%区間を出す
- 符号検定: 発話ごとに誤りが少ない方を数え、引き分けを除いて二項検定 (両側) を掛ける
入力は compare_rules.py --tag _hyps が書く JSON (各行に hyps、全体に refs)。
"""
import argparse
import json
import pathlib

import jiwer
import numpy as np
from scipy.stats import binomtest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def char_errors(refs, hyps):
    """発話ごとの文字の誤りの数 (置換 + 脱落 + 挿入) と、正解の文字数を返す。"""
    errs, lens = [], []
    for r, h in zip(refs, hyps):
        o = jiwer.process_characters(r, h)
        errs.append(o.substitutions + o.deletions + o.insertions)
        lens.append(len(r))
    return errs, lens


def compare_pair(refs, hyps_a, hyps_b, n_boot=10000, seed=0):
    ea, n = char_errors(refs, hyps_a)
    eb, _ = char_errors(refs, hyps_b)
    ea, eb, n = np.array(ea), np.array(eb), np.array(n)
    diff = (eb.sum() - ea.sum()) / n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(n_boot, len(n)))
    boot = (eb[idx].sum(1) - ea[idx].sum(1)) / n[idx].sum(1)
    a_better, b_better = int((ea < eb).sum()), int((eb < ea).sum())
    p = binomtest(a_better, a_better + b_better).pvalue if a_better + b_better else 1.0
    return {"cer_a": float(ea.sum() / n.sum()), "cer_b": float(eb.sum() / n.sum()), "diff": float(diff),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "a_better": a_better, "b_better": b_better, "ties": int(len(n) - a_better - b_better), "sign_p": float(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="results/compare_<型>_hyps.json")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    out = []
    for f in a.files:
        d = json.loads(pathlib.Path(f).read_text())
        rows = [r for r in d["rows"] if r["config"] != "none"]
        for pa, en in zip(rows[0::2], rows[1::2]):
            assert pa["config"].startswith("paper") and en["config"].startswith("entropy"), (pa["config"], en["config"])
            r = {"model": d["model"], "paper": pa["config"], "entropy": en["config"],
                 **compare_pair(d["refs"], pa["hyps"], en["hyps"], a.n_boot)}
            out.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    (ROOT / "results" / "paired_test.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
