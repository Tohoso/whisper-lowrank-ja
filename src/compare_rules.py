"""層ごとの k の決め方を、同じエンコーダの大きさで比べる。

- 論文の規則 (paper): 特異値の2乗の累積の割合が閾値を越える最小の16の倍数 (注意の層と MLP で閾値を分ける)
- 足した規則 (entropy): k = ceil(α × 有効ランク / 16) × 16。有効ランクは exp(H)、H は特異値の2乗を確率と見たエントロピー
  (MPS を2つに分けた時のエンタングルメントエントロピーと同じ式。Roy & Vetterli 2007 の有効ランクは特異値そのものを使う)

論文の規則の閾値ごとにエンコーダのパラメータ数を出し、entropy の α を二分探索でその数に合わせてから、
同じ評価の音声で CER を測る。符号化の時間は、型を交互に並べて測り、Mac の負荷の揺れを両方に同じだけ載せる。
"""
import argparse
import copy
import json
import math
import os
import pathlib
import statistics
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from compress_cpu import STEP, LinearLowRank, choose_rank, effective_rank, entropy, pca  # noqa: E402
from run_experiment import collect, encoder_linears, evaluate, load_split, mel_of, norm_ja, set_linear, whisper  # noqa: E402


def spectra_of(model, feats):
    sp = {}
    for (i, n), y in feats.items():
        mean, s, v = pca(y)
        mod = dict(encoder_linears(model))[i][n]
        sp[(i, n)] = {"mean": mean.float(), "s": s.float(), "v": v.float(), "d_in": mod.weight.shape[1],
                      "d_out": mod.weight.shape[0], "bias": mod.bias is not None}
    return sp


def plan(sp, rule, param, base_dim):
    ks = {}
    for (i, n), d in sp.items():
        attn = n in ("query", "key", "value", "out")
        if rule == "paper":
            th = str(param).split(":")
            k = choose_rank(d["s"], float(th[0] if attn or len(th) == 1 else th[1]))
        else:
            k = int(math.ceil(param * effective_rank(d["s"]) / STEP) * STEP)
        ks[(i, n)] = k if 0 < k <= (0.5 if attn else 0.8) * base_dim else 0
    return ks


def params_of(enc_before, sp, ks):
    p = enc_before
    for key, k in ks.items():
        if k:
            d = sp[key]
            p += -(d["d_in"] * d["d_out"] + (d["d_out"] if d["bias"] else 0)) + d["d_in"] * k + k * d["d_out"] + d["d_out"]
    return p


def build(model, sp, ks):
    m = copy.deepcopy(model)
    for (i, n), k in ks.items():
        if not k:
            continue
        d, mod = sp[(i, n)], dict(encoder_linears(m))[i][n]
        vk, mean = d["v"][:, :k].double(), d["mean"].double()
        w = mod.weight.detach().double().T
        b = mean + (mod.bias.detach().double() - mean) @ vk @ vk.T if mod.bias is not None else mean - mean @ vk @ vk.T
        set_linear(m, i, n, LinearLowRank((w @ vk).float(), vk.T.float(), b.float()))
    return m


def match_alpha(enc_before, sp, target, base_dim):
    # 有効ランクは1以上なので、α = base_dim なら全層の k が上限 (注意 0.5、MLP 0.8 × base_dim) を越え、縮めない時の大きさに届く。
    # 上限を20にすると、有効ランクが1に近い層を解けず、base の2つと small の1つで大きさが合わなかった
    lo, hi = 0.05, float(base_dim)
    for _ in range(40):
        mid = (lo + hi) / 2
        if params_of(enc_before, sp, plan(sp, "entropy", mid, base_dim)) < target:
            lo = mid
        else:
            hi = mid
    # 目標に近い方を返す (k が16刻みなので、ぴったりには合わない)
    cands = [lo, hi]
    return min(cands, key=lambda a: abs(params_of(enc_before, sp, plan(sp, "entropy", a, base_dim)) - target))


@torch.inference_mode()
def interleaved_latency(models, audios, rounds):
    """音声ごとに、全部の型を交互に rounds 回ずつ測る。型ごとに、音声ごとの中央値と、その平均を返す。"""
    per_audio = {name: [] for name in models}
    for audio in audios:
        mels = {name: mel_of(m, audio) for name, m in models.items()}
        for name, m in models.items():
            for _ in range(2):
                m.encoder(mels[name])
        t = {name: [] for name in models}
        for _ in range(rounds):
            for name, m in models.items():
                t0 = time.perf_counter()
                m.encoder(mels[name])
                t[name].append(time.perf_counter() - t0)
        for name, v in t.items():
            per_audio[name].append(statistics.median(v))
    return {name: (statistics.mean(v), v) for name, v in per_audio.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base")
    ap.add_argument("--thresholds", default="0.95:0.99,0.99:0.999,0.999:0.9999")
    ap.add_argument("--n-calib", type=int, default=100)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--latency-rounds", type=int, default=20)
    ap.add_argument("--latency-audios", type=int, default=3)
    ap.add_argument("--skip-eval", action="store_true", help="CER を測らず、型を作って符号化の時間だけを測る")
    ap.add_argument("--tag", default="", help="結果の file 名の末尾に足す (前の結果を上書きしない)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)

    base = whisper.load_model(a.model, device="cpu").float().eval()
    base_dim = base.dims.n_audio_state
    enc_before = sum(p.numel() for p in base.encoder.parameters())
    sp = spectra_of(base, collect(base, load_split("validation", a.n_calib, a.seed), a.frames, a.seed))
    ev = load_split("test", a.n_eval, a.seed)

    rows, models = [], {"none": base}
    cer0, hyps0 = (None, None) if a.skip_eval else evaluate(base, ev)
    rows.append({"config": "none", "encoder_params": enc_before, "cer": cer0, "hyps": hyps0})
    for th in a.thresholds.split(","):
        ks_p = plan(sp, "paper", th, base_dim)
        target = params_of(enc_before, sp, ks_p)
        alpha = match_alpha(enc_before, sp, target, base_dim)
        ks_e = plan(sp, "entropy", alpha, base_dim)
        for name, ks in ((f"paper {th}", ks_p), (f"entropy α={alpha:.3f} (paper {th} に合わせた)", ks_e)):
            m = build(base, sp, ks)
            got = sum(p.numel() for p in m.encoder.parameters())
            assert got == params_of(enc_before, sp, ks), (got, params_of(enc_before, sp, ks))
            cer, hyps = (None, None) if a.skip_eval else evaluate(m, ev)
            rows.append({"config": name, "encoder_params": got, "encoder_ratio": got / enc_before, "cer": cer, "hyps": hyps,
                         "ks": {f"{i}.{n}": k for (i, n), k in ks.items()}})
            models[name] = m
            print(json.dumps({k: rows[-1][k] for k in ("config", "encoder_params", "cer")}, ensure_ascii=False), flush=True)
    load_before = os.getloadavg()
    lat = interleaved_latency(models, [e["audio"] for e in ev[:a.latency_audios]], a.latency_rounds)
    load_after = os.getloadavg()
    for r in rows:
        r["encoder_latency_s"], r["encoder_latency_per_audio_s"] = lat[r["config"]]
    spectra = {f"{i}.{n}": {"entropy": entropy(d["s"]), "effective_rank": effective_rank(d["s"]), "d_out": d["d_out"]}
               for (i, n), d in sp.items()}
    out = {"model": a.model, "args": vars(a), "rows": rows, "spectra": spectra,
           "eval_ids": [e["id"] for e in ev], "refs": [norm_ja(e["text"]) for e in ev],
           "loadavg_1_5_15": {"before_latency": load_before, "after_latency": load_after}}
    (ROOT / "results" / f"compare_{a.model}{'_latency' if a.skip_eval else ''}{a.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for r in rows:
        cer = "   -   " if r["cer"] is None else f"{r['cer'] * 100:6.2f}%"
        print(f"{r['config']:<45} params {r['encoder_params']:>10,}  CER {cer}  enc {r['encoder_latency_s'] * 1000:7.1f} ms")


if __name__ == "__main__":
    main()
