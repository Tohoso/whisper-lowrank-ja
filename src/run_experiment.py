"""Whisper のエンコーダを LiteASR の低ランク近似で縮め、日本語の FLEURS で文字誤り率 (CER) と CPU での符号化の時間を測る。

調整 (主成分分析に使う音声) は FLEURS ja_jp の validation、評価は test から取り、同じ音声を使わない。
論文の手順から変えた所 (メモリのため): 各発話の各層の出力 (1500フレーム) から、無作為に --frames 個のフレームだけを
主成分分析に使う。論文は全フレームを使う。

使い方:
  .venv/bin/python src/run_experiment.py --model base --rule none
  .venv/bin/python src/run_experiment.py --model base --rule paper --param 0.99:0.999
  .venv/bin/python src/run_experiment.py --model base --rule entropy --param 1.0
"""
import argparse
import io
import json
import math
import pathlib
import statistics
import sys
import time
import unicodedata

import jiwer
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "liteasr"))
sys.path.insert(0, str(ROOT / "src"))
import whisper  # noqa: E402  (LiteASR が改変した OpenAI Whisper)
from compress_cpu import STEP, LinearLowRank, choose_rank, effective_rank, entropy, pca  # noqa: E402

DATA = ROOT / "data_cache" / "fleurs_ja"
LAYER_NAMES = ["query", "key", "value", "out", "mlp1", "mlp2"]


def load_split(split: str, n: int, seed: int):
    """FLEURS ja_jp の parquet から n 発話を取る (seed で並べ替えて先頭から)。音声は 16kHz の float32。"""
    t = pq.read_table(DATA / f"{split}.parquet", columns=["id", "audio", "transcription"]).to_pylist()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(t))[:n]
    out = []
    for i in idx:
        a, sr = sf.read(io.BytesIO(t[i]["audio"]["bytes"]), dtype="float32")
        assert sr == 16000, sr
        out.append({"id": t[i]["id"], "audio": a, "text": t[i]["transcription"]})
    return out


def norm_ja(text: str) -> str:
    """CER の比べのための正規化: NFKC、句読点と記号と空白を除く (長音の「ー」は文字なので残す)。"""
    t = unicodedata.normalize("NFKC", text)
    return "".join(c for c in t if not unicodedata.category(c).startswith(("P", "S", "Z")) and not c.isspace())


def encoder_linears(model):
    for i, b in enumerate(model.encoder.blocks):
        yield i, {"query": b.attn.query, "key": b.attn.key, "value": b.attn.value, "out": b.attn.out,
                  "mlp1": b.mlp[0], "mlp2": b.mlp[2]}


def set_linear(model, i, name, new):
    b = model.encoder.blocks[i]
    if name in ("query", "key", "value", "out"):
        setattr(b.attn, name, new)
    else:
        b.mlp[0 if name == "mlp1" else 2] = new


def mel_of(model, audio):
    return whisper.log_mel_spectrogram(whisper.pad_or_trim(torch.from_numpy(audio)), n_mels=model.dims.n_mels)[None]


@torch.inference_mode()
def collect(model, items, frames: int, seed: int):
    """調整の音声をエンコーダに流し、各線形層の出力から無作為の frames 個のフレームを集める。"""
    store = {(i, n): [] for i, layers in encoder_linears(model) for n in layers}
    rng = np.random.default_rng(seed)
    pick = {"idx": None}
    hooks = []
    for i, layers in encoder_linears(model):
        for n, mod in layers.items():
            hooks.append(mod.register_forward_hook(
                lambda m, inp, out, key=(i, n): store[key].append(out[0, pick["idx"]].float().cpu())))
    for it in items:
        n_frames = model.dims.n_audio_ctx
        pick["idx"] = torch.from_numpy(rng.choice(n_frames, size=min(frames, n_frames), replace=False))
        model.encoder(mel_of(model, it["audio"]))
    for h in hooks:
        h.remove()
    return {k: torch.cat(v, 0) for k, v in store.items()}


def compress(model, feats, rule: str, param: str):
    """層ごとに k を決めて置き換える。rule="paper" は論文の累積の閾値、"entropy" は有効ランク × param。"""
    base_dim = model.dims.n_audio_state
    report = []
    for (i, n), y in feats.items():
        mean, s, v = pca(y)
        is_attn = n in ("query", "key", "value", "out")
        if rule == "paper":
            th = param.split(":")
            thresh = float(th[0] if is_attn or len(th) == 1 else th[1])
            k = choose_rank(s, thresh)
        else:
            k = int(math.ceil(float(param) * effective_rank(s) / STEP) * STEP)
        limit = (0.5 if is_attn else 0.8) * base_dim
        mod = dict(encoder_linears(model))[i][n]
        replaced = 0 < k <= limit
        if replaced:
            vk = v[:, :k]
            w = mod.weight.detach().double().T
            b = mean + (mod.bias.detach().double() - mean) @ vk @ vk.T if mod.bias is not None else mean - mean @ vk @ vk.T
            set_linear(model, i, n, LinearLowRank((w @ vk).float(), vk.T.float(), b.float()))
        report.append({"layer": i, "name": n, "k": k, "dim_out": int(y.shape[1]), "replaced": replaced,
                       "entropy": round(entropy(s), 4), "effective_rank": round(effective_rank(s), 2)})
    return report


def transcribe(model, audio):
    return model.transcribe(audio, language="ja", task="transcribe", temperature=0.0,
                            condition_on_previous_text=False, fp16=False, verbose=None)["text"]


def evaluate(model, items):
    refs = [norm_ja(it["text"]) for it in items]
    hyps = [norm_ja(transcribe(model, it["audio"])) for it in items]
    return jiwer.cer(refs, hyps), hyps


@torch.inference_mode()
def encoder_latency(model, audio, runs: int):
    mel = mel_of(model, audio)
    for _ in range(2):
        model.encoder(mel)
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.encoder(mel)
        t.append(time.perf_counter() - t0)
    return statistics.median(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base")
    ap.add_argument("--rule", choices=["none", "paper", "entropy"], default="none")
    ap.add_argument("--param", default="0.99:0.999")
    ap.add_argument("--n-calib", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--latency-runs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)

    model = whisper.load_model(a.model, device="cpu").float().eval()
    enc_before = sum(p.numel() for p in model.encoder.parameters())
    report = []
    if a.rule != "none":
        calib = load_split("validation", a.n_calib, a.seed)
        report = compress(model, collect(model, calib, a.frames, a.seed), a.rule, a.param)
    enc_after = sum(p.numel() for p in model.encoder.parameters())
    ev = load_split("test", a.n_eval, a.seed)
    cer, hyps = evaluate(model, ev)
    lat = encoder_latency(model, ev[0]["audio"], a.latency_runs)
    name = f"{a.model}_{a.rule}" + ("" if a.rule == "none" else f"_{a.param}")
    out = {"name": name, "args": vars(a), "encoder_params_before": enc_before, "encoder_params": enc_after,
           "encoder_ratio": enc_after / enc_before, "cer": cer, "encoder_latency_s": lat,
           "layers": report, "examples": [{"ref": norm_ja(ev[j]["text"]), "hyp": hyps[j]} for j in range(3)]}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ("name", "encoder_params", "encoder_ratio", "cer", "encoder_latency_s")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
