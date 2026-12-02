"""README の図を2枚作る。

- 図1: エンコーダの大きさ (圧縮なしに対する%) と CER (%)。論文の規則とエントロピーの規則を重ね、base と small を左右に並べる
- 図2: エンコーダの大きさと、CPU での符号化の時間 (ms)。base と small を左右に並べる
入力は results/compare_<型>.json。時間は results/compare_<型>_latency.json が在ればそちらを使う (負荷の低い時に測り直した物)。
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": ["Hiragino Sans", "Hiragino Kaku Gothic Pro", "Noto Sans CJK JP"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8a85",
                     "axes.labelcolor": "#3d3d3a", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66"})
COLOR = {"paper": "#2a78d6", "entropy": "#eb6834"}
LABEL = {"paper": "論文の規則 (累積の閾値)", "entropy": "エントロピーの規則 (有効ランク)"}
MARK = {"paper": "o", "entropy": "s"}
CER_TOP = 45  # これより上は「同じ語を繰り返す出力」で、軸の外に出す


def load(model, latency=False):
    f = ROOT / "results" / f"compare_{model}{'_latency' if latency else ''}.json"
    if latency and not f.exists():
        f = ROOT / "results" / f"compare_{model}.json"
    return json.loads(f.read_text()), f.name


def series(d, key):
    base = d["rows"][0]
    pts = {"paper": [], "entropy": []}
    for r in d["rows"][1:]:
        pts[r["config"].split()[0]].append((100 * r["encoder_params"] / base["encoder_params"], r[key]))
    return base, {k: sorted(v) for k, v in pts.items()}


def fig_cer():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    for ax, model in zip(axes, ("base", "small")):
        d, _ = load(model)
        base, pts = series(d, "cer")
        ax.axhline(100 * base["cer"], color="#b4b3ad", lw=1, ls="--")
        ax.text(46, 100 * base["cer"] - 0.8, f"圧縮なし {100 * base['cer']:.1f}%", ha="left", va="top", color="#6b6b66", fontsize=9)
        for rule, p in pts.items():
            inside = [(x, 100 * y) for x, y in p if 100 * y <= CER_TOP]
            ax.plot(*zip(*inside), color=COLOR[rule], lw=2, marker=MARK[rule], ms=7, mec="white", mew=1.5, label=LABEL[rule])
            for x, y in inside:
                ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(6, 4 if rule == "entropy" else -12),
                            color="#3d3d3a", fontsize=8.5)
            out = [(x, 100 * y) for x, y in p if 100 * y > CER_TOP]
            for x, y in out:
                ax.annotate("", (x, CER_TOP), xytext=(x, CER_TOP - 5), arrowprops={"arrowstyle": "->", "color": COLOR[rule]})
        if any(100 * y > CER_TOP for p in pts.values() for _, y in p):
            ax.text(56, CER_TOP - 6.5, "55%: 両方とも CER 150%超\n(同じ語を繰り返す出力で使えない)", fontsize=8.5, color="#6b6b66", va="top")
        ax.set_title(f"Whisper {model}", loc="left", fontsize=11, color="#1f1f1d")
        ax.set_xlabel("エンコーダの大きさ (圧縮なしに対する %)")
        ax.set_xlim(45, 102)
        ax.set_ylim(0, CER_TOP)
        ax.grid(axis="y", color="#ecebe7", lw=0.8)
    axes[0].set_ylabel("CER (%)")
    axes[1].legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle("図1: エンコーダの大きさと CER (%)。FLEURS 日本語 test の200発話、Mac の CPU", x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig1_size_vs_cer.png", dpi=160)


def fig_latency():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    names = []
    for ax, model in zip(axes, ("base", "small")):
        d, name = load(model, latency=True)
        names.append(name)
        base, pts = series(d, "encoder_latency_s")
        t0 = 1000 * base["encoder_latency_s"]
        ax.axhline(t0, color="#b4b3ad", lw=1, ls="--")
        ax.text(101, t0 * 1.01, f"圧縮なし {t0:.0f} ms", ha="right", va="bottom", color="#6b6b66", fontsize=9)
        for rule, p in pts.items():
            xs, ys = zip(*[(x, 1000 * y) for x, y in p])
            ax.plot(xs, ys, color=COLOR[rule], lw=2, marker=MARK[rule], ms=7, mec="white", mew=1.5, label=LABEL[rule])
            if rule == "paper":
                for x, y in zip(xs, ys):
                    ax.annotate(f"{t0 / y:.2f}倍", (x, y), textcoords="offset points", xytext=(6, -12), color="#3d3d3a", fontsize=8.5)
        ax.set_title(f"Whisper {model}", loc="left", fontsize=11, color="#1f1f1d")
        ax.set_xlabel("エンコーダの大きさ (圧縮なしに対する %)")
        ax.set_xlim(45, 102)
        ax.set_ylim(0, t0 * 1.15)
        ax.grid(axis="y", color="#ecebe7", lw=0.8)
    axes[0].set_ylabel("30秒の音声の符号化の時間 (ms)")
    axes[1].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle("図2: エンコーダの大きさと CPU での符号化の時間 (ms)。音声3本で各型を交互に20回測った中央値の平均",
                 x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig2_size_vs_latency.png", dpi=160)
    return names


if __name__ == "__main__":
    fig_cer()
    print("図2の時間の出所:", fig_latency())
