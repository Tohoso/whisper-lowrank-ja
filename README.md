# Low-rank compression of the Whisper encoder on CPU for Japanese speech, with an entropy-based rank rule

**Summary.** This repository reproduces LiteASR (Kamahori et al., EMNLP 2025), a low-rank compression method for the Whisper encoder, on a CPU-only machine (Apple M3) with Japanese speech from FLEURS. Compressing the Whisper small encoder to 78% of its size raises the character error rate (CER) from 13.0% to 15.2% and speeds up encoding on CPU by 1.12x. It also adds a rule that sets each layer's rank from the entropy of its singular-value spectrum (the effective rank, the same quantity as the entanglement entropy of a matrix product state). At equal encoder size, the entropy rule lowers CER from 34.9% to 22.1% when the encoder is halved, and ties or loses to the original rule at milder compression. Differences are checked per utterance with a paired bootstrap and a sign test.

# Whisper のエンコーダの低ランク圧縮を、CPU と日本語の音声で再現し、層ごとの圧縮の強さを決める規則を1つ足して比べる

2025年の論文 LiteASR (Kamahori ほか, EMNLP 2025, arXiv:2502.20583) を、GPU の無い CPU (Apple M3) と日本語の音声 (FLEURS ja_jp) で再現した。Whisper small のエンコーダを78%の大きさに縮めると、CER は13.0%から15.2%に上がり、CPU での符号化は1.12倍速くなった。

そのうえで、層ごとに残す次元を「特異値の分布のエントロピー (有効ランク)」で決める規則を足し、同じエンコーダの大きさで論文の規則と比べた。エンコーダを半分に縮める領域では、足した規則が CER を34.9%から22.1%に下げた。縮め方が穏やかな4組では、論文の規則の CER が0.5〜5.2ポイント低かった。このうち2組の差は発話ごとの検定で誤差の範囲を越え、残りの2組は誤差の範囲だった。

## 背景

足した規則は、筆者の修士論文の量子多体系の数値計算で使った量を、ニューラルネットワークの層に持ち込んだ物だ。修士論文では、1次元の量子スピン鎖の基底状態を行列積状態 (MPS) で表し、密度行列くりこみ群 (DMRG) で求めた。鎖を中央で2つに分けた時のエンタングルメントエントロピーは、その切れ目のシュミット係数 (特異値) の2乗を確率と見たシャノンのエントロピーで、2つの部分の間の量子相関の大きさを表す。図0のように、このエントロピーは量子相転移の臨界点の近くで最大になる。修士論文では、最大になる磁場をサイト数ごとに追って臨界点を求める方法を提案し、厳密な臨界点が分かっている一様な系で確かめたうえで、相互作用がランダムな系に当てた。

![図0](figures/thesis_ee_vs_field.png)

図0: 一様な (相互作用に乱れの無い) 1次元横磁場イジング模型で、鎖の中央で2つに分けた時のエンタングルメントエントロピー (縦軸) と、横磁場の強さ g/J₀ (横軸)。N はサイト数で、厳密な臨界点は g/J₀ = 1。出所は筆者の修士論文「横磁場中の 1 次元ランダムイジング模型の量子臨界点」(2023年) の図4.1 (a)。

同じ式は、行列の特異値の分布にもそのまま使える。線形層の出力の特異値の2乗を確率と見たエントロピーを H とすると、exp(H) は「実質的に何個の方向に情報が載っているか」を表す有効ランクになる。この repository では、層ごとに残す次元をこの有効ランクに比例させる規則を立て、LiteASR の規則 (特異値の2乗の累積の割合で切る) と比べた。

## 目的

1つ目は、論文の手法を、論文が測っていない条件 (CPU、32ビットの浮動小数、日本語、Whisper の小さい型) で動かし、大きさ、誤り率、速さがどう変わるかを数で示す事だ。2つ目は、論文が層ごとの次元を決める規則に対して、分布の広がりから次元を決める別の規則を立て、同じ大きさで比べて、どの領域で勝ち、どの領域で負けるかを示す事だ。

## やった事

1. **圧縮の本体を CPU 向けに書き直した。** LiteASR の公開のコードは GPU と16ビットの浮動小数に決め打ちで、CPU では動かない。圧縮の本体を、CPU と32ビットで動く形に書き直した (`src/compress_cpu.py`、試験は `tests/test_compress.py`)。圧縮の式は論文と同じだ。各線形層の出力 Y を、平均 Y_mean と、Y − Y_mean の上位 k 個の主成分への射影で近似し、1つの線形層を2つの小さい線形層の積に置き換える
2. **論文の規則で再現した。** 層ごとの k は、出力の特異値の2乗の累積の割合が閾値 θ を越える最小の16の倍数とする。注意の層と MLP の層で θ を分ける。閾値は3段 (0.95:0.99、0.99:0.999、0.999:0.9999。左が注意の層、右が MLP) で、論文の設定 (b) は0.99:0.999 だ。k が元の次元の半分 (注意の層) か8割 (MLP) を越える層は縮めない。この上限は LiteASR の公開のコードに合わせた
3. **規則を1つ足した。** k = ⌈α × exp(H) / 16⌉ × 16。H は特異値の2乗を確率と見たシャノンのエントロピーだ。累積の規則は分布の裾の重さで k を決め、この規則は分布の広がりで k を決める
4. **同じ大きさで比べた。** 論文の規則の閾値ごとにエンコーダのパラメータ数を出し、足した規則の α を二分探索でその数に合わせた (差はどの組も0.2%未満)。同じ評価の音声で CER を測った (`src/compare_rules.py`)
5. **符号化の時間は交互に測った。** 圧縮なしの型と縮めた型を1回ずつ交互に並べ、30秒の音声3本のそれぞれで20回測った。各型の値は、音声ごとの中央値を3本で平均した物だ。交互に並べると、計算機の負荷の揺れが全部の型に同じだけ載る

評価の条件: FLEURS ja_jp の test から200発話 (seed 0 で選んだ)。調整は validation から100発話 (論文と同じ本数で、評価の発話とは別の split)。CER は、正解と出力の両方を NFKC に直して句読点、記号、空白を除いた後の文字の誤り率だ。200発話の誤りの和を、正解の文字数の和で割った。デコードは温度0の貪欲法で、前の区間の文を条件にしない。Whisper のパラメータ数は、openai/whisper の README の表で base が74M、small が244M (エンコーダとデコーダの合計)。エンコーダだけでは base が19,822,592、small が87,002,112 だ。

## 結果

表1: 論文の規則で縮めた時の、エンコーダの大きさ、CER、CPU での符号化の時間 (FLEURS 日本語 test の200発話)

| 型 | 閾値 (注意:MLP) | エンコーダの大きさ | CER | 符号化の時間 (30秒の音声) | 圧縮なしとの速さの比 |
|---|---|---|---|---|---|
| base | 圧縮なし | 19,822,592 (100%) | 24.5% | 274.2 ms | 1.00 |
| base | 0.95:0.99 | 10,855,424 (54.8%) | 156.9% (同じ語を繰り返す出力で使えない) | 221.8 ms | 1.24 |
| base | 0.99:0.999 | 16,573,440 (83.6%) | 27.9% | 258.5 ms | 1.06 |
| base | 0.999:0.9999 | 19,030,016 (96.0%) | 24.8% | 264.6 ms | 1.04 |
| small | 圧縮なし | 87,002,112 (100%) | 13.0% | 954.3 ms | 1.00 |
| small | 0.95:0.99 | 43,868,160 (50.4%) | 34.9% | 723.2 ms | 1.32 |
| small | 0.99:0.999 | 68,124,672 (78.3%) | 15.2% | 848.8 ms | 1.12 |
| small | 0.999:0.9999 | 79,660,032 (91.6%) | 13.2% | 908.3 ms | 1.05 |

速さの比は、圧縮なしの時間を縮めた型の時間で割った値。計算機は Apple M3 (8コア、メモリ24GB) で、PyTorch 2.6.0 の CPU の8スレッドで測った。時間は CER の評価を飛ばし、他の処理が少ない時に測り直した物だ (`results/compare_{base,small}_latency.json`)。他の処理が多い時に測った値 (`results/compare_{base,small}.json`) でも、small の比は1.31、1.12、1.05で、差は0.01以内だった。

表2: 同じエンコーダの大きさでの、論文の規則と足した規則の CER

| 型 | 合わせた大きさ | 論文の規則 | 足した規則 (α) | 差 (足した規則 − 論文の規則) | 発話ごとの差の確かめ |
|---|---|---|---|---|---|
| base | 54.7% | 156.9% | 152.6% (5.83) | 両方とも使えない | なし |
| base | 83.6% | 27.9% | 33.1% (21.2) | +5.2 | 論文の規則が低い (95%区間 +1.7〜+8.8、符号検定 p<0.001) |
| base | 96.0% | 24.8% | 26.1% (86.3) | +1.4 | 差は誤差の範囲 (95%区間 −0.5〜+4.2、符号検定 p=1.00) |
| small | 50.4% | 34.9% | 22.1% (5.25) | −12.8 | 足した規則が低い (95%区間 −19.6〜−7.9、154発話で足した規則の誤りが少なく、29発話で多い。符号検定 p<0.001) |
| small | 78.3% | 15.2% | 15.8% (11.9) | +0.5 | 差は誤差の範囲 (95%区間 −0.3〜+1.4、符号検定 p=0.67) |
| small | 91.6% | 13.2% | 14.2% (27.7) | +1.0 | 論文の規則が低い (95%区間 +0.3〜+1.7、符号検定 p=0.009) |

発話ごとの差の確かめ: 評価の200発話を復元抽出で1万回選び直し、CER の差の95%区間を出した (対応のある bootstrap)。あわせて、発話ごとに誤りが少ない方を数え、引き分けを除いて二項検定 (両側) を掛けた (`src/paired_test.py`、結果は `results/paired_test.json`)。発話ごとの出力を残すため、この確かめの組だけを同じ seed で流し直した。流し直しの CER は、表の値と一致した。

![図1](figures/fig1_size_vs_cer.png)

![図2](figures/fig2_size_vs_latency.png)

## 分かった事

- **CPU でも、small では縮めた分だけ符号化が速くなる。** small は50%で1.32倍、78%で1.12倍だった。base は CER を保てる2つの設定で1.04〜1.06倍だった。推測では、base は層の幅が512と小さく、1つの行列の積を2つに分けた分の手間が、減った計算と打ち消し合う。この推測は確かめていない
- **日本語の small では、論文の設定 (b) で CER が2.2ポイント上がる。** 論文の表1では、英語の large-v3 が設定 (b) で平均の WER を10.1%から10.2%に上げただけだった。ここでは言語と型の大きさの両方が論文と違うので、どちらが精度の落ち方を大きくしたかは分けられない
- **縮めすぎると、出力が壊れる。** base の54.8%は CER が150%を越えた。同じ語を繰り返す出力になり、誤りの数が正解の文字数を上回った
- **足した規則は、強く縮める領域で勝ち、穏やかな領域では勝たない。** small を半分に縮める組では CER を12.8ポイント下げ、200発話のうち154発話で誤りが減った。穏やかな4組では論文の規則より0.5〜5.2ポイント高かった。このうち base の84%と small の92%は誤差の範囲を越えて負け、small の78%と base の96%は誤差の範囲だった
- **2つの規則は、予算の配り方が違う。** small の78%で、まるごと残した層は72層のうち、論文の規則が14、足した規則が39だった。足した規則は、有効ランクが1に近い層 (特異値が1つだけ大きい層) を強く縮め、浮いた予算で多くの層をまるごと残す。半分に縮める領域では、この配り方が誤りを減らした。穏やかな領域では、強く縮めた少数の層の誤りが残る、と推測している。この推測は確かめていない。確かめるには、層ごとに縮めた時の CER の上がり方を測る

## 論文の手順から変えた所

論文は GPU と16ビットの浮動小数で計算し、英語の8つのデータで WER を測った。ここでは CPU と32ビットで計算し、日本語の FLEURS で CER を測った。論文は速さのために GPU 向けの注意の計算を Triton で書いているが、ここでは使っていない。この repository の速さは、線形層を2つに分けた事だけから来る。論文は、速さのうちどれだけがその処理から来るかを分けて示していない。

主成分分析に使うフレームも減らした。調整の各発話の各層の出力は1500フレームある。そこから無作為に、base は300、small は150フレームを選んだ。全フレームを使うと、small の出力の保存に約32GB が要り、計算機のメモリの24GB を越える。

## 確かめていない事

評価は1つの seed で選んだ200発話だけだ。調整の発話の選び方を変えた時の揺れは測っていない。足した規則の負け方の仕組み (「分かった事」の最後の項目) も確かめていない。

有効ランクの元の定義 (Roy & Vetterli, EUSIPCO 2007) は特異値そのものを正規化する。ここでは、エンタングルメントエントロピーと同じく特異値の2乗を使った。

## 次に試す事

最初に試すのは、2つの規則を混ぜる事だ。累積の規則で各層の最低の k を決め、残りの予算を有効ランクで配る。強く縮める領域の勝ちを残したまま、穏やかな領域の負けを消せるかを見る。

その前提として、層ごとの感度を測る。1層だけを縮めた時の CER の上がり方を全層で測り、2つの規則が配った k と比べる。そのあと medium と large-v3-turbo に広げ、論文の表1の英語の数と並べる。

## 再現の命令

```zsh
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
src/fetch_data.sh                                    # FLEURS ja_jp の validation と test (合わせて約760MB)
.venv/bin/python -m pytest -q tests                  # 試験
.venv/bin/python -I src/compare_rules.py --model base --frames 300    # 表1と表2の base (Apple M3 で約25分)
.venv/bin/python -I src/compare_rules.py --model small --frames 150   # 表1と表2の small (約65分)
.venv/bin/python -I src/compare_rules.py --model base --frames 300 --skip-eval    # 符号化の時間だけ (他の処理が少ない時に流す)
.venv/bin/python -I src/compare_rules.py --model small --frames 150 --skip-eval
.venv/bin/python -I src/compare_rules.py --model base --frames 300 --thresholds 0.999:0.9999 --latency-rounds 1 --latency-audios 1 --tag _hyps
.venv/bin/python -I src/compare_rules.py --model small --frames 150 --thresholds 0.99:0.999,0.999:0.9999 --latency-rounds 1 --latency-audios 1 --tag _hyps
.venv/bin/python -I src/compare_rules.py --model base --frames 300 --thresholds 0.99:0.999 --latency-rounds 1 --latency-audios 1 --tag _hyps2
.venv/bin/python -I src/compare_rules.py --model small --frames 150 --thresholds 0.95:0.99 --latency-rounds 1 --latency-audios 1 --tag _hyps2
.venv/bin/python -I src/paired_test.py results/compare_base_hyps2.json results/compare_base_hyps.json results/compare_small_hyps2.json results/compare_small_hyps.json   # 表2の発話ごとの差
.venv/bin/python -I src/make_figures.py              # 図1と図2
```

Whisper の重みは、初回の実行で openai/whisper の配布元から取られる。

## 置き場

| 物 | 置き場 |
|---|---|
| 圧縮の本体 (CPU と32ビット) | `src/compress_cpu.py` |
| 1設定の実験 | `src/run_experiment.py` |
| 規則の比べ (表1、表2、図の元) | `src/compare_rules.py`、結果は `results/` (中身は `results/README.md`) |
| 発話ごとの差の確かめ | `src/paired_test.py` |
| 図 | `src/make_figures.py`、`figures/` |
| データの取得 | `src/fetch_data.sh` |
| 試験 | `tests/` |
| LiteASR が改変した Whisper (変えていない) | `third_party/liteasr/whisper/` (出所とライセンスは `third_party/liteasr/NOTICE.md`) |

## 引用した物とライセンス

この repository のコード (`third_party/` の外) は MIT License だ (`LICENSE`)。`third_party/liteasr/` は LiteASR の Apache License 2.0 と、OpenAI Whisper の MIT License に従う。`results/` の正解の文字起こしは FLEURS から作った物で、CC BY 4.0 に従う。

- LiteASR: Keisuke Kamahori, Jungo Kasai, Noriyuki Kojima, Baris Kasikci. "LiteASR: Efficient Automatic Speech Recognition with Low-Rank Approximation." EMNLP 2025. arXiv:2502.20583. https://github.com/efeslab/LiteASR (Apache License 2.0)
- Whisper: Alec Radford ほか. "Robust Speech Recognition via Large-Scale Weak Supervision." 2022. https://github.com/openai/whisper (MIT License)
- FLEURS: Alexis Conneau ほか. "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech." arXiv:2205.12446, 2022. https://huggingface.co/datasets/google/fleurs (CC BY 4.0)
- 有効ランク: Olivier Roy, Martin Vetterli. "The effective rank: A measure of effective dimensionality." EUSIPCO 2007
- 図0: 細川透「横磁場中の 1 次元ランダムイジング模型の量子臨界点」修士論文, 2023年
