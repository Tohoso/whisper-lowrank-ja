# results の中身

| file | 中身 |
|---|---|
| `compare_{base,small}.json` | 表1と表2の元。論文の規則とエントロピーの規則の、閾値ごとのエンコーダの大きさ、CER、層ごとの k、層ごとの有効ランク |
| `compare_{base,small}_latency.json` | 表1と図2の符号化の時間。CER の評価を飛ばし、他の処理が少ない時に測り直した物 |
| `compare_{base,small}_hyps*.json` | 表2の発話ごとの差の確かめに使った、発話ごとの認識結果 (`rows[].hyps`) と正解 (`refs`) |
| `paired_test.json` | 表2の発話ごとの差の確かめ (対応のある bootstrap と符号検定) |

`refs` と `eval_ids` は FLEURS (Conneau ほか, 2022、https://huggingface.co/datasets/google/fleurs) の日本語 (ja_jp) の test の文字起こしと発話の番号から作った。FLEURS は CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) で公開されている。この repository では、文字起こしを NFKC に直し、句読点、記号、空白を除いた。`hyps` は、その発話の音声を Whisper で認識した結果だ。
