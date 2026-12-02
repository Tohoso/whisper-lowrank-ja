# third_party/liteasr の出所

`whisper/` は、LiteASR (https://github.com/efeslab/LiteASR、commit da5be85) の `src/whisper/` をそのまま写した物だ。LiteASR は Apache License 2.0 で公開されている (写しは同じ dir の `LICENSE`)。

LiteASR の `src/whisper/` は、OpenAI Whisper (https://github.com/openai/whisper、MIT License) を改変した物だ。改変の中身は、エンコーダの各線形層の出力を調整 (calibration) の間だけ記録する hook だ。Whisper の著作権表示と許諾の文は `whisper/LICENSE` に置いた。

この repository では、写した `whisper/` を変えていない。LiteASR の圧縮の本体 (`src/compress.py`) は写さず、CPU と32ビットの浮動小数で動くように書き直した物を、この repository の `src/compress_cpu.py` に置いた。
