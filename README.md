# Dragster

**The World's Fastest Programming Language**

嫌がらせではなく、極端な肉抜きをしたドラッグレース用プログラミング言語。

- AIが書き、テストで担保し、人間は読まない
- 全ての安全チェックを外す。ミスったらプロセスが落ちる
- 代わりに前提（範囲・noalias・fast-math等）を型と注釈で全部宣言し、LLVMに遠慮なく最適化させる
- チューリング完全は維持する。それができなきゃプログラミング言語じゃない
- 標準ライブラリは最速実装を初期装備する（例: ビット並列Levenshtein）

## ベンチマーク（Levenshtein距離、2000文字×20回）

| 実装 | 時間 |
|---|---|
| 素朴DP (Clang) | 約323ms |
| 前提宣言DP (Clang) | 約94ms |
| ビット並列 C++版 (Myers/Hyyrö) | 約4.65ms |
| ビット並列 Dragster版 (`lev2.dsr`) | 約4.75ms |

## ベンチマーク（浮動小数点、`nn.dsr` vs C++ -O3 -ffast-math）

| 処理 | C++版 | Dragster版 |
|---|---|---|
| dot積 f32（8192要素×5000回） | 約3.8ms | 約3.4ms |
| 行列ベクトル積+ReLU（512×512×200回） | 約3.6ms | 約3.2ms |
| saxpy+ReLU（65536要素×2000回） | 約14.8ms | 約14.8ms |

`align=64` / `noalias` / fast-math の前提宣言が効く分、C++版と同等〜やや高速。

## 構成

- `SPEC.md` — 仕様案
- `dragster.py` — コンパイラ（パーサー→LLVM IR生成。複数関数・前方参照・再帰、
  u64・ビット演算・キャリー付き加算 `addcarry`、f32/f64・fast-math前提、
  if/for・2次元静的バッファ対応）
- `lev.dsr` — 前提宣言DP版 / `lev2.dsr` — ビット並列版
- `nn.dsr` — 浮動小数点の例（dot積・行列ベクトル積・ReLU・saxpy・clamp）
- `bench*.cpp` — ベンチマーク・照合テスト（`bench_dragster.cpp` が
  Dragster版 vs C++版の2044件照合＋ベンチ、`bench_nn.cpp` が浮動小数点の
  102件照合（許容誤差付き）＋ベンチ）

目指せ、アセンブリ超え。
