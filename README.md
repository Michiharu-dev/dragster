# Dragster

**The World's Fastest Programming Language**

嫌がらせではなく、極端な肉抜きをしたドラッグレース用プログラミング言語。

- AIが書き、テストで担保し、人間は読まない
- 全ての安全チェックを外す。ミスったらプロセスが落ちる
- 代わりに前提（範囲・noalias・fast-math等）を型と注釈で全部宣言し、LLVMに遠慮なく最適化させる
- 標準ライブラリは最速実装を初期装備する（例: ビット並列Levenshtein）

## ベンチマーク（Levenshtein距離、2000文字×20回）

| 実装 | 時間 |
|---|---|
| 素朴DP (Clang) | 約323ms |
| 前提宣言DP (Clang) | 約94ms |
| ビット並列 C++版 (Myers/Hyyrö) | 約4.65ms |
| ビット並列 Dragster版 (`examples/lev2.dsr`) | 約4.75ms |

## ベンチマーク（浮動小数点、`examples/nn.dsr` vs C++ -O3 -ffast-math）

| 処理 | C++版 | Dragster版 |
|---|---|---|
| dot積 f32（8192要素×5000回） | 約3.8ms | 約3.4ms |
| 行列ベクトル積+ReLU（512×512×200回） | 約3.6ms | 約3.2ms |
| saxpy+ReLU（65536要素×2000回） | 約14.8ms | 約14.8ms |

`align=64` / `noalias` / fast-math の前提宣言が効く分、C++版と同等〜やや高速。

## ベンチマーク（明示的SIMD、`examples/nn_simd.dsr`）

| 処理 | C++版 | Dragster従来版 | Dragster SIMD版 |
|---|---|---|---|
| dot積 f32（8192要素×5000回） | 約3.8ms | 約3.5ms | 約3.1ms（`vec<f32,8>`×4acc） |
| 行列ベクトル積+ReLU（512×512×200回） | 約3.6ms | 約3.2ms | 約3.5ms |
| saxpy+ReLU（65536要素×2000回） | 約14.8ms | 約14.8ms | 約9.2ms（融合1パス） |

明示的SIMD型 `vec<f32,16>`（ネイティブ幅 `vec<f32>` は `--simd-bits` で指定）、
`vload`/`vstore`/`fma`/`hsum` 等の組み込みで書く。

## ベンチマーク（並列ループ、`examples/parallel.dsr`、4スレッド）

| 処理 | 単スレッド | Dragster並列 |
|---|---|---|
| 行列ベクトル積+ReLU（2048×2048×50回） | 約17〜19ms | 約5.3〜10ms |
| 行列ベクトル積+ReLU（512×512×500回） | 約8ms | 約6.5〜7.9ms |
| saxpy+ReLU（1048576要素×400回） | 約61〜68ms（SIMD） | 約22〜31ms |
| saxpy+ReLU（65536要素×2000回） | 約9.1ms（SIMD） | 約25〜33ms（起床コストで負け） |

`@parallel for` で依存なしを宣言するだけ。スレッド数は環境変数
`DRAGSTER_THREADS` > `@parallel(N)` > オンラインCPU数。
スレッドプールは生成IRに内蔵で、追加リンクフラグは不要。
小さい仕事では起床コストが支配的なので、並列化は大きめのループに。

## 構成

- `SPEC.md` — 仕様案
- `dragster.py` — コンパイラ（パーサー→LLVM IR生成。複数関数・前方参照・再帰、
  u64・ビット演算・キャリー付き加算 `addcarry`、f32/f64・fast-math前提、
  if/for・2次元静的バッファ対応）
- `examples/lev.dsr` — 前提宣言DP版 / `examples/lev2.dsr` — ビット並列版
- `examples/nn.dsr` — 浮動小数点の例（dot積・行列ベクトル積・ReLU・saxpy・clamp）
- `examples/nn_simd.dsr` — 明示的SIMD版（vec型・fma・水平リダクション）
- `examples/parallel.dsr` — `@parallel for` 並列版（行列ベクトル積・saxpy）
- `bench*.cpp` — ベンチマーク・照合テスト（`bench_dragster.cpp` が
  Dragster版 vs C++版の2044件照合＋ベンチ、`bench_nn.cpp` が浮動小数点の
  102件照合（許容誤差付き）＋ベンチ、`bench_simd.cpp` がSIMD版の
  152件照合＋C++/従来版/intrinsics比較ベンチ、`bench_parallel.cpp` が
  並列版の61件照合＋単スレッド/C++自前プール比較ベンチ）

目指せ、アセンブリ超え。
