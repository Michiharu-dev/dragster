# Dragster ベンチマーク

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

