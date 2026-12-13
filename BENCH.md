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

本物のOpenMP版（この環境は libomp がないため g++ `-fopenmp` = libgomp で
リンク。libomp がある環境では clang++ `-fopenmp` でも同じソースが使える）と
比較する。**計測はプロセスを分ける**（`bench_parallel dragster` と
`bench_parallel openmp` を別々に実行。両プールのスピン待ちがCPUを
取り合って数字が壊れるため）。

VMのCPUクォータ・ノイズで回ごとの振れが大きいため、複数回実行の
best〜典型値の幅で書く。

| 処理 | 単スレッド | Dragster並列 | OpenMP |
|---|---|---|---|
| 行列ベクトル積+ReLU（512×512×500回） | 約7.8〜8.5ms | 約2.2〜3.2ms | 約2.5〜4.0ms |
| 行列ベクトル積+ReLU（2048×2048×50回） | 約17〜20ms | 約4.7〜7.8ms（並列+SIMD含む） | 約4.9〜6.4ms |
| saxpy+ReLU（65536要素×2000回） | 約9.2ms（SIMD） | 約4.9〜7.1ms | 約6.4〜9.6ms |
| saxpy+ReLU（1048576要素×400回） | 約60ms（SIMD） | 約18〜34ms | 約20〜77ms |

`@parallel for` で依存なしを宣言するだけ。スレッド数は環境変数
`DRAGSTER_THREADS` > `@parallel(N)` > アフィニティCPU数。
スレッドプールは生成IRに内蔵で、追加リンクフラグは不要。
ジョブ公開はロックフリー（generation の release store +
寝ているワーカがいる時だけ broadcast）で、以前は小さい仕事で
起床コスト負けしていた saxpy 65536要素でも単スレッドSIMDより速い。
C++自前プール（スピン待ちなし）版は小さい仕事で極端に遅い
（saxpy 65536要素で約33〜40ms）ため、比較相手としては弱い。

## 実測選択（`tune.py run nn_simd`、段階1の実証）

`examples/nn_simd.dsr` の `dot_simd_pf` の prefetch距離つまみ
`@tune(prefetch=[1024, 256, 512, 2048, 4096])` を、候補ごとに
別プロセスでビルド・照合（152件）・実測（3回実行のbest）して選択。
対象CPU属性（target-cpu / target-features / prefer-vector-width=512）は
CPU情報から組み立ててIRに明示。環境はAVX-512ありのVM（4 vCPU）。

| prefetch距離 | dot dragster simd4+pf |
|---|---|
| 1024（既定） | 約4.42ms |
| 256 | 約4.54ms |
| 512 | 約4.70ms |
| 2048 | 約4.07ms |
| 4096 | 約3.63ms（選択） |

全候補が照合を通過し、選択候補は前提検査モード版でも照合通過。
距離が大きいほど速い単調な結果で、候補端が選ばれた
（このサイズではprefetch自体が効いておらず、遠くへ飛ばすほど
邪魔が減る、と読める。候補範囲の拡張は次回）。2回目の実行は
CPUキー一致でキャッシュから即返る。
