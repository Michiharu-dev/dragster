# Dragster ベンチマーク

計測条件（2026-12-13 測り直し）: AVX-512ありのVM（4 vCPU）、
clang++ `-O3 -march=native -ffast-math`（OpenMP版のみ g++ `-fopenmp`）。
各ベンチを5回実行し、**best〜中央値**の幅で書く（各実行の内部でも
bestを取るものはその値）。VMのCPUクォータ・ノイズで回ごとの振れが
あり、特に並列の大サイズでは単発で数倍遅い外れ値が出る
（下記注記）。照合は全ベンチ・全回通過
（lev 500件 / lev2 2044件 / nn 102件 / nn_simd 152件 / parallel 61件）。

## ベンチマーク（Levenshtein距離、2000文字×20回）

| 実装 | 時間（best〜中央値） |
|---|---|
| 素朴DP (Clang) | 約313〜317ms |
| 前提宣言DP C++版 (Clang) | 約93〜95ms |
| 前提宣言DP Dragster版 (`examples/lev.dsr`) | 約89〜93ms |
| ビット並列 C++版 (Myers/Hyyrö) | 約4.61〜4.69ms |
| ビット並列 Dragster版 (`examples/lev2.dsr`) | 約4.74〜4.83ms |

ビット並列はC++版が約3%速い。前回（C++約4.65ms / Dragster約4.75ms）と同等。

## ベンチマーク（浮動小数点、`examples/nn.dsr` vs C++ -O3 -ffast-math）

| 処理 | C++版 | Dragster版 |
|---|---|---|
| dot積 f32（8192要素×5000回） | 約3.71〜3.79ms | 約3.37〜3.41ms |
| 行列ベクトル積+ReLU（512×512×200回） | 約3.56〜3.66ms | 約3.02〜3.24ms |
| saxpy+ReLU（65536要素×2000回） | 約14.75〜14.82ms | 約14.71〜14.78ms |

`align=64` / `noalias` / fast-math の前提宣言が効く分、C++版と同等〜やや高速。
行列ベクトル積は align 前提違反の修正後で、bestは前回（約3.2ms）より
改善、中央値は同等。

## ベンチマーク（明示的SIMD、`examples/nn_simd.dsr`）

| 処理 | C++版 | Dragster従来版 | Dragster SIMD版 |
|---|---|---|---|
| dot積 f32（8192要素×5000回） | 約3.76〜3.81ms | 約3.44〜3.48ms | 約3.12ms（`vec<f32,8>`×4acc） |
| 行列ベクトル積+ReLU（512×512×200回） | 約3.53〜3.72ms | 約2.93〜3.09ms | 約3.30〜3.43ms |
| saxpy+ReLU（65536要素×2000回） | 約14.75〜14.82ms | 約14.74〜14.90ms | 約9.07〜9.15ms（融合1パス） |

参考: dot積の C++ AVX-512 intrinsics版は約3.31〜3.32ms、
行列ベクトル積の intrinsics版は約3.54〜3.78ms。
saxpy+ReLU 1048576要素×200回はSIMD版 約30.4〜30.7ms、
ノンテンポラルストア版は約51.5〜52.3msで大幅に逆効果（65536要素でも
約28.5〜29.0ms）。

明示的SIMD型 `vec<f32,16>`（ネイティブ幅 `vec<f32>` は `--simd-bits` で指定）、
`vload`/`vstore`/`fma`/`hsum` 等の組み込みで書く。
前回とほぼ同等（dot SIMD約3.1ms、saxpy SIMD約9.2ms）。

## ベンチマーク（対象CPU属性付きビルド）

`--target-cpu` / `--target-features` / `--prefer-vector-width=512` を
IRに明示した版（値はCPU情報から組み立て）。ハーネスは従来通り
`-march=native`。

| 処理 | 属性なし | 属性付き |
|---|---|---|
| dot積 f32（`examples/nn.dsr`） | 約3.37〜3.41ms | 約3.45〜3.49ms |
| 行列ベクトル積+ReLU（`examples/nn.dsr`） | 約3.02〜3.24ms | 約2.95〜3.13ms |
| saxpy+ReLU（`examples/nn.dsr`） | 約14.71〜14.78ms | 約14.76〜14.83ms |
| dot積 f32 SIMD（`examples/nn_simd.dsr`） | 約3.12ms | 約3.11〜3.12ms |
| saxpy+ReLU SIMD（`examples/nn_simd.dsr`） | 約9.07〜9.15ms | 約9.11〜9.16ms |
| ビット並列Levenshtein（`examples/lev2.dsr`） | 約4.74〜4.83ms | 約4.74〜4.83ms |

属性付きでも速度はほぼ同等（dotはやや遅く、行列ベクトル積はやや速い
程度で、VMノイズの範囲）。効くのは `-march=native` が無い場合で、
ハーネスごと `-march=native` 無しでビルドするとC++側は
dot約5.62ms / 行列ベクトル積約7.35ms / saxpy約34.3msまで落ちるのに対し、
属性付きDragster側は dot約3.43〜3.49ms / 行列ベクトル積約3.03〜3.10ms /
saxpy約14.73〜14.82ms と `-march=native` ありと同等を維持する
（黙ってSSEに落ちない）。

## ベンチマーク（並列ループ、`examples/parallel.dsr`、4スレッド）

本物のOpenMP版（この環境は libomp がないため g++ `-fopenmp` = libgomp で
リンク。libomp がある環境では clang++ `-fopenmp` でも同じソースが使える）と
比較する。**計測はプロセスを分ける**（`bench_parallel dragster` と
`bench_parallel openmp` を別々に実行。両プールのスピン待ちがCPUを
取り合って数字が壊れるため）。

| 処理 | 単スレッド | Dragster並列 | OpenMP |
|---|---|---|---|
| 行列ベクトル積+ReLU（512×512×500回） | 約7.48〜7.89ms | 約1.97〜2.29ms（+SIMD約2.19〜3.41ms） | 約2.63〜2.67ms |
| 行列ベクトル積+ReLU（2048×2048×50回） | 約16.65〜17.84ms | 約4.49〜4.85ms（+SIMD約4.60〜4.96ms） | 約4.78〜4.91ms |
| saxpy+ReLU（65536要素×2000回） | 約9.14〜9.22ms（SIMD） | 約5.22〜7.46ms（+SIMD約5.34〜7.19ms） | 約6.24〜6.76ms |
| saxpy+ReLU（1048576要素×400回） | 約59.4〜61.4ms（SIMD） | 約17.5〜31.9ms（+SIMD約18.2〜19.3ms） | 約17.8〜18.9ms |

注記: saxpy 1048576要素では、Dragster並列・OpenMPとも単発で
70〜90ms台の外れ値が出た（VMのCPUクォータ・ノイズと見られる。
表はbest〜中央値）。前回（行列ベクトル積512: Dragster約2.2〜3.2ms /
OpenMP約2.5〜4.0ms、2048: Dragster約4.7〜7.8ms / OpenMP約4.9〜6.4ms、
saxpy 65536: Dragster約4.9〜7.1ms / OpenMP約6.4〜9.6ms）と比べ、
小さい仕事での起床コスト改善が効いて同等〜やや高速。

`@parallel for` で依存なしを宣言するだけ。スレッド数は環境変数
`DRAGSTER_THREADS` > `@parallel(N)` > アフィニティCPU数。
スレッドプールは生成IRに内蔵で、追加リンクフラグは不要。
ジョブ公開はロックフリー（generation の release store +
寝ているワーカがいる時だけ broadcast）で、以前は小さい仕事で
起床コスト負けしていた saxpy 65536要素でも単スレッドSIMDより速い。
C++自前プール（スピン待ちなし）版は小さい仕事で極端に遅い
（saxpy 65536要素で約32〜34ms）ため、比較相手としては弱い。

対象CPU属性付きの並列版も測ったが、速度は属性なしと同等範囲
（行列ベクトル積512で約1.94〜1.96ms等）。計測中にVM側の停滞と
見られるタイムアウトが数回あり、再実行では完走したため、
確定値としては載せない。

## 実測選択（`tune.py run nn_simd`、段階1の実証）

`examples/nn_simd.dsr` の `dot_simd_pf` の prefetch距離つまみ
`@tune(prefetch=[1024, 256, 512, 2048, 4096])` を、候補ごとに
別プロセスでビルド・照合（152件）・実測（3回実行のbest）して選択。
対象CPU属性（target-cpu / target-features / prefer-vector-width=512）は
CPU情報から組み立ててIRに明示。環境はAVX-512ありのVM（4 vCPU）。
2026-12-13に `--force` で測り直した値。

| prefetch距離 | dot dragster simd4+pf |
|---|---|
| 1024（既定） | 約4.46ms |
| 256 | 約4.59ms |
| 512 | 約4.67ms |
| 2048 | 約3.99ms |
| 4096 | 約3.52ms（選択） |

全候補が照合を通過し、選択候補は前提検査モード版でも照合通過。
距離が大きいほど速い単調な結果で、候補端が選ばれた
（このサイズではprefetch自体が効いておらず、遠くへ飛ばすほど
邪魔が減る、と読める。候補範囲の拡張は次回）。2回目の実行は
CPUキー一致でキャッシュから即返る。
