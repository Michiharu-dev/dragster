# Dragster ベンチマーク

計測条件（2026-12-13 測り直し）: AVX-512ありのVM（4 vCPU）、
clang++ `-O3 -march=native -ffast-math`（OpenMP版のみ g++ `-fopenmp`）。
各ベンチを5回実行し、**best〜中央値**の幅で書く（各実行の内部でも
bestを取るものはその値）。VMのCPUクォータ・ノイズで回ごとの振れが
あり、特に並列の大サイズでは単発で数倍遅い外れ値が出る
（下記注記）。照合は全ベンチ・全回通過
（lev 500件 / lev2 2044件 / nn 102件 / nn_simd 176件 / parallel 61件 /
 nn_int8 1600件完全一致）。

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

## ベンチマーク（int8積和・第1層風、`examples/nn_int8.dsr`）

合成データのみ。入力 u8[1024] × 重み i8[16][1024] + bias -> i32[16]。
maddubs版の前提範囲は入力0..127 / 重み-127..127（ペア積和がi16に収まり
飽和が起きない範囲）。VNNI版は u8/i8 全範囲でも照合済み。
照合は整数完全一致（1600件、許容誤差なし）。50000回×9試行の best。

| 実装 | 時間 |
|---|---|
| スカラー C++ | 約681〜687ns/call |
| 256bit maddubs + maddwd | 約337〜341ns/call |
| 512bit maddubs + maddwd | 約155〜175ns/call |
| 256bit VNNI (vpdpbusd) | 約310〜313ns/call |
| 512bit VNNI (vpdpbusd) | 約139〜148ns/call |
| 512bit VNNI フォールバック（汎用IR） | 約1360〜1379ns/call |

512bit VNNI は 256bit maddubs の約2.3倍。フォールバックは
VNNIなし環境でも完全一致する代わりに約10倍遅い
（`--target-features` に VNNI が無ければ自動で切り替わる）。
生成命令は `vpdpbusd %zmm` / `vpmaddubsw %ymm` 等を objdump で確認済み。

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
| saxpy+ReLU（1048576要素×400回） | 約59.4〜61.4ms（SIMD） | 約18.0〜23.2ms（+SIMD約18.0〜21.7ms） | 約18.2〜19.2ms |

注記: saxpy 1048576要素では、このVM（CPUクォータあり）で
Dragster並列・OpenMPとも単発で70〜100ms台の外れ値が出ることがある
（best-of-7でも残る。表は複数回実行のbestの範囲で、中央値は
クォータのスロットリングで大きく崩れるため載せない）。
以前ここに書いていたOpenMP上限「77ms」はこの外れ値であり、
通常値ではないため削除した。

大きいsaxpyでOpenMPに負けるという指摘を受けて調べた結果
（2026-12-13、プロセス分離・各3回以上）: この環境では
Dragster並列+SIMD 約18.0〜21.7ms / OpenMP 約18.2〜19.2ms で
ほぼ互角（差はノイズ範囲）。分割はOpenMPの schedule(static) と
同じ静的等分で、チャンク境界も64バイト境界に合う。
変種を試した結果: ノンテンポラルストアは一貫して悪化
（best約29ms〜。yを毎回読み直すワークロードのため）、
vec<f32,8>版は優位なし、first-touchを並列初期化にしても
一貫した差なし、小さいチャンク（4096要素）は大幅悪化、
スピン待機を0にすると起床コストで悪化。構造的な欠陥は
見つからず、環境差（libomp/libgomp、CPUクォータ、コア配置）が
主因と見られる。前回（行列ベクトル積512: Dragster約2.2〜3.2ms /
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

## ベンチマーク（同じ前提を書いたC++との比較、`bench_premise.cpp`）

既存ベンチのC++側は `__restrict__` 程度しか前提を書いていないため、
Dragsterと同じ前提（`__builtin_assume_aligned(p,64)` / `__restrict__` /
`ASSUME(n%64==0)` 等の範囲・倍数前提 / ループpragma（clang loop
vectorize+interleave、gcc ivdep）/ `-ffast-math` / `hot`）を書いた
C++版を用意して比べた。

**訂正（2026-12-13検証）**: 以前ここに書いていた「dot/matvecで
Dragsterが前提C++より約1割速い」は計測条件の差だった。
`bench_premise.cpp` のC++関数が `static` で計測ループにインライン
展開される一方、Dragster側は外部関数呼び出しで、インライン展開
されたC++側が約1割遅く見えていた。条件を揃えると差は消える。
以下はその検証結果（この環境: AMD EPYC 9D25、g++ 13.3.0、
clang++ 23.1.8。別TU・noinline・プロセス分離・各7試行bestを
5回実行の範囲）。

| 処理 | 前提C++ (g++) | 前提C++ (clang) | Dragster | Dragster SIMD512 |
|---|---|---|---|---|
| dot積 f32（8192要素×5000回） | 約2.85〜3.14ms | 約3.34〜3.39ms | 約3.33〜3.35ms | 約3.35〜3.37ms |
| 行列ベクトル積+ReLU（512×512×200回） | 約3.18〜3.45ms | 約3.01〜3.37ms | 約2.95〜3.52ms | — |

objdump要約（dotの主ループ）:

- g++前提C++: `zmm` 1本の足し込み、`vmulps`+`vaddps`（FMAなし）、
  16要素/反復。形は一番弱いが、この環境（EPYC）では一番速い。
  以前の「g++版dot約2.75ms」は表の取り違えではなくこの環境では
  再現する（別環境・Xeonでは一番遅いという報告もあり、CPUと
  コンパイラ版で勝敗が変わる）。
- clang前提C++: `zmm` 4本の足し込み、`vfmadd231ps`、64要素/反復。
- Dragster dot: clang前提C++と主ループの機械語が同一
  （zmm×4acc、vfmadd231ps、64要素/反復）。速度も同等。
- Dragster dot_simd（vec<f32,16>×4acc、512bit明示SIMD）: この環境
  では自動ベクトル化版と同等。Intel系では自動ベクトル化が
  prefer-vector-width=256で止まるため、512bit明示SIMDが勝ち筋に
  なる（別環境でdot_simd最速の報告あり）。この環境での最速は
  vec<f32,8>×4acc版（約3.12ms、上記SIMDセクション）。

結論: 「前提を書いたC++より速い」は現時点では言えない。
前提宣言の価値は、書かないと落ちる速度を落とさないことと、
明示SIMD・並列・実測選択と組み合わせたときに出る。
`bench_premise.cpp` の単スレッドC++関数は noinline 化し、
純粋関数のループ不変ホイスティング防止バリアも入れたが、
同一TU内ではコード配置の影響でまだ約1割遅く見えることがある。
厳密な比較は別TUで測ること。

並列（4スレッド、プロセス分離。Dragsterはclang IR、前提OpenMPは
g++ `-fopenmp` = libgomp のためバックエンド差を含む）:

| 処理 | Dragster並列 | 前提C++ + OpenMP |
|---|---|---|
| 行列ベクトル積+ReLU（512×512×500回） | 約1.89〜3.14ms | 約2.88〜4.26ms |
| saxpy+ReLU（1048576要素×400回） | 約18.0〜19.1ms（+SIMD） | 約18.9〜41.9ms |


## 実測選択（`tune.py run nn_simd`、統計判定）

`examples/nn_simd.dsr` の `dot_tuned` のつまみ
`@tune(simd_bits=[512, 256], acc=[4, 8], prefetch=[0, 128, 256, 512, 1024])`。
ベクトル幅と足し込み本数は組で探索する（512bit×4本 / 256bit×8本 の
対だけ。対象登録簿の `paired_knobs`）。prefetch の「なし」は候補 `0`
として明示し、対象配列より大きい距離は候補に入れない
（`knob_limits` で1024までに制限）。データサイズは候補ではなく
計測条件として `--data-size` で指定する（既定8192要素。
キャッシュキーにも含める）。

選択は統計判定で行う: 既定候補と各候補を交互に（順序も入れ替えて）
別プロセスで繰り返し測り、対差（候補-既定）の平均の信頼区間
（t区間、Bonferroni補正）が0をまたがず、平均改善率が1%以上
のときだけ採用する。判定が付いた候補は打ち切る（逐次判定、
最小6ラウンド・最大15ラウンド）。毎ラウンド判定すると誤採用率が
名目水準を超えるため、判定回数でalphaを割る alpha spending
（Bonferroni型）で補正する。

2026-12-13の実測（データサイズ8192要素、全候補照合176件通過、
選択候補は前提検査モード版でも照合通過）:

| 候補 | 対差の平均 | 信頼区間 | 判定 |
|---|---|---|---|
| 512bit×4本・prefetchなし（既定） | —（平均約3.45ms） | — | 既定 |
| 512bit×4本・prefetch 128〜1024 | 約+0.69〜+1.19ms | 全て正 | 棄却（約20〜34%遅い） |
| 256bit×8本・prefetchなし | 約-0.04ms | [-0.25, +0.16] | 保留のまま不採用（平均約1.3%速いが有意でない） |
| 256bit×8本・prefetch 128〜1024 | 約+0.93〜+1.13ms | 全て正 | 棄却 |

8192要素はキャッシュに乗り続けるため prefetch は効く余地がなく、
入れるほど遅くなった。「なし」を明示候補にしたことで、既定
（512bit×4本・prefetchなし）が正しく残った。256bit×8本は
平均ではわずかに速いが15ラウンド測っても信頼区間が0をまたぐため
採用しない（速いふりをしない）。2回目の実行はCPUキーと
データサイズ一致でキャッシュから即返る。
