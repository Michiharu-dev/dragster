![Dragster](banner.jpg)

# Dragster

**The World's Fastest Programming Language**

極端な肉抜きをしたドラッグレース用プログラミング言語。

- AIが書き、テストで担保し、人間は読まない
- 全ての安全チェックを外す。ミスったらプロセスが落ちる
- 代わりに前提（範囲・noalias・fast-math等）を型と注釈で全部宣言し、LLVMに遠慮なく最適化させる
- 標準ライブラリは最速実装を初期装備する（例: ビット並列Levenshtein）

## ベンチマーク（抜粋）

| 処理 | C++版 | Dragster版 |
|---|---|---|
| Levenshtein距離（2000文字×20回、ビット並列） | 約4.61〜4.69ms | 約4.74〜4.83ms |
| dot積 f32（8192要素、明示SIMD vec<f32,16>×4acc） | 約3.45〜3.52ms | 約3.41〜3.47ms |
| dot積 f32 L1サイズ（2048要素、256bit自動ベクトル化 vs 明示512bit SIMD） | 約14.14〜14.40ms | 約7.57〜7.73ms |
| saxpy+ReLU（融合1パス、明示SIMD vs C++自動ベクトル化） | 約8.96〜9.11ms | 約9.12〜9.40ms |
| 行列ベクトル積+ReLU 2048×2048（並列4スレッド） | 約16.7〜17.8ms（単） | 約4.49〜4.85ms |
| int8第1層風（u8[1024]×i8[16][1024]、512bit VNNI） | 約338ns/call（256bit maddubs） | 約140ns/call |
| lower_bound（n=100000、分岐なしcmov型） | 約139〜149ns/query（std::lower_bound） | 約40ns/query |
| ソート（n=100000、LSD基数ソート） | 約10.2ms（std::sort） | 約0.53〜0.58ms |

2026-12-13測り直し、各5回実行のbest〜中央値。VMノイズあり。
浮動小数点系はC++側も別TUの外部関数呼び出しに揃えた値で、
前提を全部書いたC++とは同等（詳細とキャッシュサイズ別の
256bit vs 512bit比較は BENCH.md）。

詳細は [BENCH.md](BENCH.md) を参照。

## インストール

必要なもの:

- Python 3.10 以上（実行時の追加パッケージは無し）
- clang 18 以上（LLVM 18+。`.ll` から実行ファイルを作るのに使う）
- Windows では、リンクに Visual Studio Build Tools の「C++ によるデスクトップ開発」
  （MSVC のリンカーと Windows SDK）も必要

```sh
pip install dragster
```

インストールすると `dragster` コマンドが使える。

```sh
dragster -o hello hello.dsr
dragster -o eng main.cpp          # main.cpp の中で #include <lev.dsr>
dragster --tune -o app app.dsr    # @tune 候補を実測選択してからビルド
dragster in.dsr out.ll            # .ll だけ出す
```

`import "stdlib.dsrh";` は、同じ名前のファイルが手元に無ければ
パッケージに同梱の `stdlib.dsrh` を読むので、どのフォルダからでも使える。
正確さを捨てて速度を取る道具は `import "nitro.dsrh";`（`nitro_` 接頭辞）。
打ち消し合いが小さい計算にだけ使うこと。誤差の目安はヘッダ冒頭と
各関数のコメントに書いてある。
将棋エンジン用の部品（飛び駒の利き・指し手を並べる・NNUE の蓄積値と
第1層）は `import "shogi.dsrh";`（`shogi_` 接頭辞。計算は正確）。

リポジトリを直接使う場合は、`dragster` の代わりに `python3 dragster.py`
で同じように動く（下の例はこちらの書き方）。

### 公開（メンテナー向け）

`v0.3.0` のようなタグを push すると、GitHub Actions
（`.github/workflows/publish.yml`）が sdist と wheel を作って PyPI に
公開する。バージョンはタグから決まる（`v0.3.0` → `0.3.0`）。
API トークンは使わず Trusted Publishing で公開するので、最初に一度だけ
PyPI 側で公開元（オーナー `Michiharu-dev`、リポジトリ `dragster`、
ワークフロー `publish.yml`、環境 `pypi`）を登録しておく。

## 使い方（コンパイラドライバー）

`-o OUT FILE...` で実行ファイルまで作る。`.dsr` / `.cpp` / `.c` を
混ぜられる。

```sh
python3 dragster.py -o hello examples/hello.dsr
python3 dragster.py -o bench_fc examples/lev.dsr bench/bench_fc.cpp
python3 dragster.py --cxx=g++ -o bench_fc examples/lev.dsr bench/bench_fc.cpp
```

- C/C++ 側は `#include <lev.dsr>` と書ける（引用符の `"lev.dsr"` は
  エラーで止まる）。ドライバーが `lev.dsr` を
  探して変換し、`extern "C"` 宣言ヘッダーを作業用フォルダに
  `lev.dsr` の名前で書き出して `-I` で渡す（探索は include する
  ファイルの場所 > カレント > `-I` 指定 > 明示入力 `.dsr` の場所）。
  型対応は `int<lo..hi>`→`int`、`ptr<f32>`→`const float*`
  （`mut` で const が外れ、`noalias` は `__restrict__`）、
  要素型なし `ptr<...>`→`const char*` など。`vec`/`array` を境界に
  持つ関数は C 宣言できないのでヘッダーでは飛ばす
- 既定は clang/clang++ に `-O3 -march=native -flto` でまとめて渡す。
  `--cxx=g++` のような非 clang 指定では、`.ll` だけ clang `-c` で
  `.o` にし（LTO ビットコードは g++ が読めないため）、残りの
  コンパイルとリンクは指定コンパイラで行う
- Windows（MSVCターゲットの clang）では、`-flto` のリンクに lld が
  要るので `-fuse-ld=lld` を既定で付け（`-fuse-ld=` を自分で
  指定したらそちらが優先）、`-pthread` は付けない。`-o` に
  拡張子が無ければ `.exe` を付ける（`-o hello` → `hello.exe`）。
  `@parallel` は pthread 前提のため Windows ターゲットでは生成時に
  行番号付きエラーになる
- 生成する `.ll` の target triple は Linux 固定で書かない。ビルド用
  clang の実効 triple（`-print-effective-triple`、無ければ
  `-print-target-triple`）を書き、datalayout は書かずに clang に
  任せるので、`-Woverride-module` 警告は出ない。MSVC では版数付き
  triple（`x86_64-pc-windows-msvc19.33.0` 等）でないと警告が出る
  ため実効 triple を優先する。`--target-triple=XXX` で明示指定、
  `--target-triple=` で省略もできる。clang が見つからなければ
  triple も書かない
- `--tune`（値なし）は `@tune` 候補を実測選択してからビルドする。
  候補ごとの実行ファイルを繰り返し実行して既定候補と対で測り、
  有意に速い候補だけ採用する（tune.py の統計判定）。選択は
  CPUキー付きで `~/.cache/dragster/` に保存され、同じ入力・同じ
  CPU では再実測しない。実行の副作用も繰り返されるので、
  ベンチマーク的なプログラム向け。つまみ値の明示指定は従来通り
  `--tune name=value`
- `-I` / `-L` / `-l` / `-D` / `-std=` 等の未知の `-` オプションは
  コンパイラへ素通しする。`--check` / `--simd-bits=` /
  `--target-cpu=` 等もドライバーで使える
- clang が無い・18未満のときは、必要な版と対処を出したエラーで止まる
- `-o` 無しの `python3 dragster.py in.dsr out.ll` は従来通り
  `.ll` だけを出す

## 必要な clang の版

生成した `.ll` を読む clang は **LLVM 18 以上**（17以下は未対応で、
生成時にエラーになる）。対象版は既定で手元の `clang --version` から
自動判定するので、普通は指定しなくてよい。別のマシンの clang 向けに
生成する場合は `--llvm-version=N` で明示する
（例: `python3 dragster.py --llvm-version=18 in.dsr out.ll`）。

版で書き方が変わる属性は切り替えて出す。`captures(none)` は
LLVM 21 以降のみの書き方なので 20以下では旧名 `nocapture`、
引数・戻り値の `range(i32 lo, hi+1)` 属性は LLVM 19 以降のみなので
18では属性を出さず `llvm.assume` で範囲前提を渡す。clang が
見つからない環境では、対応する全ての版で読める 18 互換の IR を出す。

## 構成

- `SPEC.md` — 仕様案
- `DESIGN_TUNING.md` — 配布・コンパイル方式の設計（候補実測・そのPC専用
  ビルド・Pコア狙い撃ちの段階計画）
- `tune.py` — CPU情報取得（`tune.py cpu`）と `@tune` 候補の実測選択
  （`tune.py run nn_simd`。既定候補と交互に測り、対差の信頼区間で
  有意に速い候補だけを採用する統計判定。CPU別に
  `~/.cache/dragster/` へキャッシュ）
- `dragster.py` — コンパイラ（パーサー→LLVM IR生成。複数関数・前方参照・再帰、
  u64・ビット演算・キャリー付き加算 `addcarry`、f16/f32/f64・fast-math前提、
  GPUカーネル（`@kernel` / `@group` / `local_id` / `group_id` / `barrier`）、
  整数SIMD・int8積和 `maddubs`/`maddwd`/`vpdpbusd`（VNNIなし環境向け
  厳密フォールバック付き）・飽和変換 `clamp_*`、
  if/for・2次元静的バッファ対応）
- `examples/hello.dsr` — 単体動作の最小例（`extern fn` で C 関数宣言、
  文字列リテラル、`fn main`。`clang hello.ll -o hello` で単体実行）
- `examples/struct.dsr` — 構造体（値型）の最小例（定義・リテラル・
  フィールド読み書き・引数/戻り値の値コピー）
- `examples/soa.dsr` — 配置宣言 `soa<Struct, N>` の最小例（書き味は
  構造体配列のまま、格納だけフィールド別配列へ転置）
- `examples/lev.dsr` — 前提宣言DP版 / `examples/lev2.dsr` — ビット並列版
- `examples/nn.dsr` — 浮動小数点の例（dot積・行列ベクトル積・ReLU・saxpy・clamp）
- `examples/nn_simd.dsr` — 明示的SIMD版（vec型・fma・水平リダクション。
  prefetch距離は `@tune(prefetch=[0, 128, 256, 512, 1024])` 候補
  （0は「なし」）。ベクトル幅×足し込み本数は組で探索）
- `examples/nn_int8.dsr` — int8積和の第1層風カーネル（合成データ。
  maddubs/VNNI 256/512bit比較、整数完全一致照合）
- `examples/parallel.dsr` — `@parallel for` 並列版（行列ベクトル積・saxpy）
- `examples/gpu_saxpy.dsr` — GPUカーネル最小例（AMD gfx1201 / NVIDIA sm_90）
- `examples/gpu_saxpy_hip.cpp` — HSACOをHIPから読み込んでCPUの答えと比べる確認用
- `examples/gpu_gate.dsr` — BoardMix gate のGPU版（f16積和版とf32蓄積版）
- `examples/gpu_gate_hip.cpp` — HIP C++版gateとの誤差・実行時間の比較用
- `stdlib.dsrh` — 標準ライブラリ（ヘッダ。`import "stdlib.dsrh";` で
  読み込む。SIMD線形探索、分岐なしlower_bound、Eytzinger配置、
  固定ソートネットワーク、LSD基数ソート、イントロソート。
  おまけにスターリンソート）
- `examples/stdlib_import.dsr` — import の使用例（標準ライブラリを
  読み込んでソート+探索）。`examples/stdlib_search_sort.dsr` は
  照合・ベンチ用の import シム
- `nitro.dsrh` — ニトロライブラリ（ヘッダ。正確さを捨てた近似dot・近似exp/log・
  近似sigmoid/tanh/silu・サンプリング探索/集計/分位数・粗いヒストグラム/ソート・近似距離。`nitro_` 接頭辞で、使う場所が
  一目で分かる。打ち消し合いが小さい計算専用）
- `examples/nitro_import.dsr` — import の使用例（ニトロ）
- `shogi.dsrh` — 将棋ライブラリ（ヘッダ。81マスのビットボード、pext 表の
  飛車・角・香の利き、bmask + vcompress で指し手を一気に並べる一覧、
  NNUE の蓄積値の差分更新・全計算、第1層の密・疎の VNNI 積和。
  `shogi_` 接頭辞。照合は `test_shogi.py`、測定は `bench/shogi_*.dsr`）
- `examples/shogi_import.dsr` — import の使用例（将棋）
- `bench/bench*.cpp` — ベンチマーク・照合テスト（`bench/bench_dragster.cpp` が
  Dragster版 vs C++版の2044件照合＋ベンチ、`bench/bench_nn.cpp` が浮動小数点の
  102件照合（許容誤差付き）＋ベンチ、`bench/bench_simd.cpp` がSIMD版の
  176件照合＋C++/従来版/intrinsics比較ベンチ、`bench/bench_nn_int8.cpp` が
  int8積和の1600件完全一致照合＋ベンチ、`bench/bench_parallel.cpp` が
  並列版の61件照合＋単スレッド/C++自前プール/OpenMP比較ベンチ。
  OpenMPとの比較はプロセスを分けて計測する。
  `bench/bench_stdlib.cpp` がサーチ/ソートの12085件完全一致照合＋ベンチ、
  `bench/bench_acc.cpp` が `@acc` アキュムレータ分割・`@multiple` 回数前提・
  ロード結合・水平演算シャッフルの照合＋ベンチ、
  `bench/bench_premise.cpp` + `bench/bench_premise_kernels.cpp` が
  「同じ前提を書いたC++」との比較とキャッシュサイズ別dot
  （256bit自動ベクトル化 vs 明示512bit SIMD）。C++カーネルは
  別TUに置き、Dragster側と外部関数呼び出しの条件を揃える）
- `test_dragster.py` — 回帰テスト（`@parallel` の書き込み検出、
  `static` の thread_local 化、前提検査モード、fork後の並列実行）
- `test_control.py` — while / break / continue と短絡評価の `&&` / `||`
  （通常版と前提検査版の実行時照合、注釈との組み合わせのエラー）
- `test_gpu.py` — GPUカーネル（@kernel / @group / addrspace(1) / f16）の
  IRと gfx1201 / sm_90 命令生成の照合
- `test_parallel_host.py` — `@parallel(host)` の分割照合（parts=1・2・3・7・
  回数超え、端数の配り方、エラー系）とプール sleep
  （`--export-pool-sleep`／組み込み参照、2モジュールリンク、起床照合）
- `test_bits.py` — ビット演算の組み込み（popcnt / ctlz / cttz / bswap /
  bitrev / pext / pdep / bmaskN）のIR・引数個数エラーと実行時照合
  （BMI2・GFNIなしフォールバック、VNNIのLTOリンク含む）
- 前提検査モード: `python3 dragster.py --check in.dsr out.ll` で
  前提を実行時チェックに変えたデバッグ版IRを生成できる（詳細は SPEC.md）
- 対象CPU明示: `--target-cpu` / `--target-features` /
  `--prefer-vector-width` でIRに関数属性を付ける（既定は付けない）

- 注意: `clamp` が組み込みになり、同じ名前の関数は作れなくなった
  （NaNを通す浮動小数点clamp。従来の自前 `clamp` は改名すること）

目指せ、アセンブリ超え。
