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
- clang 18 以上（LLVM 18+。`.ll` から実行ファイルを作るのに使う。
  17以下では生成時に必要な版を示したエラーで止まる）
- Windows では、リンクに Visual Studio Build Tools の「C++ によるデスクトップ開発」
  （MSVC のリンカーと Windows SDK）も必要

```sh
pip install dragster
```

インストールすると `dragster` コマンドが使える。リポジトリを直接使う場合は、
`dragster` の代わりに `python3 dragster.py` で同じように動く。

## 使い方

```sh
dragster -o hello examples/hello.dsr   # 実行ファイルまで作る
dragster -o eng main.cpp               # main.cpp の中で #include <lev.dsr>
dragster --tune -o app app.dsr         # @tune 候補を実測選択してからビルド
dragster --check -o app_check app.dsr  # 前提を実行時チェックに変えた検査版
dragster in.dsr out.ll                 # .ll だけ出す
dragster --help                        # オプション一覧
```

`.dsr` / `.cpp` / `.c` を混ぜて渡せる。ドライバーの規則（`#include <x.dsr>` の
探索、生成ヘッダーの型対応、Windows、target triple）は
[SPEC.md](SPEC.md) 14節、対象 LLVM 版と CPU は15節。

同梱ライブラリは `import "stdlib.dsrh";` のように読み込む。手元に同じ名前の
ファイルが無ければパッケージ同梱のものを読むので、どのフォルダからでも使える。

- `stdlib.dsrh` — サーチ・ソートの最速実装（計算は正確）
- `nitro.dsrh` — 正確さを捨てて速度を取る近似（`nitro_` 接頭辞。
  打ち消し合いが小さい計算にだけ使う）
- `shogi.dsrh` — 将棋エンジン用の部品（`shogi_` 接頭辞。計算は正確）

関数一覧は [LIBRARY.md](LIBRARY.md)。

注意: `clamp` は組み込み（NaN を通す浮動小数点 clamp）なので、同じ名前の
関数は作れない。従来の自前 `clamp` は改名すること。

## 文書

| 文書 | 中身 |
|---|---|
| [SPEC.md](SPEC.md) | 言語仕様の正本（型・式・制御構文・注釈・組み込み関数・並列・GPU・`--check`・ドライバー） |
| [GUIDE.md](GUIDE.md) | 書き方指南（前提の書き方、高速化注釈の作り方、照合テスト、勝てる場面・負ける場面、チェックリスト） |
| [LIBRARY.md](LIBRARY.md) | 同梱ライブラリ（stdlib / nitro / shogi）の関数一覧と前提 |
| [BENCH.md](BENCH.md) | ベンチマークの実測記録 |
| [DESIGN_TUNING.md](DESIGN_TUNING.md) | 配布・コンパイル方式の設計（候補実測・そのPC専用ビルド・Pコア狙い撃ちの段階計画） |
| [GOLDEN_FORMAT.md](GOLDEN_FORMAT.md) | 整数完全一致照合のデータ形式（JSON Lines） |

## リポジトリの構成

- `dragster.py` — コンパイラ本体とドライバー（パーサー → LLVM IR 生成 →
  clang でリンク）。wheel では `dragster` パッケージになる
- `tune.py` — CPU情報取得（`tune.py cpu`）と `@tune` 候補の実測選択
  （`tune.py run nn_simd`。統計判定、CPU別に `~/.cache/dragster/` へキャッシュ）
- `stdlib.dsrh` / `nitro.dsrh` / `shogi.dsrh` — 同梱ライブラリ（ヘッダ）
- `examples/` — 例
  - 入門: `hello.dsr`（extern / 文字列 / main）、`struct.dsr`（構造体）、
    `soa.dsr`（`soa<Struct, N>`）、`filter.dsr`（vcompress）、
    `expand.dsr`（vexpand）
  - import の例: `stdlib_import.dsr`、`nitro_import.dsr`、`shogi_import.dsr`
    （`stdlib_search_sort.dsr` は照合・ベンチ用の import シム）
  - Levenshtein: `lev.dsr`（前提宣言DP）、`lev2.dsr`（ビット並列）
  - 浮動小数点・SIMD: `nn.dsr`（dot・行列ベクトル積・ReLU・saxpy・clamp）、
    `nn_simd.dsr`（明示 SIMD と `@tune` 候補）、`parallel.dsr`（`@parallel`）
  - int8: `nn_int8.dsr`（maddubs / VNNI）、`nn_int8_const.dsr`（`const` と
    詰め物前提）、`nn_nnue.dsr`（NNUE 第1層〜出力層、重みはポインタ渡しのみ）
  - GPU: `gpu_saxpy.dsr`、`gpu_wmma.dsr`、`gpu_gate.dsr` / `gpu_gate_packed.dsr`
    と、HIP から読んで照合する `gpu_saxpy_hip.cpp` / `gpu_gate_hip.cpp`
- `bench/` — 照合とベンチマークのハーネス（C++ 側の参照実装と比べてから測る。
  `bench_dragster.cpp` / `bench_fc.cpp`（Levenshtein）、`bench_nn.cpp`、
  `bench_simd.cpp`、`bench_nn_int8*.cpp`、`bench_parallel.cpp`、
  `bench_stdlib.cpp`、`bench_acc.*`、`bench_if.*`、`bench_premise*.cpp`、
  `shogi_*.dsr` + `bench_shogi_*.cpp` など。結果は BENCH.md）
- `golden_check.py` — 整数完全一致照合の基盤（形式は GOLDEN_FORMAT.md）。
  `golden_local_check.py` はローカル専用データでの照合
- `build.sh` — Levenshtein の照合・ベンチを1本ビルドして走らせる例

## テスト

各テストはリポジトリ直下で `python3 <ファイル名>` と実行する
（clang 18 以上が要る。実行時照合は AVX-512 等が無い環境では一部を飛ばす）。

- `test_dragster.py` — 回帰テスト全般（型・前提・`--check`・`@parallel`・
  ドライバー・import など）
- `test_control.py` — while / break / continue と短絡評価の `&&` / `||`
- `test_syntax.py` — 16進・2進の整数リテラルとエラーの行番号
- `test_bits.py` — ビット演算の組み込み（popcnt / ctlz / cttz / bswap /
  bitrev / pext / pdep / bmaskN）と VNNI の LTO リンク
- `test_parallel_host.py` — `@parallel(host)` の分割とプール sleep
- `test_gpu.py` — GPU カーネル（gfx1201 / sm_90 の命令生成）
- `test_nitro.py` — `nitro.dsrh` の照合
- `test_shogi.py` — `shogi.dsrh` の参照実装との完全一致照合

## 公開（メンテナー向け）

`v0.5.0` のようなタグを push すると、GitHub Actions
（`.github/workflows/publish.yml`）が sdist と wheel を作って PyPI に
公開する。バージョンはタグから決まる（`v0.5.0` → `0.5.0`）。
API トークンは使わず Trusted Publishing で公開するので、最初に一度だけ
PyPI 側で公開元（オーナー `Michiharu-dev`、リポジトリ `dragster`、
ワークフロー `publish.yml`、環境 `pypi`）を登録しておく。

目指せ、アセンブリ超え。
