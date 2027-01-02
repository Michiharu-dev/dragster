# Dragster 同梱ライブラリ

Dragster には `.dsrh` ヘッダとして3つのライブラリが同梱されている。
どれも `import "名前.dsrh";` で読み込む（`import` の規則は
[SPEC.md](SPEC.md) の「import」）。読み込み側と同じ名前のファイルが
手元に無ければ、パッケージに同梱のヘッダを読むので、
`pip install dragster` の後はどのフォルダからでも使える。

| ヘッダ | 中身 | 接頭辞 | 計算 |
|---|---|---|---|
| `stdlib.dsrh` | i32 キーのサーチ・ソートの最速実装 | なし | 正確 |
| `nitro.dsrh` | 正確さを捨てて速度を取る近似・サンプリング | `nitro_` | 近似 |
| `shogi.dsrh` | 将棋エンジン（αβ + NNUE）の重い処理の部品 | `shogi_` / `Shogi` / `SHOGI_` | 正確 |

どこに置くかの線引き（パーツ分け）は [GUIDE.md](GUIDE.md) 1節。
形が汎用なものは標準ライブラリ、形が用途固有なものは用途別
パッケージ（`shogi.dsrh`）、正確さを捨てるものはニトロに置く。
名前空間は無いので、ヘッダの関数名は読み込み側と同じ名前空間に入る
（同名定義はエラー）。3つは同時に import できる。

## 標準ライブラリ（stdlib.dsrh）

汎用性を捨てた専用の最速実装を初期装備する。前提宣言（整列済み・
詰め物・サイズ決め打ち・`align=64`・`noalias`）を活用し、チェックは
全く無い。実測で `std::sort` / `std::lower_bound` に勝ったものだけを
看板にしている（数字は [BENCH.md](BENCH.md)）。

```dragster
import "stdlib.dsrh";

fn sort_and_find(a: ptr<i32, noalias, nonnull, align=64, mut>,
                 n: int<0..131072>, key: i32) -> i32 {
    introsort_i32(a, n)
    return lower_bound_i32(a, n, key)
}
```

実例は `examples/stdlib_import.dsr`（`examples/stdlib_search_sort.dsr` は
照合・ベンチ用の import シム）。照合・ベンチは `bench/bench_stdlib.cpp`
（12085件完全一致）。

以下、`a` などの配列引数は特記なき限り
`ptr<i32, noalias, nonnull, align=64>`（書き込むものは `mut` 付き）。

### 探索

| 関数 | 引数 | 戻り値 | 前提・注意 |
|---|---|---|---|
| `find_linear` | `a`, `n: int<0..1048576>`, `key` | 最初の一致位置、なければ -1 | スカラー版 |
| `find_linear_simd` | 同上 | 同上 | `vec<i32,16>` 比較 + `vmask` + `cttz`。n は16の倍数（端数は詰め物で埋め、詰め物には key と一致しない値を入れる） |
| `find_linear_simd4` | 同上 | 同上 | 4ブロック同時（依存チェーンを切る）。n は64の倍数 |
| `lower_bound_i32` | `a`（整列済み）, `n: int<0..131072>`, `key` | key 以上で最初の位置（0..n） | 分岐なし（cmov 型）、固定17反復 |
| `build_eytzinger` | `src`（整列済み）, `dst`（`mut`）, `n: int<0..131072>` | void | `src[0..n)` を `dst[1..n]` の Eytzinger 配置へ。`dst[0]` は未使用 |
| `lower_bound_eytzinger` | `a`（Eytzinger 配置）, `n: int<0..131071>`, `key` | 整列順での位置（0..n） | n+1 が2の冪 |
| `lower_bound_eytzinger_pf` | 同上 | 同上 | 子孫プリフェッチ版。実測では遅く、既定では使わない |

`build_eytzinger_rec` は `build_eytzinger` の内部用。

### ソート

| 関数 | 引数 | 前提・注意 |
|---|---|---|
| `sort16_network` / `sort32_network` / `sort64_network` | `a`（16/32/64要素確保済み） | 固定ソートネットワーク（Batcher odd-even mergesort、分岐なし min/max のみ）。16要素版が看板 |
| `insertion_sort_i32` | `a`（`align` 前提なし）, `n: int<0..1048576>` | 小サイズ・ほぼ整列済み向け |
| `radix_sort_i32` | `a`, `tmp`（n要素）, `cnt`（256要素）, `n: int<0..1048576>` | LSD 基数ソート 8bit×4パス。符号ビット反転で符号付き順序に写す。結果は `a` に戻る |
| `radix_sort16_i32` | `a`, `tmp`（n要素）, `cnt`（65536要素）, `n` | 16bit×2パス。`cnt` のゼロ初期化が重いので大サイズ専用 |
| `introsort_i32` | `a`, `n: int<0..1048576>` | median-of-3・Lomuto 分割・深さ上限でヒープソート・小サイズは挿入ソート |

`radix_pass8` / `radix_pass16` / `sift_down` / `heap_sort_range` /
`introsort_rec` は内部用（直接呼んでもよい）。

### バイト列

以下、`h` / `needle` は `ptr<u8, noalias, nonnull>`。

| 関数 | 引数 | 戻り値 | 前提・注意 |
|---|---|---|---|
| `find_bytes` | `h`, `n: int<0..16777216>`, `needle`, `m: int<0..64>` | 最初の一致位置、なければ -1（`m == 0` なら 0） | 部分文字列探索（memmem 相当）。`h` の末尾の後ろに読み取り可能な詰め物64バイトが前提。先頭・末尾バイトの一致マスクを AND して候補だけ照合する。文字種が少なく周期的な入力では候補が増えて遅くなる |
| `count_utf8_chars` | `h`, `n: int<0..16777216>` | 文字数 | 継続バイト（`10xxxxxx`）でないバイトを数える。妥当性検査はしない。詰め物は要らない |

### おまけ: スターリンソート

イースターエッグとして**スターリンソート** `stalin_sort_i32(a, n) -> i32` が
入っている。順序を乱す要素を除去し、残りを昇順にする O(N) ソート。
配列長が変わるので、戻り値の残存者数までだけ使うこと。

```dragster
fn stalin_sort_i32(a: ptr<i32, noalias, nonnull, align=64, mut>,
                   n: int<0..1048576>) -> i32 {
    if n == 0 {
        return 0
    }
    w = 1
    for i in 1..n {
        if a[i] >= a[w - 1] {
            a[w] = a[i]
            w = w + 1
        }
        // else: 除去される
    }
    return w
}
```

```dragster
n2 = stalin_sort_i32(a, n)
// a[0..n2] が昇順。残りは除去済み
for i in 0..n2 {
    // 使う
}
```

照合は「出力が昇順であること」のみ確認する。要素が減るのは仕様。
本番のソートには使わないこと。速いが、データが減る。

## ニトロライブラリ（nitro.dsrh）

正確さを捨てて速度を取る道具は、標準ライブラリとは分けて
`nitro.dsrh` に置く。使う側は `import "nitro.dsrh";` と書き、
関数はすべて `nitro_` 接頭辞なので、近似を使っている場所が
一目で分かる。標準の汎用性は保ったまま、必要な場所だけ
身を切れる形。

作法は「誤差◯%まで」ではなく「打ち消し合いが小さい計算にだけ
使う」こと。同符号dotのサンプリング近似は、正確版もSIMDで書いた
同条件実測（n=65536、EPYC、clang++ 23 -O3 -march=native -flto）で
4.57us → 2.61us の約1.76倍速・相対誤差約0.24%（帯域律速で
捨てた分ほど速くならない）だが、符号付きmatvecやNN層に
同じことをすると
相対RMS誤差が約100%級になって壊れる。だから matvec / NN層の
サンプリング版は置いていない。

- `nitro_dot_half_f32` / `nitro_dot_quarter_f32` — 近似dot
  （半分 / 1/4だけ計算して倍率を掛ける。同符号前提）
- `nitro_sum_half_f32` / `nitro_mean_half_f32` — 近似和・平均
- `nitro_find_sampled_i32` — 4個に1個だけ見る探索（発見率約25%）
- `nitro_count_positive_sampled_i32` / `nitro_max_sampled_i32` —
  サンプリング集計（最大値は真値以下）
- `nitro_sort_coarse_i32` — 最上位バイトだけの粗いソート
  （n=100000で 0.159ms。stdlib radix16 0.534ms 比約3.35倍、
  std::sort 10.14ms 比約64倍、ペア一致率99.62%）
- `nitro_sort_stalin_i32` — スターリンソート（nitro_ 名義）
- `nitro_exp_f32` / `nitro_log_f32` — 近似exp/log（多項式。
  誤差約1e-3。速さが出るのは配列版 `nitro_exp_array_f32` /
  `nitro_log_array_f32` で、実測 n=100000 で
  std::exp 0.321ms → 0.013ms の約25倍 /
  std::log 0.322ms → 0.019ms の約17倍）
- `nitro_sigmoid_array_f32` / `nitro_tanh_array_f32` /
  `nitro_silu_array_f32` — 近似sigmoid/tanh/silu（配列版。
  近似expに除算を1回足したもので、実測 n=100000・
  x=-10..10 一様で正確版 0.328ms → 0.017ms の約20倍 /
  0.340ms → 0.018ms の約19倍 / 0.343ms → 0.016ms の約21倍、
  最大絶対誤差は約1.9e-4 / 約3.9e-4 / 約1.8e-4 で
  fp16丸め以下。前提は sigmoid/silu が各要素 -80..80、
  tanh が -40..40。学習に使う場合は勾配を近似多項式の
  自動微分でなく公式（sigmoid は s*(1-s)、silu は
  s + x*s*(1-s)）で作ること）
- `nitro_histogram_sampled_i32` — 最上位バイト256バケットの
  粗いヒストグラム（4個に1個だけ数えて4倍）
- `nitro_quantile_sampled_i32` — サンプリング分位数
  （4個に1個を正確に並べて位置を取る。並べるのは内部用の
  `nitro_qsort_i32`。最悪計算量は保証しない）
- `nitro_dist2_half_f32` — 近似二乗距離（半分だけ計算。
  各項が非負で打ち消し合いがない。n=8192実測で正確版SIMD
  0.664us → 0.518us の約1.28倍、帯域律速で得は小さい）

誤差の目安は各関数のコメントに書いてある。いずれも入力分布依存で
保証ではないので、使う前に自分のデータで誤差を測ること。
実例は `examples/nitro_import.dsr`、照合は `test_nitro.py`。

## 将棋ライブラリ（shogi.dsrh）

将棋エンジン（αβ + NNUE）にしか使わない形の部品は、標準ライブラリとは
分けて `shogi.dsrh` に置く（パーツ分けの2問目「形や意味が用途固有か」）。
使う側は `import "shogi.dsrh";` と書き、関数・構造体・定数はすべて
`shogi_` / `Shogi` / `SHOGI_` 接頭辞。ニトロと違い計算は正確で、整数は
参照実装と完全一致で照合している。汎用のビット演算（`popcnt` / `ctlz` /
`bswap` / `bitrev` / `pext` / `pdep` / `bmaskN`）は本体の組み込みで、
このヘッダはそれを組み合わせた用途別の部品。

盤はマス番号 `sq = 9 × y + x`（行が9マスずつ並ぶ形）、ビットボードは
`ShogiBB{lo, hi}`（lo がマス 0..63、hi がマス 64..80）。

- `shogi_bb_set` / `shogi_bb_test` / `shogi_popcount` / `shogi_lsb` /
  `shogi_msb` — ビットボードの基本（`shogi_lsb` は空なら 128、
  `shogi_msb` は空なら -1）。`shogi_slide` は表を作るとき用の
  1方向の利き（探索中に呼ぶものではない）
- `shogi_init_lines(lm, tab)` — 縦・横・斜め2本の pext 表を作る（起動時に1回、
  256KB。`tab` は `ShogiBB` を `SHOGI_LINE_TABLE` 個、`lm` は `ShogiLine` を
  4 × 81 個）。`shogi_rook_attacks` / `shogi_bishop_attacks` /
  `shogi_lance_attacks` / `shogi_line_attacks` が表を引く
  （飛車+角で 4.0 ns。同じ表を C++ の _pext_u64 で引く版と互角）。
  線の向きは `shogi_line_dx` / `shogi_line_dy`
- `shogi_list16` / `shogi_list32` — ビットボードの立っているマスを
  「tag | マス」の一覧として詰めて書く（`bmask` + `vcompress`。
  手数によらずほぼ一定で、45手で pop_lsb ループの約3.7倍）。
  番号表は `shogi_init_iota16` / `shogi_init_iota32` で作る
- `shogi_acc_update` / `shogi_acc_refresh` — NNUE 蓄積値（int16）の差分更新・
  全計算。幅は実行時（32 の倍数）でも定数版と同じ速さだった
- `shogi_transpose4` / `shogi_clamp_acc` / `shogi_nnz_chunks` /
  `shogi_affine16_dense` / `shogi_affine16_sparse` / `shogi_act16` —
  出力16個の第1層。重みを「入力4つ × 出力全部」に転置し、入力4バイトを
  全レーンに配って VNNI 1回で16出力ぶん積和する（横方向の和が要らない）。
  疎版は 0 でない入力のかたまりだけを `vcompress` で拾う。
  512x2-16-32 の順伝播全体で、重みを並べ替えない従来の VNNI 版（約 230 ns）に対し
  密 145 ns・疎 77〜114 ns（0 のかたまり 85〜50%）。第2層から先は形が
  ネットごとに違うので置かない（`bench/shogi_fwd.dsr` に例がある）

引数の形と前提は各関数のコメントに書いてある。使う CPU 機能はヘッダ冒頭に
書いた（pext/pdep は BMI2、一覧は AVX-512 VBMI2/F、第1層は VNNI。無い環境では
フォールバックで同じ結果）。実例は `examples/shogi_import.dsr`、照合は
`test_shogi.py`、測定は `bench/shogi_*.dsr`（数字は [BENCH.md](BENCH.md)）。
