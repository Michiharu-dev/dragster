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

## 構成

- `SPEC.md` — 仕様案
- `dragster.py` — コンパイラ（パーサー→LLVM IR生成。u64・ビット演算・
  キャリー付き加算 `addcarry`・if/for・2次元静的バッファ対応）
- `lev.dsr` — 前提宣言DP版 / `lev2.dsr` — ビット並列版
- `bench*.cpp` — ベンチマーク・照合テスト（`bench_dragster.cpp` が
  Dragster版 vs C++版の2044件照合＋ベンチ）

目指せ、アセンブリ超え。
