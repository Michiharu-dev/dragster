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
| ビット並列 (Myers/Hyyrö) | 約4.75ms |

## 構成

- `SPEC.md` — 仕様案
- `fastcode.py` — 最小コンパイラ（パーサー→LLVM IR生成）
- `lev.fc` / `lev2.fc` — Dragster形式の例
- `bench*.cpp` — ベンチマーク

目指せ、アセンブリ超え。
