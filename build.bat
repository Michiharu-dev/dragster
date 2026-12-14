@echo off
rem Dragster build (Windows, needs Python + LLVM clang in PATH)
python dragster.py examples/lev.dsr lev.ll
clang++ -O3 -march=native bench/bench_fc.cpp lev.ll -o bench_dragster.exe
bench_dragster.exe
