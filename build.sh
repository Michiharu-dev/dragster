#!/bin/sh
set -e
python3 dragster.py examples/lev.dsr lev.ll
clang++ -O3 -march=native bench/bench_fc.cpp lev.ll -o bench_dragster
./bench_dragster
