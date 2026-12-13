#!/bin/sh
set -e
python3 dragster.py lev.fc lev.ll
clang++ -O3 -march=native bench_fc.cpp lev.ll -o bench_dragster
./bench_dragster
