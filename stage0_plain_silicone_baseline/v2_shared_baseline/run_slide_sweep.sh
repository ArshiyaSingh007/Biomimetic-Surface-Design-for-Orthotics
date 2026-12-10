#!/bin/bash
# Slide sweep towards full sliding (one batch of the original runs; run from this folder).
# usage of the solver: slide_sweep_to_full_slip.py <seed> <slide_mm> <adam_steps>
mkdir -p sweep && cd sweep
TAG=_ft python3 ../slide_sweep_to_full_slip.py 0 1 1500 > log_1_s0.txt 2>&1 &
TAG=_ft python3 ../slide_sweep_to_full_slip.py 1 1 1500 > log_1_s1.txt 2>&1 &
wait
python3 ../slide_sweep_to_full_slip.py 0 0.5 1500 > log_0.5.txt 2>&1 &
INIT=slide_5_long2_s0.pt python3 ../slide_sweep_to_full_slip.py 0 4 1500 > log_4.txt 2>&1 &
wait
