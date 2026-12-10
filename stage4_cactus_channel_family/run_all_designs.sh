#!/bin/bash
# Flat control + the three cactus-family designs, two at a time on 2 CPU cores (run from this folder).
mkdir -p runs
(python3 run_channel_design.py flat runs 6000 1; python3 run_channel_design.py B runs 6000 1) > runs/q1.out 2>&1 &
(python3 run_channel_design.py A runs 6000 1; python3 run_channel_design.py C runs 6000 1) > runs/q2.out 2>&1 &
wait
python3 compare_channel_designs.py runs
