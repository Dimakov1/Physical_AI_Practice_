#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
for run in baseline max_iters_500 box_target_strong qpos_strong gripper_strong; do
    args=()
    if [ "$run" = max_iters_500 ]; then args=(--max_iters 500); fi
    if [ "$run" = baseline ]; then
        export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=5
    else
        export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
    fi
    if [ ! -f "logs/$run/elapsed.txt" ]; then
        python3 -u train.py --native --device cpu --exp_name "$run" "${args[@]}"
    fi
done
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
python3 evaluate.py
python3 summarize.py
