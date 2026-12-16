#!/bin/bash
#SBATCH -J lossB
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 04:00:00
#SBATCH -o logs/lossB_%j.out
#   cent : + 1.0 x MSE after double-centering each batch block (removes per-gene offsets = stripes)
source sweep_common.sh
OUT=results/loss_sweep
run cent_s0 --seed 0 --centered_mse_weight 1
run cent_s1 --seed 1 --centered_mse_weight 1
run nosa_s1 --seed 1 --attn_layers 0
