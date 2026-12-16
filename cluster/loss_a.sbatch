#!/bin/bash
#SBATCH -J lossA
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 04:00:00
#SBATCH -o logs/lossA_%j.out
# Reference setup + ONE change each (seeds 0,1 match the reference attn_base_s0/s1):
#   topk : + 0.3 x MSE on each gene's 5 strongest true partners  (within-module / strongest-pair strength)
#   nosa : no self-attention blocks (--attn_layers 0)              (is the gain from self-attention?)
source sweep_common.sh
OUT=results/loss_sweep
run topk_s0 --seed 0 --topk_mse_weight 0.3 --topk_k 5
run topk_s1 --seed 1 --topk_mse_weight 0.3 --topk_k 5
run nosa_s0 --seed 0 --attn_layers 0
