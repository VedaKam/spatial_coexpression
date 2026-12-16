#!/bin/bash
#SBATCH -J finalB
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 04:00:00
#SBATCH -o logs/finalB_%j.out
# Experiment A: seed 4 of the no-self-attention model.
# Experiment B: no-self-attention model + module head with fully class-balanced cross-entropy
#               (weight 1/size; previous module-head runs used 1/sqrt(size)), weight 0.2, seeds 0-1.
source sweep_common.sh
OUT=results/final
run nosa_s4   --seed 4 --attn_layers 0
run modbal_s0 --seed 0 --attn_layers 0 --module_weight 0.2 --aux cls --cls_balance_power 1
run modbal_s1 --seed 1 --attn_layers 0 --module_weight 0.2 --aux cls --cls_balance_power 1
