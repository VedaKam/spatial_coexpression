#!/bin/bash
#SBATCH -J finalA
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 04:00:00
#SBATCH -o logs/finalA_%j.out
# Experiment A: seeds 2-3 of the no-self-attention model (seeds 0-1 are results/loss_sweep/nosa_s0, nosa_s1)
source sweep_common.sh
OUT=results/final
run nosa_s2 --seed 2 --attn_layers 0
run nosa_s3 --seed 3 --attn_layers 0
