#!/bin/bash
#SBATCH -J sweepB
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 07:00:00
#SBATCH -o logs/sweepB_%j.out
# One change at a time vs the reference (attn_base), 2 seeds each. Runs in parallel with sweep_a.sbatch.
source sweep_common.sh
run drop_s0  --seed 0 --dropout 0.3 --weight_decay 0.05   # fix 4a: stronger regularisation
run drop_s1  --seed 1 --dropout 0.3 --weight_decay 0.05
run shift_s0 --seed 0 --shift_aug 2                       # fix 4b: shift augmentation (+/- 2 windows)
run shift_s1 --seed 1 --shift_aug 2
run l4_s0    --seed 0 --attn_layers 4                     # fix 5a: 4 attention blocks instead of 2
run l4_s1    --seed 1 --attn_layers 4
run d384_s0  --seed 0 --attn_dim 384                      # fix 5b: width 384 instead of 256
run d384_s1  --seed 1 --attn_dim 384
