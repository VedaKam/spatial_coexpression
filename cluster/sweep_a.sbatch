#!/bin/bash
#SBATCH -J sweepA
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 06:00:00
#SBATCH -o logs/sweepA_%j.out
# One change at a time vs the reference (attn_base), 2 seeds each. Runs in parallel with sweep_b.sbatch.
source sweep_common.sh
run ref_s2   --seed 2                                   # 3rd seed of the reference (spread + ensemble)
run gp_s0    --seed 0 --global_pearson_weight 0.05      # fix 2: batch Pearson over all pairs
run gp_s1    --seed 1 --global_pearson_weight 0.05
run bal_s0   --seed 0 --balance_targets 1               # fix 3: balance true-r bins in the MSE
run bal_s1   --seed 1 --balance_targets 1
run trk_s0   --seed 0 --track_heads 1                   # fix 6: separate head per track
run trk_s1   --seed 1 --track_heads 1
# fix 1: ensemble of the reference's 3 seeds
if [ ! -f $OUT/ens_ref_3seeds/test_evaluation/summary.json ]; then
  python ensemble_eval.py --out $OUT/ens_ref_3seeds/test_evaluation \
      --runs $REF/attn_base_s0/test_evaluation $REF/attn_base_s1/test_evaluation $OUT/ref_s2/test_evaluation
fi
