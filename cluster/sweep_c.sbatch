#!/bin/bash
#SBATCH -J sweepC
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 03:00:00
#SBATCH -o logs/sweepC_%j.out
# (1) Resolution trend for the ATTENTION model: 64 windows vs the reference's 256 (both cached).
#     Only if 256 clearly beats 64 on validation is it worth building 512-window features.
# (2) Two more seeds of the reference, and a 5-seed ensemble vs the 3-seed ensemble.
source sweep_common.sh
run attn64_s0 --seed 0 --windows 64      # same as reference except 64 windows (later flag overrides 256)
run attn64_s1 --seed 1 --windows 64
run ref_s3    --seed 3
run ref_s4    --seed 4

if [ ! -f $OUT/ens_ref_5seeds/test_evaluation/summary.json ]; then
  python ensemble_eval.py --out $OUT/ens_ref_5seeds/test_evaluation \
      --runs $REF/attn_base_s0/test_evaluation $REF/attn_base_s1/test_evaluation \
             $OUT/ref_s2/test_evaluation $OUT/ref_s3/test_evaluation $OUT/ref_s4/test_evaluation
fi

echo "=== comparison === $(date)"
python compare_runs.py --smoothie_csv $SMOOTHIE --runs \
    crossattn_baseline=models/pearson_loss_baseline/test_evaluation \
    ref_s0=$REF/attn_base_s0/test_evaluation ref_s1=$REF/attn_base_s1/test_evaluation \
    ref_s2=$OUT/ref_s2/test_evaluation ref_s3=$OUT/ref_s3/test_evaluation ref_s4=$OUT/ref_s4/test_evaluation \
    attn64_s0=$OUT/attn64_s0/test_evaluation attn64_s1=$OUT/attn64_s1/test_evaluation \
    ens_ref_3seeds=$OUT/ens_ref_3seeds/test_evaluation ens_ref_5seeds=$OUT/ens_ref_5seeds/test_evaluation \
    | tee $OUT/comparison_c.txt
