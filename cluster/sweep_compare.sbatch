#!/bin/bash
#SBATCH -J sweepCmp
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 01:00:00
#SBATCH -o logs/sweepCmp_%j.out
# Submit with --dependency=afterany:<sweepA>:<sweepB>. Builds one table: val_r (decide on this) + test metrics.
source sweep_common.sh
R=""
add () { [ -f "$2/summary.json" ] && R="$R $1=$2" || echo "missing: $1"; }
add crossattn_baseline models/pearson_loss_baseline/test_evaluation
add ref_s0 $REF/attn_base_s0/test_evaluation
add ref_s1 $REF/attn_base_s1/test_evaluation
add kme_s0 $REF/attn_kme_s0/test_evaluation
add kme_s1 $REF/attn_kme_s1/test_evaluation
for n in ref_s2 ens_ref_3seeds gp_s0 gp_s1 bal_s0 bal_s1 trk_s0 trk_s1 drop_s0 drop_s1 shift_s0 shift_s1 l4_s0 l4_s1 d384_s0 d384_s1; do
  add $n $OUT/$n/test_evaluation
done
python compare_runs.py --smoothie_csv $SMOOTHIE --runs $R | tee $OUT/comparison.txt
