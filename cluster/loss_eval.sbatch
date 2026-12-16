#!/bin/bash
#SBATCH -J lossEval
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 01:30:00
#SBATCH -o logs/lossEval_%j.out
source sweep_common.sh
OUT=results/loss_sweep
R="ref_s0=$REF/attn_base_s0/test_evaluation ref_s1=$REF/attn_base_s1/test_evaluation"
for n in topk_s0 topk_s1 cent_s0 cent_s1 nosa_s0 nosa_s1; do
  [ -f $OUT/$n/test_evaluation/summary.json ] && R="$R $n=$OUT/$n/test_evaluation"
done
echo "== comparison (val_r decides the keep rule) =="
python compare_runs.py --smoothie_csv $SMOOTHIE --runs $R | tee $OUT/comparison.txt
echo "== biological evaluation =="
python bio_eval.py --smoothie_csv $SMOOTHIE --out_dir $OUT/bio --n_boot 100 --runs $R \
    --compare topk_s0:ref_s0 topk_s1:ref_s1 cent_s0:ref_s0 cent_s1:ref_s1 nosa_s0:ref_s0 nosa_s1:ref_s1
python plot_heatmaps.py --smoothie_csv $SMOOTHIE --out $OUT/heatmaps.png \
    --runs ref_s0=$REF/attn_base_s0/test_evaluation topk_s0=$OUT/topk_s0/test_evaluation \
           cent_s0=$OUT/cent_s0/test_evaluation nosa_s0=$OUT/nosa_s0/test_evaluation
