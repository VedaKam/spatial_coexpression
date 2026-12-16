#!/bin/bash
#SBATCH -J evalbio
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 02:00:00
#SBATCH -o logs/evalbio_%j.out
# Robustness + biological evaluation of the 5-seed attention ensemble (no training; no test-set tuning).
source sweep_common.sh
SW=results/module_coexpr_sweep
EV=results/eval_bio
BASE=models/pearson_loss_baseline
mkdir -p $EV

echo "== 1. model checks (reproduction, shuffled genes, window shuffle, uniform pooling, attention) == $(date)"
python model_checks.py --out $EV/checks --mlp_run $REF/mlp_p256_base_s0 \
    --runs $REF/attn_base_s0 $REF/attn_base_s1 $SW/ref_s2 $SW/ref_s3 $SW/ref_s4

echo "== 2. calibration, fitted on validation chunk 17 only == $(date)"
python calibrate.py --val_npz $EV/checks/val_predictions_ensemble.npz \
    --test_dir $SW/ens_ref_5seeds/test_evaluation --out $EV/ens5_cal/test_evaluation
RUNS="baseline=$BASE/test_evaluation"
if [ -f $BASE/zeroshot_val_best/predictions.npz ]; then
  python calibrate.py --val_npz $BASE/zeroshot_val_best/predictions.npz \
      --test_dir $BASE/test_evaluation --out $EV/baseline_cal/test_evaluation
  RUNS="$RUNS baseline_cal=$EV/baseline_cal/test_evaluation"
else
  echo "   (no baseline validation predictions found -> skipping baseline calibration)"
fi
BEST=$(python -c "import json;print(json.load(open('$EV/checks/checks_summary.json'))['best_single_dir'])")
echo "   best single model by validation: $BEST"

echo "== 3. biological / structural evaluation + paired bootstrap == $(date)"
python bio_eval.py --smoothie_csv $SMOOTHIE --out_dir $EV/bio --n_boot 100 --export_partners ens5 \
    --runs $RUNS single=$BEST/test_evaluation ens5=$SW/ens_ref_5seeds/test_evaluation \
           ens5_cal=$EV/ens5_cal/test_evaluation \
    --compare ens5:baseline single:baseline ens5:single

echo "== 4. heatmaps == $(date)"
python plot_heatmaps.py --smoothie_csv $SMOOTHIE --out $EV/heatmaps.png \
    --runs baseline=$BASE/test_evaluation single=$BEST/test_evaluation \
           ens5=$SW/ens_ref_5seeds/test_evaluation ens5_cal=$EV/ens5_cal/test_evaluation
echo "== done == $(date)"
