#!/bin/bash
#SBATCH -J modkme
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 06:00:00
#SBATCH -o logs/modkme_%j.out
# Run from the project folder after `mkdir -p logs`.
# Does soft module membership (kME) as an auxiliary target improve co-expression prediction?
# All runs use the strongest pooled settings: 64 windows x 1536 channels, per-anchor Pearson,
# checkpoint selected on zero-shot (17 x 17) Pearson r. Test once on chunks 18-20.
#   base_s0, base_s1        no auxiliary target (reference)
#   kme_s0, kme_s1          + kME regression head, weight 0.05, auxiliary only
#   kme_w02_s0              + kME at weight 0.2 (in case 0.05 is too weak)
# kME targets are computed once from the TRAINING correlation tensors (cached in the features folder).
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings
module load AI/pytorch_23.02-1.13.1-py3
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())'):${PYTHONPATH:-}"

SMOOTHIE=DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv
OUT=results/module_coexpr_kme
COMMON="--smoothie_csv $SMOOTHIE --windows 64 --channels 1536 --listwise pearson --select_metric pearson \
        --cache_dir results/module_clf_features"

run () {   # name, extra args
    if [ -f "$OUT/$1/test_evaluation/summary.json" ]; then echo "== $1 already done, skipping"; return; fi
    echo "== $1 == $(date)"
    python train_module_coexpr.py $COMMON --out_dir $OUT/$1 "${@:2}"
}
run base_s0     --seed 0 --module_weight 0
run kme_s0      --seed 0 --aux kme --module_weight 0.05
run base_s1     --seed 1 --module_weight 0
run kme_s1      --seed 1 --aux kme --module_weight 0.05
run kme_w02_s0  --seed 0 --aux kme --module_weight 0.2

echo "=== head-to-head on test pairs (chunks 18-20) === $(date)"
python compare_runs.py --smoothie_csv $SMOOTHIE \
    --runs crossattn_baseline=models/pearson_loss_baseline/test_evaluation \
           base_s0=$OUT/base_s0/test_evaluation base_s1=$OUT/base_s1/test_evaluation \
           kme_s0=$OUT/kme_s0/test_evaluation kme_s1=$OUT/kme_s1/test_evaluation \
           kme_w02_s0=$OUT/kme_w02_s0/test_evaluation \
    | tee $OUT/comparison.txt
grep -E "^== |model:" logs/modkme_${SLURM_JOB_ID}.out | grep -B1 "model:" | tee $OUT/topk.txt
