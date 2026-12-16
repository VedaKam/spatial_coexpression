#!/bin/bash
#SBATCH -J modcoexpr
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 10:00:00
#SBATCH -o logs/modcoexpr_%j.out
# Run from the project folder after `mkdir -p logs`.
# Module-informed co-expression model on the cached pooled features (64 windows x 512 channels).
# Train chunks 0-16, checkpoint chosen on chunk 17 x 17 (zero-shot), test once on 18-20.
#   full_s0, full_s1, full_s2   module head + co-expression head (ListNet), 3 seeds
#   nomodule_s0                 ablation: no module head (does module supervision help?)
#   nolistwise_s0               ablation: no ranking term (does the listwise loss help?)
#   pearson_s0                  per-anchor Pearson instead of ListNet
#   p256_s0                     256 windows (finer positional detail)
#   c1536_s0                    all 1536 channels
# Then a head-to-head with the cross-attention baseline on identical test pairs.
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings
module load AI/pytorch_23.02-1.13.1-py3
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())'):${PYTHONPATH:-}"

SMOOTHIE=DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv
OUT=results/module_coexpr
COMMON="--smoothie_csv $SMOOTHIE --windows 64 --channels 512 --cache_dir results/module_clf_features"

run () {   # name, extra args
    if [ -f "$OUT/$1/test_evaluation/summary.json" ]; then echo "== $1 already done, skipping"; return; fi
    echo "== $1 =="
    python train_module_coexpr.py $COMMON --out_dir $OUT/$1 "${@:2}"
}
run full_s0       --seed 0
run full_s1       --seed 1
run full_s2       --seed 2
run nomodule_s0   --seed 0 --module_weight 0
run nolistwise_s0 --seed 0 --listwise none
run pearson_s0    --seed 0 --listwise pearson
run p256_s0       --seed 0 --windows 256
run c1536_s0      --seed 0 --channels 1536

echo "=== head-to-head on test pairs (chunks 18-20) ==="
python compare_runs.py --smoothie_csv $SMOOTHIE \
    --runs crossattn_baseline=models/pearson_loss_baseline/test_evaluation \
           full_s0=$OUT/full_s0/test_evaluation full_s1=$OUT/full_s1/test_evaluation full_s2=$OUT/full_s2/test_evaluation \
           nomodule_s0=$OUT/nomodule_s0/test_evaluation nolistwise_s0=$OUT/nolistwise_s0/test_evaluation pearson_s0=$OUT/pearson_s0/test_evaluation \
           p256_s0=$OUT/p256_s0/test_evaluation c1536_s0=$OUT/c1536_s0/test_evaluation \
           module_similarity_s0=$OUT/full_s0/test_evaluation_module_similarity \
    | tee $OUT/comparison.txt
