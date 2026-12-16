#!/bin/bash
#SBATCH -J modattn
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 08:00:00
#SBATCH -o logs/modattn_%j.out
# Run from the project folder after `mkdir -p logs`. Can run at the same time as module_coexpr_kme.sbatch.
# Does a self-attention encoder over finer pooled windows close the gap to the cross-attention model?
# All runs: 256 windows x 1536 channels (cached), per-anchor Pearson, checkpoint on zero-shot Pearson r.
#   attn_base_s0, attn_base_s1   self-attention encoder (2 blocks over 256 windows + attention pooling)
#   attn_kme_s0, attn_kme_s1     + kME auxiliary head (weight 0.05)
#   mlp_p256_base_s0             MLP encoder on the SAME 256-window input: attention vs MLP, input held fixed
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings
module load AI/pytorch_23.02-1.13.1-py3
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())'):${PYTHONPATH:-}"

SMOOTHIE=DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv
OUT=results/module_coexpr_attn
COMMON="--smoothie_csv $SMOOTHIE --windows 256 --channels 1536 --listwise pearson --select_metric pearson \
        --cache_dir results/module_clf_features"

run () {   # name, extra args
    if [ -f "$OUT/$1/test_evaluation/summary.json" ]; then echo "== $1 already done, skipping"; return; fi
    echo "== $1 == $(date)"
    python train_module_coexpr.py $COMMON --out_dir $OUT/$1 "${@:2}"
}
run attn_base_s0      --seed 0 --encoder attn --module_weight 0
run attn_base_s1      --seed 1 --encoder attn --module_weight 0
run mlp_p256_base_s0  --seed 0 --encoder mlp  --module_weight 0
run attn_kme_s0       --seed 0 --encoder attn --aux kme --module_weight 0.05
run attn_kme_s1       --seed 1 --encoder attn --aux kme --module_weight 0.05

echo "=== head-to-head on test pairs (chunks 18-20) === $(date)"
python compare_runs.py --smoothie_csv $SMOOTHIE \
    --runs crossattn_baseline=models/pearson_loss_baseline/test_evaluation \
           attn_base_s0=$OUT/attn_base_s0/test_evaluation attn_base_s1=$OUT/attn_base_s1/test_evaluation \
           mlp_p256_base_s0=$OUT/mlp_p256_base_s0/test_evaluation \
           attn_kme_s0=$OUT/attn_kme_s0/test_evaluation attn_kme_s1=$OUT/attn_kme_s1/test_evaluation \
    | tee $OUT/comparison.txt
grep -E "^== |model:" logs/modattn_${SLURM_JOB_ID}.out | grep -B1 "model:" | tee $OUT/topk.txt
