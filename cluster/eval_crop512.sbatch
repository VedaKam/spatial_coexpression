#!/bin/bash
#SBATCH -J eval_crop512
#SBATCH -p GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH -t 03:00:00
#SBATCH -o logs/eval_crop512_%j.out
# Submit with a dependency on the training job (see instructions), or after it finishes.
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings

module load AI/pytorch_23.02-1.13.1-py3
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())'):${PYTHONPATH:-}"

DATA=/ocean/projects/bio260067p/shared/data_chunks
SMOOTHIE=/ocean/projects/bio260067p/kamaraju/borzoi_embeddings/DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv

# Test-set evaluation (the checkpoint carries center_crop, so cropping is automatic)
python evaluate_test_set.py \
    --train_script train_pair_model_crop.py \
    --model_path models/crop512/model_best.pt \
    --data_path "$DATA" \
    --gene_names_dir "$DATA/chunk_gene_mappings" \
    --agg_method mean \
    --output_dir models/crop512/test_evaluation

# Head-to-head with the current best run on the same test pairs
python compare_runs.py --smoothie_csv "$SMOOTHIE" \
    --runs baseline=models/pearson_loss_baseline/test_evaluation \
           crop512=models/crop512/test_evaluation

# Per-module breakdown
python evaluate_by_module_size.py \
    --predictions models/crop512/test_evaluation/predictions.npz \
    --smoothie_csv "$SMOOTHIE" --train_chunks 0-16 \
    --out_dir results/module_size_eval_crop512 | tail -25
