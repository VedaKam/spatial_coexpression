#!/bin/bash
#SBATCH -J modclf_cvsh
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 04:00:00
#SBATCH -o logs/modclf_cvsh_%j.out
# Run from the project folder after `mkdir -p logs`.
# Q1 with full module coverage: SHARED model (one output per Smoothie module), 7-fold
# cross-validation over chunks 0-20. Each fold holds out 3 chunks for testing and 1 chunk for
# early stopping, trains a fresh model on the rest, and scores only its held-out genes, so every
# gene is tested once by a model that never saw it. Module scores are combined across folds.
# Setting 64 windows x 512 channels: all four resolution settings tied on the fixed split, and
# this is the cheapest. Reuses the pooled features cached by the fixed-split run.
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings
module load AI/pytorch_23.02-1.13.1-py3
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())'):${PYTHONPATH:-}"

python module_classifiers.py \
    --smoothie_csv DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv \
    --mode cv --n_total_chunks 21 --n_folds 7 \
    --model shared --windows 64 --channels 512 \
    --cache_dir results/module_clf_features \
    --out_dir results/module_classifiers_cv_shared
