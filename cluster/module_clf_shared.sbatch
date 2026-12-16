#!/bin/bash
#SBATCH -J modclf_shared
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 06:00:00
#SBATCH -o logs/modclf_shared_%j.out
# Run from the project folder after `mkdir -p logs`.
# Q2: resolution comparison on the fixed split (train 0-16, early-stop 17, test 18-20).
#   windows 64 vs 256 positions per gene  x  channels 1536 (full) vs 512 (projected)
# SHARED model only: one model, one output per Smoothie module (output k = "both genes in module k?"),
# same pooling + LayerNorm + concat + MLP as the whiteboard design; only the last layer is per module.
# The first run pools every chunk once (reads all embeddings; the slow part) into
# results/module_clf_features (~4 GB for 64 windows, ~16 GB for 256); later runs reuse it.
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings
module load AI/pytorch_23.02-1.13.1-py3
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())'):${PYTHONPATH:-}"

python module_classifiers.py \
    --smoothie_csv DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv \
    --mode fixed --train_chunks 0-16 --val_chunk 17 --test_chunks 18-20 \
    --windows 64 256 --channels 1536 512 --model shared \
    --cache_dir results/module_clf_features \
    --out_dir results/module_classifiers_shared
