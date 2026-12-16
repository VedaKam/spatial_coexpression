#!/bin/bash
#SBATCH -J modclf_cv
#SBATCH -p GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH -t 30:00:00
#SBATCH -o logs/modclf_cv_%j.out
# Q1: which modules are predictable, with (nearly) every module tested.
# 7 folds over chunks 0-20: each fold's 3 chunks are the test set once.
# Uses ONE resolution setting; set WINDOWS/CHANNELS to the winner of the fixed-split run.
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings
module load AI/pytorch_23.02-1.13.1-py3
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())'):${PYTHONPATH:-}"
WINDOWS=${WINDOWS:-64}
CHANNELS=${CHANNELS:-1536}

python module_classifiers.py \
    --smoothie_csv DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv \
    --mode cv --n_total_chunks 21 --n_folds 7 \
    --windows $WINDOWS --channels $CHANNELS \
    --cache_dir results/module_clf_features \
    --out_dir results/module_classifiers_cv_P${WINDOWS}_C${CHANNELS}
