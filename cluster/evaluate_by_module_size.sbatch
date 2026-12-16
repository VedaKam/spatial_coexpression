#!/bin/bash
#SBATCH -J modsize_eval
#SBATCH -p GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH -t 01:00:00
#SBATCH -o logs/modsize_eval_%j.out

# CPU-only: reads an existing predictions.npz, no model or GPU needed.
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings
mkdir -p logs

module load AI/pytorch_23.02-1.13.1-py3
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())'):${PYTHONPATH:-}"
python -c "import numpy, pandas, sklearn, matplotlib" || { echo "missing package"; exit 1; }

# >>> EDIT these two paths <<<
PRED=models/pearson_loss_baseline/test_evaluation/predictions.npz
SMOOTHIE=/ocean/projects/bio260067p/kamaraju/borzoi_embeddings/DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv

# Step 1 prints the npz keys/shapes so you can confirm the loader picked the right arrays.
python evaluate_by_module_size.py --predictions "$PRED" --inspect

python evaluate_by_module_size.py \
    --predictions "$PRED" \
    --smoothie_csv "$SMOOTHIE" \
    --train_chunks 0-16 \
    --space r \
    --out_dir results/module_size_eval_pearson05
