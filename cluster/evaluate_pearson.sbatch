#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -t 08:00:00
#SBATCH --gpus=h100-80:1
#SBATCH --mail-type=ALL
#SBATCH -J eval_pearson
#SBATCH -o /ocean/projects/bio260067p/kamaraju/borzoi_embeddings/eval-pearson-%j.out

set -euo pipefail
set -x

PROJECT=/ocean/projects/bio260067p/kamaraju/borzoi_embeddings
DATA=/ocean/projects/bio260067p/shared/data_chunks
MODEL_DIR=${PROJECT}/models/pearson_loss_baseline

cd "$PROJECT"
module load AI/pytorch_23.02-1.13.1-py3
which python

# Make the same user-installed packages visible as in the training job.
python_user_site=$(python -c 'import site; print(site.getusersitepackages())')
export PYTHONPATH="${python_user_site}${PYTHONPATH:+:${PYTHONPATH}}"
python -c "import torch, h5py, tqdm, matplotlib, pandas, scipy; print('PyTorch', torch.__version__, '| evaluation imports OK')"

test -f "${PROJECT}/evaluate_test_set.py"
test -f "${PROJECT}/train_pair_model_pearson.py"
test -f "${MODEL_DIR}/model_best.pt"

python "${PROJECT}/evaluate_test_set.py" \
  --train_script "${PROJECT}/train_pair_model_pearson.py" \
  --model_path "${MODEL_DIR}/model_best.pt" \
  --data_path "$DATA" \
  --output_dir "${MODEL_DIR}/test_evaluation" \
  --test_chunks 18 19 20 \
  --n_train_chunks 18 \
  --batch_size 80 \
  --agg_method mean \
  --seed 0
