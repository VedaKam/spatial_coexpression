#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -t 08:00:00
#SBATCH --gpus=h100-80:1
#SBATCH --mail-type=ALL
#SBATCH -o /ocean/projects/bio260067p/kamaraju/borzoi_embeddings/pearson-baseline-%j.out

set -euo pipefail
set -x

cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings

module load AI/pytorch_23.02-1.13.1-py3
which python
python_user_site=$(python -c 'import site; print(site.getusersitepackages())')
export PYTHONPATH="${python_user_site}${PYTHONPATH:+:${PYTHONPATH}}"
python -c "import torch, h5py, tqdm, matplotlib; print('PyTorch', torch.__version__, '| all imports OK')"

# Same baseline architecture, seed, data, and optimizer settings as the MSE
# baseline. The objective is Fisher-Z MSE plus a small Pearson penalty on the
# batch's mean raw-r values (matching the heatmap's mean aggregation). This
# starts from the same deterministic initialization, not MSE-trained weights.
python /ocean/projects/bio260067p/kamaraju/borzoi_embeddings/train_pair_model_pearson.py \
  --shared_path /ocean/projects/bio260067p/shared/data_chunks \
  --output_folder /ocean/projects/bio260067p/kamaraju/borzoi_embeddings/models/pearson_loss_baseline \
  --n_chunks 18 \
  --holdout_chunk 17 \
  --agg_method mean \
  --num_bins 20 \
  --min_target_count 500 \
  --val_target_count 500 \
  --batch_size 80 \
  --accum_steps 1 \
  --lr 0.0001 \
  --weight_decay 0.05 \
  --warmup_frac 0.03 \
  --min_lr_ratio 0.05 \
  --grad_clip 1.0 \
  --loss mse_pearson \
  --pearson_weight 0.05 \
  --amp_dtype bf16 \
  --seed 0 \
  --cache_all_chunks \
  --stem_batch 32 \
  --val_every_n_pairs 10
