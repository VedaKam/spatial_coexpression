#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -t 08:00:00
#SBATCH --gpus=h100-80:1
#SBATCH --mail-type=ALL
#SBATCH -J pearson3
#SBATCH -o /ocean/projects/bio260067p/kamaraju/borzoi_embeddings/pearson3-%j.out

set -euo pipefail
set -x

cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings

module load AI/pytorch_23.02-1.13.1-py3
which python
python_user_site=$(python -c 'import site; print(site.getusersitepackages())')
export PYTHONPATH="${python_user_site}${PYTHONPATH:+:${PYTHONPATH}}"
python -c "import torch, h5py, tqdm, matplotlib; print('PyTorch', torch.__version__, '| all imports OK')"

# Controlled architecture test: compared with the best Pearson 0.05 model,
# only num_cross_attn_blocks changes from 2 to 3. Starts from fresh initialization.
python /ocean/projects/bio260067p/kamaraju/borzoi_embeddings/train_pair_model_pearson.py \
  --shared_path /ocean/projects/bio260067p/shared/data_chunks \
  --output_folder /ocean/projects/bio260067p/kamaraju/borzoi_embeddings/models/pearson05_cross3 \
  --n_chunks 18 \
  --holdout_chunk 17 \
  --agg_method mean \
  --num_bins 20 \
  --min_target_count 500 \
  --val_target_count 500 \
  --internal_dim 512 \
  --num_cross_attn_blocks 3 \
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
