#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -t 05:00:00
#SBATCH --gpus=h100-80:1
#SBATCH --mail-type=ALL
#SBATCH -o /ocean/projects/bio260067p/kamaraju/borzoi_embeddings/learned-stem-%j.out

set -euo pipefail
set -x

cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings

# This is the PSC PyTorch module confirmed on your account.
module load AI/pytorch_23.02-1.13.1-py3
which python
python_user_site=$(python -c 'import site; print(site.getusersitepackages())')
export PYTHONPATH="${python_user_site}${PYTHONPATH:+:${PYTHONPATH}}"
python -c "import torch, h5py, tqdm, matplotlib; print('PyTorch', torch.__version__, '| all imports OK')"

python /ocean/projects/bio260067p/kamaraju/borzoi_embeddings/train_pair_model_learned_stem.py \
  --shared_path /ocean/projects/bio260067p/shared/data_chunks \
  --output_folder /ocean/projects/bio260067p/kamaraju/borzoi_embeddings/models/learned_stem \
  --init_model_from /ocean/projects/bio260067p/shared/model_fable_sept2026/models/model_20260903_142448/model_best.pt \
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
  --loss mse \
  --amp_dtype bf16 \
  --seed 0 \
  --stem_microbatch_size 4 \
  --stem_accum_steps 8 \
  --stem_warmup_batches_per_chunk 8 \
  --no_cache_all_chunks \
  --max_cached_chunks 3 \
  --stem_batch 32
