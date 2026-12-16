#!/bin/bash
#SBATCH -J crop512
#SBATCH -p GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH -t 08:00:00
#SBATCH -o logs/crop512_%j.out
# Run `mkdir -p logs` before sbatch.
#
# Same configuration as the current best run (MSE + Pearson 0.05, width 512, 2 cross blocks,
# seed 0, holdout chunk 17) with exactly two changes:
#   --center_crop 512          central 512 of 4096 positions -> 128 tokens after the stem
#   --val_mode holdout_x_holdout   model_best.pt chosen on pairs where neither gene was trained on
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings
mkdir -p logs models

module load AI/pytorch_23.02-1.13.1-py3
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())'):${PYTHONPATH:-}"
python -c "import torch, h5py, tqdm; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

python train_pair_model_crop.py \
    --shared_path /ocean/projects/bio260067p/shared/data_chunks \
    --output_folder models/crop512 \
    --n_chunks 18 --holdout_chunk 17 \
    --agg_method mean --num_bins 20 --min_target_count 500 --val_target_count 2000 \
    --internal_dim 512 --num_heads 8 --num_self_attn_blocks 1 --num_cross_attn_blocks 2 \
    --ffn_hidden_multiplier 2 --pair_dim 256 --head_hidden_dim 64 --dropout 0.1 \
    --n_superepochs 3 --batch_size 80 --accum_steps 1 \
    --lr 1e-4 --weight_decay 0.05 --warmup_frac 0.03 --min_lr_ratio 0.05 --grad_clip 1.0 \
    --loss mse_pearson --pearson_weight 0.05 --amp_dtype bf16 --seed 0 \
    --val_every_n_pairs 10 \
    --center_crop 512 \
    --val_mode holdout_x_holdout
