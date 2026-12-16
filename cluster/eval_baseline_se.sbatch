#!/bin/bash
#SBATCH -J eval_se
#SBATCH -p GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH -t 06:00:00
#SBATCH -o logs/eval_se_%j.out
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings
module load AI/pytorch_23.02-1.13.1-py3
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())'):${PYTHONPATH:-}"
M=models/pearson_loss_baseline
for ck in superepoch_1 superepoch_2 superepoch_3 best; do
  [ -f $M/zeroshot_val_$ck/summary.json ] && continue
  python evaluate_test_set.py --train_script train_pair_model_pearson.py \
    --model_path $M/model_$ck.pt --data_path /ocean/projects/bio260067p/shared/data_chunks \
    --test_chunks 17 --agg_method mean --skip_train_grid --output_dir $M/zeroshot_val_$ck
done
for ck in superepoch_1 superepoch_2 superepoch_3 best; do
  python -c "import json; s=json.load(open('$M/zeroshot_val_$ck/summary.json'))['scatter_all_test_pairs']['aggregated']; print('$ck  zero-shot val r =', round(s['pearson_r'],4))"
done
