#!/bin/bash
#SBATCH -J probe_l7
#SBATCH -p GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH -t 05:00:00
#SBATCH -o logs/probe_l7_%j.out
# Run `mkdir -p logs` before sbatch (Slurm opens the log before this script runs).
#
# Stage 1 pools every chunk once (reads all ~239 GB of embeddings; the slow part, cached in
# results/pooled_layer7 so reruns skip it). Stage 2 trains the probes (minutes).
# Stage 3 runs the module-size evaluation on each probe so it lines up with the model's.
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings
mkdir -p logs

module load AI/pytorch_23.02-1.13.1-py3
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())'):${PYTHONPATH:-}"
python -c "import torch, h5py, sklearn, pandas; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

MODEL_EVAL=models/pearson_loss_baseline/test_evaluation
SMOOTHIE=/ocean/projects/bio260067p/kamaraju/borzoi_embeddings/DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv
OUT=results/probe_layer7

python probe_module_membership.py \
    --smoothie_csv "$SMOOTHIE" \
    --model_eval_dir "$MODEL_EVAL" \
    --emb_key _orig_mod.transformer.7 \
    --train_chunks 0-16 --val_chunks 17 \
    --min_module_size 5 \
    --cache_dir results/pooled_layer7 \
    --out_dir "$OUT"

for d in "$OUT"/cosine_* "$OUT"/probe_*/; do
    d=${d%/}
    [ -f "$d/predictions.npz" ] || continue
    echo "=== module-size eval: $d ==="
    python evaluate_by_module_size.py --predictions "$d/predictions.npz" \
        --smoothie_csv "$SMOOTHIE" --train_chunks 0-16 --out_dir "$d/module_eval" | tail -25
done
