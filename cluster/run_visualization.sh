#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared         # allocation (BIO260447) only grants GPU-shared + Ocean
#SBATCH -t 4:00:00            # storage -- no separate CPU-partition QOS, so this runs
#SBATCH --gpus=v100-32:1      # here even though the job itself is CPU/I-O bound.
#SBATCH -o embedding_stats_%j.out
#SBATCH --mail-type=ALL

cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings

# Compute nodes don't have python on PATH by default -- load it explicitly.
# Run `module avail anaconda` on the login node first to confirm the exact
# module name/version available on your system if this fails.
module load anaconda3

set -x
python3 borzoi_embedding_pipeline.py \
    --labels-csv DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv \
    --embeddings-dir /ocean/projects/bio260067p/shared/data_chunks \
    --embedding-format chunked \
    --min-group-size 10 \
    --max-groups 15 \
    --highlight-group 7 \
    --out-dir results/ \
    --plot-dir plots/
