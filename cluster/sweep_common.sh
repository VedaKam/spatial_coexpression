# sourced by the sweep jobs
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings
module load AI/pytorch_23.02-1.13.1-py3
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())'):${PYTHONPATH:-}"
SMOOTHIE=DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv
REF=results/module_coexpr_attn          # reference runs attn_base_s0, attn_base_s1 (already done)
OUT=results/module_coexpr_sweep
# reference configuration = attn_base: attention encoder, 256 windows x 1536 channels, per-anchor Pearson,
# checkpoint on zero-shot Pearson r, no auxiliary head. Each sweep run adds exactly ONE change to it.
COMMON="--smoothie_csv $SMOOTHIE --windows 256 --channels 1536 --encoder attn --module_weight 0 \
        --listwise pearson --select_metric pearson --cache_dir results/module_clf_features"
run () {   # name, extra args
    if [ -f "$OUT/$1/test_evaluation/summary.json" ]; then echo "== $1 already done, skipping"; return; fi
    echo "== $1 == $(date)"
    python train_module_coexpr.py $COMMON --out_dir $OUT/$1 "${@:2}"
}
