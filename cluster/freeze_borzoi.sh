#!/bin/bash
# Freeze the final Borzoi model (5-seed ensemble, no self-attention) for download and CPU interpretation.
# CPU only: run on a login node or with `bash freeze_borzoi.sh`. Takes a few minutes (mostly copying ~4-5 GB).
set -euo pipefail
cd /ocean/projects/bio260067p/kamaraju/borzoi_embeddings
module load AI/pytorch_23.02-1.13.1-py3
DATA=/ocean/projects/bio260067p/shared/data_chunks
FZ=frozen/borzoi_final_v1
RUNS="results/loss_sweep/nosa_s0 results/loss_sweep/nosa_s1 results/final/nosa_s2 results/final/nosa_s3 results/final/nosa_s4"
mkdir -p $FZ/models $FZ/features $FZ/data/chunk_gene_mappings $FZ/data/chunk_gene_corr_tensors $FZ/results $FZ/scripts

echo "== 1. checkpoints -> CPU (weights + settings only)"
python - $FZ $RUNS <<'PY'
import sys, os, json, torch
fz, runs = sys.argv[1], sys.argv[2:]
for r in runs:
    ck = torch.load(os.path.join(r, 'model_best.pt'), map_location='cpu')
    name = os.path.basename(r)
    plain = lambda o: json.loads(json.dumps(o, default=lambda x: x.item() if hasattr(x, 'item') else (x.tolist() if hasattr(x, 'tolist') else str(x))))
    keep = {k: plain(ck[k]) for k in ('args', 'modules', 'step', 'best') if k in ck}   # plain Python types: loads with weights_only=True
    keep['model_state_dict'] = {k: v.float().cpu() for k, v in ck['model_state_dict'].items()}
    os.makedirs(os.path.join(fz, 'models', name), exist_ok=True)
    torch.save(keep, os.path.join(fz, 'models', name, 'model_best.pt'))
    print(f'  {name}: {sum(v.numel() for v in keep["model_state_dict"].values()):,} params, best val {keep.get("best")}')
PY
for r in $RUNS; do n=$(basename $r); cp -r $r/test_evaluation $FZ/models/$n/; cp $r/history.json $FZ/models/$n/ 2>/dev/null || true; done

echo "== 2. results"
cp -r results/final/ens_nosa_5seeds results/final/checks_nosa results/final/bio_A results/final/bio_B $FZ/results/
cp results/final/decision.txt results/final/comparison.txt results/final/heatmaps.png $FZ/results/
cp -r results/module_coexpr_sweep/ens_ref_5seeds $FZ/results/ens_ref_5seeds_with_selfattn
cp -r models/pearson_loss_baseline/test_evaluation $FZ/results/baseline_test_evaluation

echo "== 3. pooled features + targets for validation/test chunks 17-20"
for c in 17 18 19 20; do
  cp results/module_clf_features/chunk_${c}_P256.npy $FZ/features/
  cp $DATA/chunk_gene_mappings/chunk_${c}_gene_mapping.csv $FZ/data/chunk_gene_mappings/
done
for a in 17 18 19 20; do for b in 17 18 19 20; do
  [ $a -ge $b ] && cp $DATA/chunk_gene_corr_tensors/chunk_${a}_${b}_gene_corr_tensor.npy $FZ/data/chunk_gene_corr_tensors/
done; done
cp DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv $FZ/data/

echo "== 4. code as used"
cp train_module_coexpr.py model_checks.py bio_eval.py plot_heatmaps.py ensemble_eval.py compare_runs.py \
   calibrate.py final_decide.py sweep_common.sh final_a.sbatch final_b.sbatch final_eval.sbatch verify_frozen.py $FZ/scripts/

echo "== 5. manifest"
{
  echo "Frozen final Borzoi co-expression model, $(date)"
  echo "Model: 5-seed ensemble, shared per-window projection + attention pooling, no self-attention, no module head."
  echo "Features: Borzoi layer 7 (transformer.7), mean-pooled to 256 windows x 1536, fp16. Splits: train 0-16, val 17, test 18-20."
  echo "Gene order: chunk_gene_mappings in data/ (OLD data_chunks order, not alpha_borzoi_data)."
  python -c "import torch, numpy, sys; print('python', sys.version.split()[0], '| torch', torch.__version__, '| numpy', numpy.__version__)"
  echo; echo "md5:"; (cd $FZ && find . -type f ! -name MANIFEST.txt | sort | xargs md5sum)
} > $FZ/MANIFEST.txt
du -sh $FZ
echo "== 6. archive"
tar cf frozen/borzoi_final_v1.tar -C frozen borzoi_final_v1
ls -lh frozen/borzoi_final_v1.tar
