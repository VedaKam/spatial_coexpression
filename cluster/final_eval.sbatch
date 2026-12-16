#!/bin/bash
#SBATCH -J finalEval
#SBATCH -p GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH -t 03:00:00
#SBATCH -o logs/finalEval_%j.out
source sweep_common.sh
F=results/final
LS=results/loss_sweep
ENS_REF=results/module_coexpr_sweep/ens_ref_5seeds/test_evaluation
NOSA="$LS/nosa_s0 $LS/nosa_s1 $F/nosa_s2 $F/nosa_s3 $F/nosa_s4"

echo "== A1. checks on the 5 no-self-attention models == $(date)"
python model_checks.py --out $F/checks_nosa --mlp_run $REF/mlp_p256_base_s0 --runs $NOSA
echo "== A2. ensemble == $(date)"
python ensemble_eval.py --out $F/ens_nosa_5seeds/test_evaluation --runs $(for d in $NOSA; do echo $d/test_evaluation; done)
echo "== comparison table == $(date)"
python compare_runs.py --smoothie_csv $SMOOTHIE --runs ens_ref=$ENS_REF ens_nosa=$F/ens_nosa_5seeds/test_evaluation \
    nosa_s0=$LS/nosa_s0/test_evaluation nosa_s1=$LS/nosa_s1/test_evaluation \
    modbal_s0=$F/modbal_s0/test_evaluation modbal_s1=$F/modbal_s1/test_evaluation | tee $F/comparison.txt
echo "== A3. biological evaluation: ensembles (with cluster-ARI bootstrap) == $(date)"
python bio_eval.py --smoothie_csv $SMOOTHIE --out_dir $F/bio_A --n_boot 100 --boot_ari 1 \
    --runs ens_ref=$ENS_REF ens_nosa=$F/ens_nosa_5seeds/test_evaluation --compare ens_nosa:ens_ref
echo "== B. biological evaluation: balanced module head vs same seeds without it == $(date)"
python bio_eval.py --smoothie_csv $SMOOTHIE --out_dir $F/bio_B --n_boot 100 \
    --runs nosa_s0=$LS/nosa_s0/test_evaluation nosa_s1=$LS/nosa_s1/test_evaluation \
           modbal_s0=$F/modbal_s0/test_evaluation modbal_s1=$F/modbal_s1/test_evaluation \
    --compare modbal_s0:nosa_s0 modbal_s1:nosa_s1
python plot_heatmaps.py --smoothie_csv $SMOOTHIE --out $F/heatmaps.png \
    --runs ens_ref=$ENS_REF ens_nosa=$F/ens_nosa_5seeds/test_evaluation \
           nosa_s0=$LS/nosa_s0/test_evaluation modbal_s0=$F/modbal_s0/test_evaluation
echo "== decision (rules fixed before the runs) == $(date)"
python final_decide.py | tee $F/decision.txt
