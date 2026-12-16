#!/usr/bin/env python3
"""Applies the decision rules fixed BEFORE the final experiments ran. Reads saved outputs only."""
import json, os, sys
import numpy as np

F = 'results/final'

def val_r(run_dir):
    s = json.load(open(os.path.join(run_dir, 'test_evaluation', 'summary.json')))
    return s.get('val_at_selected', {}).get('zs_pearson_r', s.get('val_pearson_r'))

def ens_val(npz):
    d = np.load(npz); iu = np.triu_indices(d['pred_r'].shape[0], 1)
    p, t = np.nanmean(d['pred_r'], -1)[iu], np.nanmean(d['true_r'], -1)[iu]; ok = np.isfinite(p) & np.isfinite(t)
    return float(np.corrcoef(p[ok], t[ok])[0, 1])

def show(name, ok, detail):
    print(f'  [{"PASS" if ok else "FAIL"}] {name}: {detail}')
    return ok

print('\n================ EXPERIMENT A: final encoder ================')
va_new = ens_val(f'{F}/checks_nosa/val_predictions_ensemble.npz')
va_old = ens_val('results/eval_bio/checks/val_predictions_ensemble.npz')
bA = json.load(open(f'{F}/bio_A/bootstrap.json'))['ens_nosa:ens_ref']
a1 = show('ensemble validation r higher', va_new > va_old, f'no self-attention {va_new:.4f} vs current {va_old:.4f}')
a2 = show('test r not worse', bA['agg_r'][2] > 0, f'diff {bA["agg_r"][0]:+.4f} [{bA["agg_r"][1]:+.4f}, {bA["agg_r"][2]:+.4f}]')
a3 = show('test top-10 not worse', bA['top10'][2] > 0, f'diff {bA["top10"][0]:+.4f} [{bA["top10"][1]:+.4f}, {bA["top10"][2]:+.4f}]')
a4 = show('cluster ARI not clearly worse', bA['ari_vs_true'][2] > 0,
          f'diff {bA["ari_vs_true"][0]:+.4f} [{bA["ari_vs_true"][1]:+.4f}, {bA["ari_vs_true"][2]:+.4f}]')
A = a1 and a2 and a3 and a4
print(f'  => Experiment A {"PASSES: switch to the no-self-attention ensemble" if A else "FAILS: keep the current ensemble"}')

print('\n================ EXPERIMENT B: class-balanced module head ================')
bB = json.load(open(f'{F}/bio_B/bootstrap.json'))
B = True
for s in (0, 1):
    v = val_r(f'{F}/modbal_s{s}')
    B &= show(f'seed {s} validation r >= 0.575', v >= 0.575, f'{v:.4f} (no module head: {val_r(f"results/loss_sweep/nosa_s{s}"):.4f})')
    b = bB[f'modbal_s{s}:nosa_s{s}']
    for k in ('small_mod_ratio', 'small_mod_lift'):
        if k not in b:
            B &= show(f'seed {s} {k} improves', False, 'not computable (fewer than 3 small modules)'); continue
        B &= show(f'seed {s} {k} improves (interval > 0)', b[k][1] > 0,
                  f'{b[k][0]:+.4f} [{b[k][1]:+.4f}, {b[k][2]:+.4f}] over {b.get(k + "_n_modules")} small modules')
print(f'  => Experiment B {"PASSES" if B else "FAILS: report that module supervision does not help small modules"}')

print('\n================ FINAL MODEL ================')
if B:
    print('  No self-attention + balanced module head -> run its seeds 2-4 and ensemble (about 3 h) before finalising.')
elif A:
    print('  5-seed ensemble WITHOUT self-attention: results/final/ens_nosa_5seeds')
else:
    print('  Current 5-seed ensemble WITH self-attention: results/module_coexpr_sweep/ens_ref_5seeds')
