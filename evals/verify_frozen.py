#!/usr/bin/env python3
"""
verify_frozen.py  (CPU)
Run inside the unpacked frozen folder:  python evals/verify_frozen.py
1. Rebuilds each frozen model on CPU and re-predicts a random subset of test pairs; compares with the saved predictions.
2. Saves each model's attention-pooling weights for every test gene (for interpretation): results/pool_weights_cpu.npz
"""
import os, sys
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'models'))
import model_checks as mc

tm = mc.load_module(os.path.join(os.path.dirname(HERE), 'models', 'train_module_coexpr.py'))
root = os.path.dirname(HERE)
rng = np.random.default_rng(0)
weights = {}
for name in sorted(os.listdir(os.path.join(root, 'models'))):
    ck = torch.load(os.path.join(root, 'models', name, 'model_best.pt'), map_location='cpu')
    a = ck['args']
    X = torch.from_numpy(np.concatenate([np.load(os.path.join(root, 'features', f'chunk_{c}_P{a["windows"]}.npy'))
                                         for c in tm.parse_chunks(a['test_chunks'])]))
    saved = np.load(os.path.join(root, 'models', name, 'test_evaluation', 'predictions.npz'))['pred_r']
    assert len(X) == len(saved), f'{name}: {len(X)} feature rows vs {len(saved)} saved genes - gene order mismatch'
    n_tracks = saved.shape[-1]
    m = mc.build_model(tm, ck, n_tracks, 'cpu')
    idx = np.sort(rng.choice(len(X), min(300, len(X)), replace=False))
    z = mc.predict_z(m, X[idx], 'normal', None)
    z = z.cpu().numpy() if torch.is_tensor(z) else z
    pred = np.tanh(z)
    ref = saved[np.ix_(idx, idx)]
    ok = np.isfinite(pred) & np.isfinite(ref)
    d = float(np.max(np.abs(pred[ok] - ref[ok])))
    print(f'{name}: max |CPU re-prediction - saved| on 300 test genes = {d:.2e}  ->  {"OK" if d < 1e-3 else "MISMATCH"}')
    with torch.no_grad():
        weights[name] = torch.cat([mc.attention_weights(m, X[s:s + 128]) for s in range(0, len(X), 128)]).numpy()
genes = pd.read_csv(os.path.join(root, 'models', sorted(weights)[0], 'test_evaluation', 'test_genes.csv'))
np.savez_compressed(os.path.join(root, 'results', 'pool_weights_cpu.npz'), genes=np.array(genes['name'].astype(str).tolist(), dtype=str), **weights)
print('saved results/pool_weights_cpu.npz (per model: test genes x windows)')
