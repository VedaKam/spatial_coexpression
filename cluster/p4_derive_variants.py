#!/usr/bin/env python3
"""
P4 derive - make new pooled / projected variants from the stored 'full'
embeddings of a P4 run, without loading or rerunning the model.

    python p4_derive_variants.py --run_dir EMB/borzoi_524288bp --variants pool4,proj512

Uses exactly the same operations and the same saved projection matrices
(<output_folder>/projections) as the P4 scripts, so a derived proj256 of a
Borzoi run and a proj256 made during the Enformer run share one matrix.

Difference from computing a variant during P4: the input here is the stored
full embedding, i.e. already rounded to its storage dtype (fp16 by default),
rather than the model's fp32 output. The effect is at the level of fp16
rounding; derived files are marked derived_from='full' in their config, and
P4 will not silently overwrite them.

Works on any machine with the P4 env; --device cuda is faster but optional.
"""

import os
import sys
import json
import time
import glob
import argparse

import numpy as np
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st_pipeline_common import start_session, atomic_write_json
from p4_common import (parse_variants, projection_matrix, apply_variant, write_operators,
                       PROJ_RECIPE)


def main():
    p = argparse.ArgumentParser(description='Derive variants from stored full embeddings',
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--run_dir', required=True, help='e.g. EMB/borzoi_524288bp')
    p.add_argument('--variants', required=True, help="e.g. 'pool4,proj512,pool2_proj256'")
    p.add_argument('--proj_seed', type=int, default=0)
    p.add_argument('--which', choices=['both', 'dataset', 'missing'], default='both')
    p.add_argument('--genes_per_block', type=int, default=32,
                   help='Genes read from the full file at a time (host RAM)')
    p.add_argument('--device', default='cpu')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()

    start_session(args.run_dir, part='4_derive', params=vars(args),
                  preload=('numpy', 'h5py', 'torch'))
    import torch

    man_path = os.path.join(args.run_dir, 'embedding_manifest.json')
    with open(man_path) as f:
        manifest = json.load(f)
    if 'full' not in manifest['variants']:
        raise SystemExit(f"{args.run_dir} has no 'full' variant to derive from")
    full_cfg = manifest['variants']['full']
    variants = [v for v in parse_variants(args.variants) if v['name'] != 'full']
    taps = full_cfg['taps']
    dims = {t: full_cfg['shapes'][t][-1] for t in taps}
    proj_folder = os.path.join(os.path.dirname(os.path.abspath(args.run_dir)), 'projections')
    device = torch.device(args.device)

    projs, proj_sha, proj_np, proj_meta = {}, {}, {}, {}
    for v in variants:
        if v['proj']:
            for t in taps:
                key = (dims[t], v['proj'])
                if key not in projs:
                    P, sha = projection_matrix(proj_folder, dims[t], v['proj'], args.proj_seed)
                    projs[key] = torch.from_numpy(P).to(device)
                    proj_np[key], proj_sha[key] = P, sha
                    proj_meta[key] = {'seed': args.proj_seed, 'recipe': PROJ_RECIPE,
                                      'same_bytes_as': os.path.join(
                                          proj_folder, f"proj_d{key[0]}_k{key[1]}_seed{args.proj_seed}.npy")}

    # shapes from a zero probe of the right size
    configs = {}
    for v in variants:
        shapes = {t: list(apply_variant(torch.zeros((1, *full_cfg['shapes'][t]), device=device),
                                        v, projs).shape[1:]) for t in taps}
        cfg = dict(full_cfg, variant=v['name'], pool_stride=v['pool'],
                   pool_bp=v['pool'] * full_cfg['bin_size_bp'], reduce=v['reduce'],
                   proj_k=v['proj'], shapes=shapes, derived_from='full')
        for k in ('proj_seed', 'proj_recipe', 'proj_sha1'):
            cfg.pop(k, None)
        if v['proj']:
            cfg.update(proj_seed=args.proj_seed, proj_recipe=PROJ_RECIPE,
                       proj_sha1={t: proj_sha[(dims[t], v['proj'])] for t in taps})
        old = manifest['variants'].get(v['name'])
        if old is not None and json.dumps(old, sort_keys=True) != json.dumps(cfg, sort_keys=True) \
                and not args.overwrite:
            raise SystemExit(f"Variant {v['name']} already exists with a different config; "
                             f"pick another name or use --overwrite")
        configs[v['name']] = cfg
    manifest['variants'].update(configs)
    atomic_write_json(manifest, man_path)

    # ---- A and P next to the chunks, verified on the first stored gene -----------
    first = sorted(glob.glob(os.path.join(args.run_dir, 'full', '*_genes', '*.h5')))[0]
    with h5py.File(first, 'r') as f:
        X0 = {t: f[t][0].astype(np.float32) for t in taps}
        gene0 = f"{f['gene_names'][0].decode() if isinstance(f['gene_names'][0], bytes) else f['gene_names'][0]}"
    raw_shapes = full_cfg.get('raw_shapes') or {t: full_cfg['shapes'][t] for t in taps}
    for v in variants:
        with torch.no_grad():
            y0 = {t: apply_variant(torch.from_numpy(X0[t][None]).to(device), v, projs)[0]
                  .cpu().numpy() for t in taps}
        write_operators(os.path.join(args.run_dir, v['name']), v, taps, raw_shapes,
                        full_cfg['crop_bins'], full_cfg['bin_size_bp'], proj_np, proj_meta,
                        overwrite=args.overwrite,
                        check={t: dict(input=X0[t], input_crop=0, output=y0[t],
                                       gene=f"{gene0} ({os.path.basename(first)}, row 0)",
                                       input_desc="stored 'full' embedding (derived variant)")
                               for t in taps})

    kinds = ['dataset', 'missing'] if args.which == 'both' else [args.which]
    np_dtype = np.float16 if full_cfg['dtype'] == 'float16' else np.float32
    t0 = time.time()
    for kind in kinds:
        srcs = sorted(glob.glob(os.path.join(args.run_dir, 'full', f'{kind}_genes', '*.h5')))
        for src_path in srcs:
            with h5py.File(src_path, 'r') as src:
                if not src.attrs.get('complete', False):
                    raise SystemExit(f"{src_path} is incomplete; finish P4 first")
                n = len(src['gene_names'])
                for v in variants:
                    vn = v['name']
                    dst_path = os.path.join(args.run_dir, vn, f'{kind}_genes',
                                            os.path.basename(src_path))
                    cfg_json = json.dumps(configs[vn], sort_keys=True, default=str)
                    if os.path.exists(dst_path):
                        with h5py.File(dst_path, 'r') as d:
                            if d.attrs.get('complete') and d.attrs.get('config') == cfg_json:
                                continue
                        os.remove(dst_path)
                    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                    with h5py.File(dst_path, 'w') as dst:
                        for t in taps:
                            s = configs[vn]['shapes'][t]
                            dst.create_dataset(t, shape=(n, *s), dtype=full_cfg['dtype'],
                                               chunks=(1, *s))
                            for a in range(0, n, args.genes_per_block):
                                b = min(a + args.genes_per_block, n)
                                x = torch.from_numpy(src[t][a:b].astype(np.float32)).to(device)
                                with torch.no_grad():
                                    y = apply_variant(x, v, projs).cpu().numpy()
                                dst[t][a:b] = y.astype(np_dtype)
                        src.copy('gene_names', dst)
                        src.copy('valid', dst)
                        for k, val in src.attrs.items():
                            dst.attrs[k] = val
                        dst.attrs['config'] = cfg_json
                        dst.attrs['derived_from'] = os.path.abspath(src_path)
                        dst.attrs['processed_count'] = n
                        dst.attrs['complete'] = True
                    print(f"  {kind} {os.path.basename(src_path)} -> {vn}")
    print(f"Derived {[v['name'] for v in variants]} in {(time.time() - t0) / 60:.1f} min "
          f"-> {args.run_dir}")


if __name__ == '__main__':
    main()
