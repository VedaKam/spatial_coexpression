#!/usr/bin/env python3
"""
Shared engine for the three P4 embedding scripts.

A model script supplies an Adapter (load, list of taps, forward that returns
(B, positions, dim) tensors). Everything else lives here, so the three P4s
cannot drift apart on the parts that matter for alignment:

  * which chunks exist, and their gene order (P2 names CSVs / P3 missing CSVs)
  * refusing one-hot files that are incomplete or not aligned (SHA1 check)
  * layer selection:  --layers last | all | 7 | -1 | 4,6,-1 | <tap name>
  * output variants computed from ONE forward pass (--variants)
  * resumable, config-locked HDF5 output, one file per tap and variant

VARIANTS
--------
Each variant is a folder of chunk files with the same layout. Tokens, joined
with '_' to combine (all are linear, so the order they are applied in does
not change the result):

  full        every position, every channel, exactly as the model produced it
  pool<s>     strided average over positions: bin j = mean of positions
              [j*s, (j+1)*s). The TSS base is the first base of transformer
              position n/2, so pooled bin n/(2s) starts exactly at the TSS:
              bins >= n/(2s) are entirely downstream (gene body), bins below
              are entirely upstream. Channels untouched.
  proj<k>     random projection of channels d -> k with a fixed, saved matrix
              (see PROJECTION below). Positions untouched.
  mean        average over all positions -> one vector per gene
  center      the TSS position only (n/2, or n/(2s) after pooling)

e.g. --variants full,pool8,proj256,pool2_proj512

PROJECTION
----------
P = Q * sqrt(d / k), where G = numpy.random.default_rng(seed).standard_normal((d, k))
in float64, Q, R = numpy.linalg.qr(G) (reduced), and Q *= sign(diag(R)) so the
factorisation is unique. Columns of Q are orthonormal, so y = x @ P preserves
squared norms in expectation (Johnson-Lindenstrauss scaling) with less
distortion than a raw Gaussian matrix. P is stored as float32 at
<output_folder>/projections/proj_d{d}_k{k}_seed{seed}.npy with a JSON sidecar
(recipe, SHA1). The first run that needs a matrix creates it; every later run,
for any model, loads that same file, so Borzoi, Enformer and AlphaGenome
1536-dim taps are projected by the identical matrix. The SHA1 is recorded in
every output file.

Output
------
<output_folder>/projections/proj_d{d}_k{k}_seed{seed}.{npy,json}
<output_folder>/<model>_<L>bp[_<tag>]/
    embedding_manifest.json                         one config per <tap>/<variant>
    <tap>/<variant>/operators.json                  Y = A @ X @ P, with SHA1s
    <tap>/<variant>/A_positions_<rows>x<cols>.npy   position operator (crop, pool, mean, center)
    <tap>/<variant>/P_channels_<d>x<k>.npy          channel operator (copy of the shared matrix)
    <tap>/<variant>/dataset_genes/chunk_{i}_embeddings.h5
    <tap>/<variant>/missing_genes/missing_chunk_{i}_embeddings.h5

Each .h5 holds one tap: a dataset named after the tap, (n_genes, positions,
channels) or (n_genes, channels) for mean/center, plus 'gene_names' and
'valid' (False where the one-hot window could not be fetched: embedded all-N,
kept only so row k is still gene k), attrs gene_order_sha1, processed_count,
complete, config. Row k is gene k of the matching chunk names CSV.
"""

import os
import sys
import gc
import json
import time
import re
import argparse

import numpy as np
import pandas as pd
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st_pipeline_common import (
    start_session, gene_order_sha1, atomic_write_json, atomic_np_save, h5_strings,
    parse_index_list,
    chunk_names_path, missing_names_path, one_hot_path,
    P2_MANIFEST, P3_MISSING_MANIFEST)


class StopForward(Exception):
    """Raised from a hook once the deepest requested tap is captured."""


# ============================================================================
# ADAPTER INTERFACE
# ============================================================================

class Adapter:
    """
    Subclass per model. Required attributes and methods:

      name              'borzoi' | 'enformer' | 'alphagenome'
      bin_size          bp per position at the transformer
      default_seq_len   bp
      default_variants  e.g. 'full,pool8,proj256'
      packages          module names recorded in the session report
      add_args(p)       model-specific CLI options
      check_seq_len(L)  raise ValueError if the model cannot take L
      load(args, device)
      block_taps()      ordered names of the transformer blocks
      extra_taps()      {name: description} for other taps (after the tower)
      forward(x, taps)  x: (B, 4, L) float on device, A/C/G/T rows
                        -> {tap: tensor (B, positions, dim)}
      describe()        dict for the manifest
    """
    name = None
    bin_size = None
    default_seq_len = None
    default_variants = 'full'
    packages = ()

    def add_args(self, p):
        pass

    def check_seq_len(self, L):
        pass

    def extra_taps(self):
        return {}

    def describe(self):
        return {}


def resolve_taps(spec, blocks, extras):
    """
    'last' = the final transformer block, i.e. the last layer before the
    model starts decoding / cropping / projecting to heads.
    """
    out = []
    for tok in [t.strip() for t in str(spec).split(',') if t.strip()]:
        low = tok.lower()
        if low == 'last':
            out.append(blocks[-1])
        elif low == 'all':
            out.extend(blocks)
        elif tok in blocks or tok in extras:
            out.append(tok)
        else:
            try:
                k = int(tok)
            except ValueError:
                raise ValueError(f"Unknown layer '{tok}'. Blocks: {blocks[0]}..{blocks[-1]} "
                                 f"(or indices 0..{len(blocks) - 1}, negatives allowed); "
                                 f"extra taps: {list(extras) or 'none'}")
            if not -len(blocks) <= k < len(blocks):
                raise ValueError(f"Block index {k} out of range for {len(blocks)} blocks")
            out.append(blocks[k])
    seen = set()
    taps = [t for t in out if not (t in seen or seen.add(t))]
    if not taps:
        raise ValueError('No layers selected')
    return taps



# ============================================================================
# VARIANTS
# ============================================================================

PROJ_RECIPE = ("G = numpy.random.default_rng(seed).standard_normal((d, k)) [float64]; "
               "Q, R = numpy.linalg.qr(G) [reduced]; Q *= numpy.sign(numpy.diag(R)); "
               "P = (Q * sqrt(d / k)).astype(float32); y = x @ P")


def parse_variants(spec):
    """'full,pool8,proj256,pool2_proj512' -> list of variant dicts."""
    out = []
    for tok in [t.strip().lower() for t in str(spec).split(',') if t.strip()]:
        v = {'name': tok, 'pool': 1, 'proj': None, 'reduce': None}
        if tok != 'full':
            for part in tok.split('_'):
                m_pool = re.fullmatch(r'pool(\d+)', part)
                m_proj = re.fullmatch(r'proj(\d+)', part)
                if m_pool:
                    v['pool'] = int(m_pool.group(1))
                elif m_proj:
                    v['proj'] = int(m_proj.group(1))
                elif part in ('mean', 'center') and v['reduce'] is None:
                    v['reduce'] = part
                else:
                    raise ValueError(f"Bad variant token '{part}' in '{tok}'. Use full, "
                                     f"pool<s>, proj<k>, mean, center, joined with '_'")
            if v['pool'] < 1 or (v['proj'] is not None and v['proj'] < 1):
                raise ValueError(f"Variant '{tok}': sizes must be >= 1")
        out.append(v)
    names = [v['name'] for v in out]
    if len(set(names)) != len(names) or not out:
        raise ValueError(f"Variants must be non-empty and unique: {names}")
    return out


def projection_matrix(folder, d, k, seed):
    """Create once (race-safe), then always load the file: the file is the ground truth."""
    import hashlib
    if k > d:
        raise ValueError(f"proj{k} would expand {d} channels; k must be <= {d}")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f'proj_d{d}_k{k}_seed{seed}.npy')
    if not os.path.exists(path):
        G = np.random.default_rng(seed).standard_normal((d, k))
        Q, R = np.linalg.qr(G)
        Q *= np.sign(np.diag(R))
        P = (Q * np.sqrt(d / k)).astype(np.float32)
        tmp = f'{path}.{os.getpid()}.tmp.npy'
        np.save(tmp, P)
        try:
            os.link(tmp, path)            # no-overwrite: a concurrent job may have won
        except FileExistsError:
            pass
        except OSError:
            if not os.path.exists(path):
                os.replace(tmp, path)
        if os.path.exists(tmp):
            os.remove(tmp)
    P = np.load(path)
    if P.shape != (d, k):
        raise RuntimeError(f"{path} has shape {P.shape}, expected {(d, k)}")
    sha = hashlib.sha1(P.tobytes()).hexdigest()
    side = path[:-4] + '.json'
    if not os.path.exists(side):
        atomic_write_json({'d': d, 'k': k, 'seed': seed, 'recipe': PROJ_RECIPE,
                           'sha1_of_float32_bytes': sha, 'numpy': np.__version__}, side)
    return P, sha


def apply_variant(x, v, projs):
    """x: (B, n, d) float32 torch tensor on device."""
    if v['pool'] > 1:
        B, n, d = x.shape
        s = v['pool']
        if n % s:
            raise ValueError(f"pool{s} does not divide {n} positions")
        x = x.reshape(B, n // s, s, d).mean(dim=2)
    if v['reduce'] == 'mean':
        x = x.mean(dim=1)
    elif v['reduce'] == 'center':
        x = x[:, x.shape[1] // 2, :]
    if v['proj']:
        import torch
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False     # projection in true fp32
        try:
            x = x @ projs[(x.shape[-1], v['proj'])]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
    return x


def position_operator(n_in, crop_bins, v):
    """
    The matrix A (rows = stored positions, columns = input positions) such
    that the stored variant is A @ X @ P. Folds in the optional TSS crop.
    Returns None when A is the identity.
    """
    keep = np.arange(n_in)
    if crop_bins:
        c = n_in // 2
        keep = keep[c - crop_bins:c + crop_bins]
    if len(keep) == n_in and v['pool'] == 1 and v['reduce'] is None:
        return None
    s = v['pool']
    if len(keep) % s:
        raise ValueError(f"pool{s} does not divide {len(keep)} positions")
    A = np.zeros((len(keep) // s, n_in), dtype=np.float64)
    for j in range(A.shape[0]):
        A[j, keep[j * s:(j + 1) * s]] = 1.0 / s
    if v['reduce'] == 'mean':
        A = A.mean(axis=0, keepdims=True)
    elif v['reduce'] == 'center':
        A = A[[A.shape[0] // 2]]
    return A.astype(np.float32)


def _describe_A(n_in, crop_bins, v, bin_size):
    parts = []
    if crop_bins:
        c = n_in // 2
        parts.append(f"keeps input positions [{c - crop_bins}, {c + crop_bins}) around the TSS")
    if v['pool'] > 1:
        parts.append(f"row j averages {v['pool']} consecutive kept positions "
                     f"[j*{v['pool']}, (j+1)*{v['pool']}), i.e. {v['pool'] * bin_size:,} bp per row")
    if v['reduce'] == 'mean':
        parts.append("then averages all rows into one (Y is stored as a 1-D vector)")
    elif v['reduce'] == 'center':
        parts.append("then keeps only the TSS row (Y is stored as a 1-D vector)")
    return '; '.join(parts)


def _save_npy_once(path, arr, overwrite=False):
    import hashlib
    if overwrite or not os.path.exists(path):
        atomic_np_save(path, arr)
    stored = np.load(path)
    if stored.shape != arr.shape or not np.array_equal(stored, arr):
        raise RuntimeError(f"{path} exists with different contents; use --overwrite")
    return hashlib.sha1(stored.tobytes()).hexdigest()


def write_operators(variant_dir, v, taps, raw_shapes, crop_bins, bin_size, proj_np,
                    proj_meta, check=None, overwrite=False):
    """
    Write <variant_dir>/A_positions_<rows>x<cols>.npy, P_channels_<d>x<k>.npy
    and operators.json, which states Y = A @ X @ P per tap. Identity
    operators are described, not stored. If `check` is given
    ({tap: dict(input=X, input_crop=int, output=Y, gene=name, input_desc=str)}),
    A and P are applied to a real gene in float64 and compared with what was
    stored, and the error is recorded.
    """
    os.makedirs(variant_dir, exist_ok=True)
    doc_path = os.path.join(variant_dir, 'operators.json')
    doc = {
        'variant': v['name'],
        'formula': 'Y = A @ X @ P for each gene and tap. X = model output for that '
                   'gene, (positions x channels) in the order the model produces them, '
                   'TSS-centered window; Y = the stored array for that gene '
                   '(squeezed to 1-D for mean/center).',
        'order': 'A (positions) and P (channels) act on different axes, so '
                 '(A @ X) @ P == A @ (X @ P); the pipeline pools first because it is cheaper.',
        'dtype_note': 'A and P are float32; the pipeline computes in float32 and stores '
                      'Y in the run dtype (see embedding_manifest.json).',
        'taps': {},
    }
    for t in taps:
        n_in, d = raw_shapes[t]
        A = position_operator(n_in, crop_bins, v)
        entry = {'X_shape': [n_in, d]}
        if A is None:
            entry['A'] = f'identity ({n_in} x {n_in}): every model position kept, not stored'
            n_out = n_in
        else:
            name = f'A_positions_{A.shape[0]}x{A.shape[1]}.npy'
            entry['A'] = {'file': name, 'shape': list(A.shape),
                          'sha1': _save_npy_once(os.path.join(variant_dir, name), A, overwrite),
                          'description': _describe_A(n_in, crop_bins, v, bin_size)}
            n_out = A.shape[0]
            c = n_in // 2
            if A[:, c].any():
                entry['A']['tss_row'] = int(np.argmax(A[:, c] > 0))
                entry['A']['tss_note'] = (f'input position {c} holds the TSS base (its first '
                                          f'base with symmetric centering); stored row '
                                          f'{entry["A"]["tss_row"]} contains it')
        if v['proj']:
            P = proj_np[(d, v['proj'])]
            name = f'P_channels_{P.shape[0]}x{P.shape[1]}.npy'
            entry['P'] = {'file': name, 'shape': list(P.shape),
                          'sha1': _save_npy_once(os.path.join(variant_dir, name), P, overwrite),
                          **proj_meta[(d, v['proj'])]}
            k = P.shape[1]
        else:
            P, k = None, d
            entry['P'] = f'identity ({d} x {d}): every channel kept, not stored'
        entry['Y_shape'] = [k] if v['reduce'] else [n_out, k]
        if check and t in check:
            c_ = check[t]
            X = np.asarray(c_['input'], dtype=np.float64)
            A_in = position_operator(X.shape[0], c_['input_crop'], v)
            Y = X if A_in is None else A_in.astype(np.float64) @ X
            Y = Y if P is None else Y @ P.astype(np.float64)
            Y = Y.reshape(-1) if v['reduce'] else Y
            got = np.asarray(c_['output'], dtype=np.float64)
            err = float(np.abs(Y - got).max())
            scale = float(np.abs(Y).max()) or 1.0
            entry['check'] = {'gene': c_['gene'], 'input': c_['input_desc'],
                              'max_abs_err': err, 'max_rel_err': err / scale,
                              'passed': bool(err / scale < 1e-3)}
            if not entry['check']['passed']:
                raise RuntimeError(f"{v['name']}/{t}: A @ X @ P does not reproduce the stored "
                                   f"output (rel err {err / scale:.2e})")
        doc['taps'][t] = entry
    if overwrite or not os.path.exists(doc_path):
        atomic_write_json(doc, doc_path)
    return doc


def crop(x, crop_bins):
    """Optional TSS-centered crop, kept for backwards compatibility (default off)."""
    if not crop_bins:
        return x
    c = x.shape[1] // 2
    if crop_bins > c:
        raise ValueError(f"crop of +/-{crop_bins} exceeds the {x.shape[1]} positions")
    return x[:, c - crop_bins:c + crop_bins, :]


# ============================================================================
# CHUNK SOURCES
# ============================================================================

def enumerate_jobs(args, L):
    with open(os.path.join(args.chunk_folder, P2_MANIFEST)) as f:
        manifest = json.load(f)
    seq_root = args.seq_folder or args.chunk_folder
    jobs = []

    def add(kind, i, names_csv, sha, h5):
        names = pd.read_csv(names_csv, keep_default_na=False,
                            dtype={'gene_name': str})['gene_name'].tolist()
        if gene_order_sha1(names) != sha:
            raise RuntimeError(f"{names_csv} does not match its manifest hash")
        if not os.path.exists(h5):
            raise FileNotFoundError(f"{h5} missing. Run P3 with --seq_lengths {L}.")
        with h5py.File(h5, 'r') as f:
            if f.attrs.get('gene_order_sha1') != sha or not f.attrs.get('complete', False):
                raise RuntimeError(f"{h5} is incomplete or not aligned with {names_csv}")
            if int(f.attrs['seq_len']) != L:
                raise RuntimeError(f"{h5} holds {f.attrs['seq_len']} bp windows, not {L}")
            valid = f['n_valid_bases'][:] > 0
            centering = f.attrs.get('tss_centering')
        jobs.append({'kind': kind, 'chunk': i, 'names': names, 'sha1': sha,
                     'one_hot': h5, 'valid': valid, 'tss_centering': centering})

    if args.which in ('both', 'dataset'):
        for i in parse_index_list(args.chunks, manifest['n_chunks']):
            add('dataset', i, chunk_names_path(args.chunk_folder, i),
                manifest['chunks'][i]['gene_order_sha1'], one_hot_path(seq_root, i, L))
    if args.which in ('both', 'missing'):
        mpath = os.path.join(seq_root, 'missing_genes', P3_MISSING_MANIFEST)
        if not os.path.exists(mpath):
            if args.which == 'missing':
                raise FileNotFoundError(mpath)
            print("  No missing-gene chunks from P3; embedding dataset chunks only")
        else:
            with open(mpath) as f:
                mman = json.load(f)
            for i in parse_index_list(args.missing_chunks, mman['n_chunks']):
                add('missing', i, missing_names_path(seq_root, i),
                    mman['chunks'][i]['gene_order_sha1'], one_hot_path(seq_root, i, L, True))
    return manifest, jobs



def out_path(run_dir, tap, variant, job):
    if job['kind'] == 'missing':
        return os.path.join(run_dir, tap, variant, 'missing_genes',
                            f"missing_chunk_{job['chunk']}_embeddings.h5")
    return os.path.join(run_dir, tap, variant, 'dataset_genes',
                        f"chunk_{job['chunk']}_embeddings.h5")


def tap_config(variant_cfg, tap):
    """Config of one <tap>/<variant> file: the variant's config JSON narrowed to that tap."""
    c = dict(json.loads(variant_cfg), tap=tap, taps=[tap])
    for key in ('shapes', 'raw_shapes', 'proj_sha1'):
        if key in c:
            c[key] = {tap: c[key][tap]}
    return json.dumps(c, sort_keys=True, default=str)


# ============================================================================
# MAIN
# ============================================================================

def build_parser(adapter):
    p = argparse.ArgumentParser(
        description=f'P4: {adapter.name} gene embeddings for P2/P3 chunks',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--chunk_folder', required=True, help='P2 output folder')
    p.add_argument('--seq_folder', default=None,
                   help='P3 output folder (default: the P2 folder)')
    p.add_argument('--output_folder', required=True)
    p.add_argument('--run_tag', default=None,
                   help='Suffix for the run folder, to keep several configs side by side')
    p.add_argument('--seq_len', type=int, default=adapter.default_seq_len,
                   help='Which P3 one_hot_<L>bp folder to read')
    p.add_argument('--which', choices=['both', 'dataset', 'missing'], default='both')
    p.add_argument('--chunks', default=None, help="Dataset chunks, e.g. '0-5,9'")
    p.add_argument('--missing_chunks', default=None)
    p.add_argument('--layers', default='last',
                   help="'last' (default: final transformer block, the last layer "
                        "before decoding), 'all', block indices e.g. '--layers=4,6,-1', "
                        "or tap names. --list_layers shows them.")
    p.add_argument('--list_layers', action='store_true', help='Print available taps and exit')
    p.add_argument('--variants', default=adapter.default_variants,
                   help="Outputs from the same forward pass: full, pool<s>, proj<k>, mean, "
                        "center, combined with '_' (see p4_common.py). Defaults are the "
                        "largest pooled / projected sizes that fit 20,000 genes in ~55 GB")
    p.add_argument('--proj_seed', type=int, default=0,
                   help='Seed of the saved random projection matrix')
    p.add_argument('--budget_gb', type=float, default=55.0,
                   help='GPU memory you want the embeddings to fit in (dry-run report)')
    p.add_argument('--budget_genes', type=int, default=20000,
                   help='Gene count for the dry-run budget report')
    p.add_argument('--crop_bins', type=int, default=0,
                   help=f'0 (default) keeps every position. Otherwise keep +/- this many '
                        f'{adapter.bin_size} bp positions around the TSS before all variants')
    p.add_argument('--crop_bp', type=int, default=None,
                   help='Crop half-width in bp (overrides --crop_bins; must be a '
                        f'multiple of {adapter.bin_size})')
    p.add_argument('--dtype', choices=['float16', 'float32'], default='float16',
                   help='Storage dtype')
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--device', default=None, help="Default: cuda if available")
    p.add_argument('--dry_run', action='store_true',
                   help='Embed one gene, print shapes, storage and the GPU budget, exit')
    p.add_argument('--overwrite', action='store_true')
    adapter.add_args(p)
    return p


def _budget_report(variants, shapes, itemsize, n_dataset, n_missing, bin_size, args):
    print(f"\n{'variant':<18}{'tap':<24}{'shape per gene':<20}{'bp/pos':>8}"
          f"{'MB/gene':>10}{'dataset GB':>12}{'missing GB':>12}"
          f"{f'{args.budget_genes} genes':>14}")
    for v in variants:
        per_gene = 0
        for tap, shp in shapes[v['name']].items():
            b = int(np.prod(shp)) * itemsize
            per_gene += b
            bp = '' if v['reduce'] else f"{v['pool'] * bin_size:,}"
            print(f"{v['name']:<18}{tap:<24}{str(tuple(shp)):<20}{bp:>8}{b / 1e6:>10.2f}"
                  f"{b * n_dataset / 1e9:>12.1f}{b * n_missing / 1e9:>12.1f}"
                  f"{b * args.budget_genes / 1e9:>14.1f}")
        fits = per_gene * args.budget_genes / 1e9 <= args.budget_gb
        print(f"{'':<18}{'(all taps)':<24}{'':<28}{per_gene / 1e6:>10.2f}"
              f"{per_gene * n_dataset / 1e9:>12.1f}{per_gene * n_missing / 1e9:>12.1f}"
              f"{per_gene * args.budget_genes / 1e9:>14.1f}  "
              f"{'fits' if fits else 'EXCEEDS'} {args.budget_gb:g} GB")


def run(adapter):
    args = build_parser(adapter).parse_args()
    if args.crop_bp is not None:
        if args.crop_bp % adapter.bin_size:
            raise SystemExit(f"--crop_bp must be a multiple of {adapter.bin_size}")
        args.crop_bins = args.crop_bp // adapter.bin_size
    adapter.check_seq_len(args.seq_len)
    variants = parse_variants(args.variants)

    run_name = f"{adapter.name}_{args.seq_len}bp" + (f"_{args.run_tag}" if args.run_tag else '')
    run_dir = os.path.join(args.output_folder, run_name)
    os.makedirs(run_dir, exist_ok=True)
    start_session(run_dir, part=f'4_{adapter.name}', params=vars(args),
                  preload=('numpy', 'pandas', 'h5py', 'torch') + tuple(adapter.packages))

    import torch
    torch.backends.cuda.matmul.allow_tf32 = True      # model forward, as in earlier runs
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(device)})"
                                 if device.type == 'cuda' else ''))

    adapter.load(args, device)
    blocks, extras = adapter.block_taps(), adapter.extra_taps()
    if args.list_layers:
        print(f"\n{len(blocks)} transformer blocks ('last' = {blocks[-1]}):")
        for k, b in enumerate(blocks):
            print(f"  {k:>3}  {b}")
        for n, d in extras.items():
            print(f"  tap  {n}: {d}")
        return
    taps = resolve_taps(args.layers, blocks, extras)
    crop_txt = (f"crop +/-{args.crop_bins} bins = +/-{args.crop_bins * adapter.bin_size:,} bp"
                if args.crop_bins else "no crop, all positions")
    print(f"Taps: {taps} ({crop_txt})")
    print(f"Variants: {[v['name'] for v in variants]}")

    manifest_p2, jobs = enumerate_jobs(args, args.seq_len)
    centerings = {j['tss_centering'] for j in jobs}
    if len(centerings) > 1:
        raise RuntimeError(f"Chunks mix TSS centering conventions: {centerings}")
    n_dataset = sum(len(j['names']) for j in jobs if j['kind'] == 'dataset')
    n_missing = sum(len(j['names']) for j in jobs if j['kind'] == 'missing')
    print(f"{len(jobs)} chunks, {n_dataset} dataset genes, {n_missing} missing genes")
    if not jobs:
        return

    # ---- probe: raw shapes, then projection matrices sized to each tap -------
    def forward(x_np, do_crop=True):
        x = torch.from_numpy(np.ascontiguousarray(x_np)).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            raw = adapter.forward(x, taps)
        return {t: crop(raw[t].float(), args.crop_bins if do_crop else 0) for t in taps}

    with h5py.File(jobs[0]['one_hot'], 'r') as f:
        raw_probe = forward(f['sequences'][0:1], do_crop=False)
    raw_shapes = {t: list(raw_probe[t].shape[1:]) for t in taps}
    probe = {t: crop(raw_probe[t], args.crop_bins) for t in taps}
    proj_folder = os.path.join(args.output_folder, 'projections')
    projs, proj_sha, proj_np, proj_meta = {}, {}, {}, {}
    for v in variants:
        if v['proj']:
            for t in taps:
                d = probe[t].shape[-1]
                if (d, v['proj']) not in projs:
                    P, sha = projection_matrix(proj_folder, d, v['proj'], args.proj_seed)
                    projs[(d, v['proj'])] = torch.from_numpy(P).to(device)
                    proj_np[(d, v['proj'])] = P
                    proj_sha[f"d{d}_k{v['proj']}"] = sha
                    proj_meta[(d, v['proj'])] = {
                        'seed': args.proj_seed, 'recipe': PROJ_RECIPE,
                        'same_bytes_as': os.path.abspath(os.path.join(
                            proj_folder, f"proj_d{d}_k{v['proj']}_seed{args.proj_seed}.npy"))}

    def embed(x_np):
        raw = forward(x_np)
        with torch.no_grad():
            return {v['name']: {t: apply_variant(raw[t], v, projs).cpu().numpy() for t in taps}
                    for v in variants}

    with h5py.File(jobs[0]['one_hot'], 'r') as f:
        probe_out = embed(f['sequences'][0:1])
    shapes = {vn: {t: a.shape[1:] for t, a in d.items()} for vn, d in probe_out.items()}
    itemsize = 2 if args.dtype == 'float16' else 4
    _budget_report(variants, shapes, itemsize, n_dataset, n_missing, adapter.bin_size, args)
    peak = max(float(np.abs(probe[t].cpu().numpy()).max()) for t in taps)
    print(f"\nLargest |value| in the probe gene: {peak:,.1f}"
          + ("  (fp16 max is 65,504: consider --dtype float32)" if peak > 3e4 else ""))
    if proj_sha:
        print(f"Projection matrices: {proj_folder}  {proj_sha}")
    if args.dry_run:
        print("--dry_run: stopping.")
        return

    # ---- config lock: one config per <tap>/<variant> ------------------------------
    base_cfg = {'model': adapter.name, **adapter.describe(),
                'seq_len': args.seq_len, 'bin_size_bp': adapter.bin_size,
                'tss_centering': next(iter(centerings)), 'taps': taps,
                'crop_bins': args.crop_bins, 'dtype': args.dtype, 'raw_shapes': raw_shapes,
                'tf32_model_forward': True, 'projection_precision': 'float32, TF32 off'}
    configs = {}
    for v in variants:
        cfg = dict(base_cfg, variant=v['name'], pool_stride=v['pool'],
                   pool_bp=v['pool'] * adapter.bin_size, reduce=v['reduce'], proj_k=v['proj'],
                   shapes={t: list(s) for t, s in shapes[v['name']].items()})
        if v['proj']:
            cfg.update(proj_seed=args.proj_seed, proj_recipe=PROJ_RECIPE,
                       proj_sha1={t: proj_sha[f"d{probe[t].shape[-1]}_k{v['proj']}"]
                                  for t in taps})
        vcfg = json.dumps(cfg, sort_keys=True, default=str)
        for t in taps:
            configs[(t, v['name'])] = tap_config(vcfg, t)

    man_path = os.path.join(run_dir, 'embedding_manifest.json')
    old = {}
    if os.path.exists(man_path):
        with open(man_path) as f:
            old = json.load(f).get('variants', {})
    for (t, vn), c in configs.items():
        key = f"{t}/{vn}"
        if key in old and json.dumps(old[key], sort_keys=True, default=str) != c \
                and not args.overwrite:
            raise RuntimeError(f"{run_dir}/{key} holds embeddings made with a different "
                               f"config. Use --run_tag, a new --output_folder, or --overwrite.")
    old.update({f"{t}/{vn}": json.loads(c) for (t, vn), c in configs.items()})
    atomic_write_json({'variants': old,
                       'chunk_folder': os.path.abspath(args.chunk_folder),
                       'seq_folder': os.path.abspath(args.seq_folder or args.chunk_folder),
                       'layout': '<tap>/<variant>/<dataset|missing>_genes/*.h5; row k = gene k '
                                 'of the chunk names CSV; one dataset (named after the tap) '
                                 'per file'}, man_path)

    # ---- A and P next to the chunks, verified on the probe gene -----------------
    probe_gene = f"{jobs[0]['names'][0]} ({jobs[0]['kind']} chunk {jobs[0]['chunk']}, row 0)"
    for t in taps:
        for v in variants:
            doc = write_operators(
                os.path.join(run_dir, t, v['name']), v, [t], raw_shapes, args.crop_bins,
                adapter.bin_size, proj_np, proj_meta, overwrite=args.overwrite,
                check={t: dict(input=raw_probe[t][0].cpu().numpy(), input_crop=args.crop_bins,
                               output=probe_out[v['name']][t][0], gene=probe_gene,
                               input_desc='model output (float32, before storage cast)')})
            err = doc['taps'][t]['check']['max_rel_err']
            print(f"  {t}/{v['name']}/operators.json written "
                  f"(A @ X @ P reproduces the output, rel err {err:.1e})")

    # ---- embed ----------------------------------------------------------------
    dt = h5py.string_dtype(encoding='utf-8')
    np_dtype = np.float16 if args.dtype == 'float16' else np.float32
    t0, done = time.time(), 0
    n_total = n_dataset + n_missing
    for jn, job in enumerate(jobs, 1):
        n = len(job['names'])
        handles = {}
        for t in taps:
            for v in variants:
                key = (t, v['name'])
                path = out_path(run_dir, t, v['name'], job)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                if os.path.exists(path):
                    with h5py.File(path, 'r') as f:
                        same = (f.attrs.get('config') == configs[key]
                                and f.attrs.get('gene_order_sha1') == job['sha1'])
                        complete = bool(f.attrs.get('complete', False))
                    if not same:
                        if not args.overwrite:
                            raise RuntimeError(f"{path} was made with another config or gene "
                                               f"order; use --overwrite")
                        os.remove(path)
                    elif complete:
                        continue
                f = h5py.File(path, 'a')
                if 'gene_names' not in f:
                    s = shapes[v['name']][t]
                    f.create_dataset(t, shape=(n, *s), dtype=args.dtype, chunks=(1, *s))
                    f.create_dataset('gene_names', data=np.array(job['names'], dtype=object),
                                     dtype=dt)
                    f.create_dataset('valid', data=job['valid'])
                    f.attrs.update({'config': configs[key], 'gene_order_sha1': job['sha1'],
                                    'kind': job['kind'], 'chunk_index': job['chunk'],
                                    'processed_count': 0, 'complete': False, 'n_nonfinite': 0,
                                    'source_one_hot': os.path.abspath(job['one_hot'])})
                handles[key] = f
        if not handles:
            print(f"[{jn}/{len(jobs)}] {job['kind']} chunk {job['chunk']}: complete")
            done += n
            continue

        start = min(int(f.attrs['processed_count']) for f in handles.values())
        print(f"[{jn}/{len(jobs)}] {job['kind']} chunk {job['chunk']}: {n} genes -> "
              f"{len(handles)} tap/variant files" + (f", resuming at {start}" if start else ''))
        try:
            with h5py.File(job['one_hot'], 'r') as src:
                seqs = src['sequences']
                for a in range(start, n, args.batch_size):
                    b = min(a + args.batch_size, n)
                    try:
                        out = embed(seqs[a:b])
                    except torch.cuda.OutOfMemoryError:
                        raise SystemExit(f"CUDA OOM at gene {a} with --batch_size "
                                         f"{args.batch_size}; lower it and rerun (resumes).")
                    for (t, vn), f in handles.items():
                        if a < int(f.attrs['processed_count']):
                            continue
                        arr = out[vn][t].astype(np_dtype)
                        bad = int(arr.size - np.isfinite(arr).sum())
                        if bad:
                            f.attrs['n_nonfinite'] = int(f.attrs['n_nonfinite']) + bad
                        f[t][a:b] = arr
                        f.attrs['processed_count'] = b
                    done += b - a
                    if (a // args.batch_size) % 25 == 0 or b == n:
                        for f in handles.values():
                            f.flush()
                        rate = done / max(time.time() - t0, 1e-9)
                        print(f"    {b}/{n} | {rate:.2f} genes/s | ~"
                              f"{(n_total - done) / max(rate, 1e-9) / 3600:.2f} h left")
            for (t, vn), f in handles.items():
                f.attrs['complete'] = True
                if int(f.attrs['n_nonfinite']):
                    print(f"    WARNING {t}/{vn}: {int(f.attrs['n_nonfinite'])} non-finite "
                          f"values after casting to {args.dtype}; rerun with --dtype float32")
        finally:
            for f in handles.values():
                f.close()
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # ---- verification -----------------------------------------------------------
    bad = 0
    for job in jobs:
        for t in taps:
            for v in variants:
                with h5py.File(out_path(run_dir, t, v['name'], job), 'r') as f:
                    ok = (h5_strings(f['gene_names']) == job['names'] and f.attrs['complete']
                          and f.attrs.get('config') == configs[(t, v['name'])]
                          and f[t].shape[0] == len(job['names']))
                    bad += not ok
    n_files = len(jobs) * len(taps) * len(variants)
    print(f"\nVerified {n_files - bad}/{n_files} embedding files against their chunk "
          f"gene lists" + ("" if not bad else "  <-- PROBLEMS"))
    print(f"P4 ({adapter.name}) COMPLETE -> {run_dir}")
    if bad:
        sys.exit(1)