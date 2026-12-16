#!/usr/bin/env python3
"""
extract_regions.py  (needs h5py; run in Colab with Drive mounted, or any env with h5py)

Pulls the sequence around each test gene's window centre out of the one-hot h5 files, so the
biology scripts can run on your Mac without h5py. Saves interp/bio/regions.npz with:
  names   gene names in mapping-CSV order (chunks 18, 19, 20 concatenated)
  wide    uint8 codes (0=A 1=C 2=G 3=T 4=N), centre-10,240 .. centre+10,240 bp (20,480 bp)
  distal  uint8 codes, centre+100,000 .. centre+108,192 bp (8,192 bp; a control far from the gene)
centre = L // 2, the middle of Borzoi's 524,288-bp input (window 128 of the model starts here).

It also prints two checks you should look at before trusting any downstream result:
  1. the CpG observed/expected vs GpC observed/expected ratio (CpG should be strongly depleted in
     mouse DNA, ~0.2-0.3, while GpC is ~1; if not, the channel order is not ACGT);
  2. a GC / CpG profile in 500-bp bins around the centre, overall and split by gene strand
     (needs --genome_csv). A peak at the centre means sequences are TSS-centred. If the + and -
     strand profiles are mirror images of each other, minus-strand genes were NOT reverse-complemented.

Colab:
  from google.colab import drive; drive.mount('/content/drive')
  !python extract_regions.py \
      --onehot_dir "/content/drive/MyDrive/LLM_final_proj/data_chunks/chunk_gene_one_hot_seqs" \
      --mapping_dir "/content/drive/MyDrive/LLM_final_proj/data_chunks/chunk_gene_mappings" \
      --genome_csv "/content/drive/MyDrive/LLM_final_proj/gene_genome_data.csv" \
      --out regions.npz
  (adjust the paths if the shortcut sits somewhere else in your Drive), then download regions.npz
  to ~/thesis_interp/interp/bio/regions.npz on your Mac.
"""
import argparse, os
import numpy as np
import pandas as pd
import h5py

ap = argparse.ArgumentParser()
ap.add_argument('--onehot_dir', required=True)
ap.add_argument('--mapping_dir', required=True)
ap.add_argument('--chunks', default='18,19,20')
ap.add_argument('--genome_csv', default=None, help='gene_genome_data.csv (Gene, Strand); optional, for the strand check')
ap.add_argument('--out', default='regions.npz')
ap.add_argument('--half_wide', type=int, default=10240)
ap.add_argument('--distal_offset', type=int, default=100000)
ap.add_argument('--distal_len', type=int, default=8192)
ap.add_argument('--batch', type=int, default=64)
args = ap.parse_args()


def describe(f):
    items = []
    f.visititems(lambda n, o: items.append((n, o.shape, o.dtype)) if isinstance(o, h5py.Dataset) else None)
    for n, s, d in items:
        print(f'    {n}: shape {s}, dtype {d}')
    return items


def find_seq_dataset(f, items):
    cands = [(n, s) for n, s, d in items if d.kind in 'biuf' and len(s) in (2, 3, 4) and int(np.prod(s)) > 1e6]
    if not cands:
        raise SystemExit('no sequence dataset found; see the listing above')
    n, s = max(cands, key=lambda x: int(np.prod(x[1])))
    if len(s) == 4:                       # e.g. (N, 1, 4, L): drop the singleton axis
        if s[1] == 1 and s[2] == 4:
            return n, 'N14L', int(s[0]), int(s[3])
        if s[1] == 1 and s[3] == 4:
            return n, 'N1L4', int(s[0]), int(s[2])
        raise SystemExit(f'cannot read the 4-D layout of {n} {s}')
    if len(s) == 3:
        if s[2] == 4:
            layout = 'NL4'
        elif s[1] == 4:
            layout = 'N4L'
        else:
            raise SystemExit(f'cannot tell where the 4 base channels are in {n} {s}')
        L = s[1] if layout == 'NL4' else s[2]
    else:
        layout, L = 'NL', s[1]
    return n, layout, int(s[0]), int(L)


def find_names(f, items, N):
    for n, s, d in items:
        if len(s) == 1 and s[0] == N and d.kind in 'SOU':
            vals = f[n][()]
            return n, [v.decode() if isinstance(v, bytes) else str(v) for v in vals]
    return None, None


def to_codes(x, layout):
    if layout == 'NL':
        c = np.asarray(x).astype(np.int16)
        return np.where((c >= 0) & (c <= 3), c, 4).astype(np.uint8)
    x = np.asarray(x, dtype=np.float32)
    if layout == 'N4L':
        x = np.transpose(x, (0, 2, 1))
    mx = x.max(-1)
    code = x.argmax(-1).astype(np.uint8)
    code[(mx < 0.5) | (x.sum(-1) == 0)] = 4          # all-zero or 0.25-each = N
    return code


def read_slice(ds, layout, i0, i1, a, b):
    if layout == 'N14L':
        return ds[i0:i1, 0, :, a:b]
    if layout == 'N1L4':
        return ds[i0:i1, 0, a:b, :]
    if layout == 'NL4':
        return ds[i0:i1, a:b, :]
    if layout == 'N4L':
        return ds[i0:i1, :, a:b]
    return ds[i0:i1, a:b]


names_all, wide_all, distal_all = [], [], []
for c in [int(x) for x in args.chunks.split(',')]:
    path = os.path.join(args.onehot_dir, f'chunk_{c}_gene_one_hot_seqs.h5')
    mp = pd.read_csv(os.path.join(args.mapping_dir, f'chunk_{c}_gene_mapping.csv'))
    col = 'Gene' if 'Gene' in mp.columns else mp.columns[0]
    mnames = mp[col].astype(str).str.strip().tolist()
    print(f'chunk {c}: {path}')
    with h5py.File(path, 'r') as f:
        items = describe(f)
        dsn, layout, N, L = find_seq_dataset(f, items)
        nn, hnames = find_names(f, items, N)
        print(f'  sequence dataset {dsn}, layout {layout}, {N} genes x {L} bp; names dataset: {nn}')
        if N != len(mnames):
            raise SystemExit(f'  {N} sequences but {len(mnames)} genes in the mapping CSV')
        if hnames is not None:
            hnames = [h.strip() for h in hnames]
            if hnames != mnames:
                if sorted(hnames) != sorted(mnames):
                    raise SystemExit('  gene names in the h5 file do not match the mapping CSV')
                print('  h5 order differs from mapping order: reordering to mapping order')
            order = [hnames.index(g) for g in mnames] if hnames != mnames else list(range(N))
        else:
            print('  no names in the h5 file: assuming rows follow the mapping CSV (same as the embeddings)')
            order = list(range(N))
        ctr = L // 2
        w0, w1 = ctr - args.half_wide, ctr + args.half_wide
        d0, d1 = ctr + args.distal_offset, ctr + args.distal_offset + args.distal_len
        assert w0 >= 0 and d1 <= L
        ds = f[dsn]
        W = np.zeros((N, w1 - w0), np.uint8); D = np.zeros((N, d1 - d0), np.uint8)
        for i in range(0, N, args.batch):
            j = min(N, i + args.batch)
            lay = {'N14L': 'N4L', 'N1L4': 'NL4'}.get(layout, layout)
            W[i:j] = to_codes(read_slice(ds, layout, i, j, w0, w1), lay)
            D[i:j] = to_codes(read_slice(ds, layout, i, j, d0, d1), lay)
        W, D = W[order], D[order]
    names_all += mnames; wide_all.append(W); distal_all.append(D)

wide = np.concatenate(wide_all); distal = np.concatenate(distal_all); names = np.array(names_all)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
np.savez_compressed(args.out, names=names, wide=wide, distal=distal, half_wide=args.half_wide)
print(f'saved {args.out}: {len(names)} genes, wide {wide.shape}, distal {distal.shape}')

# ---- check 1: channel order via CpG depletion
def dinuc_oe(S, a, b):
    ok = (S[:, :-1] < 4) & (S[:, 1:] < 4)
    n_ab = ((S[:, :-1] == a) & (S[:, 1:] == b) & ok).sum()
    n = ok.sum(); fa = (S == a).mean(); fb = (S == b).mean()
    return n_ab / (n * fa * fb + 1e-9)
print(f'N fraction: {(wide == 4).mean():.4f};  base freq A C G T = '
      + ' '.join(f'{(wide == k).mean():.3f}' for k in range(4)))
print(f'CpG obs/exp {dinuc_oe(wide, 1, 2):.2f}  vs  GpC obs/exp {dinuc_oe(wide, 2, 1):.2f}  '
      '(expect CpG ~0.2-0.4 and GpC ~0.8-1.1 if channels are ACGT)')

# ---- check 2: GC / CpG profile around the centre, by strand
bins = np.arange(0, wide.shape[1] + 1, 500)
def profile(S):
    gc, cg = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        s = S[:, a:b]; ok = s < 4
        gc.append(((s == 1) | (s == 2)).sum() / max(ok.sum(), 1))
        cg.append(dinuc_oe(s, 1, 2))
    return np.array(gc), np.array(cg)
pos_kb = (bins[:-1] + 250 - args.half_wide) / 1000
rows = {'pos_kb': pos_kb}
rows['gc_all'], rows['cpg_oe_all'] = profile(wide)
if args.genome_csv:
    gg = pd.read_csv(args.genome_csv)
    strand = dict(zip(gg['Gene'].astype(str).str.strip(), gg['Strand'].astype(str).str.strip()))
    st = np.array([strand.get(g, '?') for g in names])
    print(f'strand known for {(st != "?").sum()} / {len(st)} genes (+ {(st == "+").sum()}, - {(st == "-").sum()})')
    for s, lab in (('+', 'plus'), ('-', 'minus')):
        if (st == s).sum() > 20:
            rows[f'gc_{lab}'], rows[f'cpg_oe_{lab}'] = profile(wide[st == s])
prof = pd.DataFrame(rows)
prof_path = os.path.splitext(args.out)[0] + '_centre_profile.csv'
prof.to_csv(prof_path, index=False)
pd.set_option('display.width', 200)
print('\nGC and CpG o/e in 500-bp bins around the centre (pos_kb = bin centre relative to window centre):')
print(prof.iloc[::2].round(3).to_string(index=False))
if 'gc_plus' in rows and 'gc_minus' in rows:
    a, b = rows['gc_plus'], rows['gc_minus']
    r_same = np.corrcoef(a - a.mean(), b - b.mean())[0, 1]
    r_mirror = np.corrcoef(a - a.mean(), b[::-1] - b.mean())[0, 1]
    print(f'\n+ vs - strand GC profile: correlation as-is {r_same:+.2f}, mirrored {r_mirror:+.2f}')
    print('  as-is clearly higher  -> minus-strand genes were reverse-complemented (strand-oriented)')
    print('  mirrored clearly higher -> sequences are in genome orientation (not reverse-complemented)')
    print('  similar               -> profile is symmetric; this check cannot tell')
print('saved', prof_path)
