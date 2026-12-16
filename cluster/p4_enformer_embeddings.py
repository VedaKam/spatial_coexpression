#!/usr/bin/env python3
"""
P4 (Enformer) - gene embeddings via enformer-pytorch (lucidrains).

Enformer trunk: stem + conv tower (1 bp -> 128 bp, 1536 dims) -> 11 transformer
blocks -> crop to 896 bins -> pointwise conv (1536 -> 3072) -> heads. There is
no decoder; the transformer output is the last layer before the model starts
cropping and projecting to its heads.

  --layers last             (default) transformer_block_10, as in the earlier run
  --layers=6,8,-1          any blocks (use = when a value starts with -); --list_layers prints them
  --layers last,final_embedding
                            also store the 3072-dim embedding the heads read
                            (cropped to 896 bins; final bin 448 = tower bin 768,
                            so both taps are centered on the same TSS bin)

use_tf_gamma: the official weights ship TF positional gammas that exist only
for 1,536 bins (196,608 bp). enformer_pytorch.from_pretrained enables them
only for the exact name 'EleutherAI/enformer-official-rough', so a local copy
of the weights silently runs without them. This script sets the flag on
every attention module itself and logs the state the model actually holds.
--tf_gamma auto turns it on exactly when the window is 196,608 bp.

Output: no crop by default, every position is kept. At 196,608 bp that is
(1,536 positions x 1,536 channels) per gene per block, 4.7 MB at fp16;
final_embedding is (896 x 3,072), already cropped by the model itself.

Default --variants full,pool2,proj768,pool2_proj1024 (20,000 genes, fp16):
  full     1,536 x 1,536    94 GB on disk
  pool2      768 x 1,536    47 GB   256 bp per position, all channels
  proj768  1,536 x   768    47 GB   128 bp per position, random 1536 -> 768
  pool2_proj1024
             768 x 1,024    31 GB   256 bp per position, random 1536 -> 1024

    python p4_enformer_embeddings.py --chunk_folder CHUNKS --output_folder EMB
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_common import Adapter, StopForward, run

OFFICIAL_SEQ_LEN = 196_608


class EnformerAdapter(Adapter):
    name = 'enformer'
    bin_size = 128
    default_seq_len = OFFICIAL_SEQ_LEN
    default_variants = 'full,pool2,proj768,pool2_proj1024'
    packages = ('enformer_pytorch', 'transformers', 'einops')

    def add_args(self, p):
        p.add_argument('--weights', default='EleutherAI/enformer-official-rough',
                       help='Hugging Face id or local directory')
        p.add_argument('--tf_gamma', choices=['auto', 'on', 'off'], default='auto')

    def check_seq_len(self, L):
        if L % self.bin_size:
            raise ValueError(f"Enformer needs a window that is a multiple of {self.bin_size} bp")

    def load(self, args, device):
        from enformer_pytorch import Enformer
        from enformer_pytorch.modeling_enformer import Attention
        tf = {'on': True, 'off': False}.get(args.tf_gamma, args.seq_len == OFFICIAL_SEQ_LEN)
        if tf and args.seq_len != OFFICIAL_SEQ_LEN:
            raise ValueError(f"TF gammas exist only for {OFFICIAL_SEQ_LEN} bp windows")
        if not tf and args.seq_len == OFFICIAL_SEQ_LEN:
            print("  WARNING: tf_gamma off at the official window; outputs will differ "
                  "from the original model")
        print(f"Loading Enformer: {args.weights}")
        self.model = Enformer.from_pretrained(args.weights).to(device).eval()
        attn = [m for m in self.model.modules() if isinstance(m, Attention)]
        for m in attn:
            m.use_tf_gamma = tf
        n_on = sum(bool(m.use_tf_gamma) for m in attn)
        print(f"  use_tf_gamma={tf} on {n_on if tf else len(attn) - n_on} of "
              f"{len(attn)} attention modules")
        self.tf_gamma, self.args = tf, args
        self.blocks = [f'transformer_block_{k}' for k in range(len(self.model.transformer))]
        self.cache, self.wanted, self.stop_at = {}, set(), None
        for k, block in enumerate(self.model.transformer):
            block.register_forward_hook(self._hook(self.blocks[k], k))
        self.model.final_pointwise.register_forward_hook(self._hook('final_embedding', None))

    def _hook(self, name, k):
        def hook(_mod, _inp, out):
            if name in self.wanted:
                self.cache[name] = out.detach()      # (B, positions, dim)
            if k is not None and k == self.stop_at:
                raise StopForward
        return hook

    def block_taps(self):
        return self.blocks

    def extra_taps(self):
        return {'final_embedding': '3072-dim, cropped to 896 bins, what the heads read'}

    def forward(self, x, taps):
        self.cache.clear()
        self.wanted = set(taps)
        need_final = 'final_embedding' in taps
        if need_final and x.shape[-1] // self.bin_size < self.model.target_length:
            raise ValueError("final_embedding needs >= 896 bins (114,688 bp)")
        self.stop_at = None if need_final else max(self.blocks.index(t) for t in taps)
        try:
            self.model(x.permute(0, 2, 1), return_only_embeddings=True)   # wants (B, L, 4)
        except StopForward:
            pass
        out = {t: self.cache[t] for t in taps}
        self.cache.clear()
        return out

    def describe(self):
        return {'weights': self.args.weights, 'tf_gamma': self.tf_gamma}


if __name__ == '__main__':
    run(EnformerAdapter())
