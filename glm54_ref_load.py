"""GLM-5.4's BF16 checkpoint for the reference: safetensors read directly, tensors by role as float64 or float32."""
# Names from the release headers and transformers' conversion_mapping for glm_loop.
import json
import math
import struct
from pathlib import Path

import numpy as np

TEXT = 'model.language_model.'
DTYPES = {'BF16': np.uint16, 'F32': np.float32}


def from_bf16_bits(bits):
    """bf16 bit patterns (uint16) as float32, exactly."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


class Checkpoint:
    """A model directory read by name through its index. A shard is opened at the first read of one of its tensors, so a
    partial download serves the layers it holds. Tensors come in `dtype`, and the reference computes in what it gets."""

    def __init__(self, root, dtype=np.float64):
        self.root, self.dtype = Path(root), dtype
        text = (self.root / 'model.safetensors.index.json').read_text(encoding='utf-8')
        self.files = json.loads(text)['weight_map']
        self.headers = {}
        self.names_read = set()

    def has(self, name):
        """Whether the checkpoint lists `name`."""
        return name in self.files

    def _entry(self, name):
        shard = self.files[name]
        if shard not in self.headers:
            with open(self.root / shard, 'rb') as fh:
                n = struct.unpack('<Q', fh.read(8))[0]
                self.headers[shard] = (8 + n, json.loads(fh.read(n)))
        base, header = self.headers[shard]
        return self.root / shard, base, header[name]

    def shape(self, name):
        """The tensor's stored shape."""
        return tuple(self._entry(name)[2]['shape'])

    def read(self, name, rows=None):
        """The tensor, or just `rows` of it, widened to the checkpoint's dtype."""
        path, base, t = self._entry(name)
        start, _ = t['data_offsets']
        dtype, shape = DTYPES[t['dtype']], tuple(t['shape'])
        if rows is None:  # one large read: a mapped file comes in small faults, slow over USB
            a = np.fromfile(path, dtype, math.prod(shape), offset=base + start).reshape(shape)
        else:
            a = np.array(np.memmap(path, dtype=dtype, mode='r', offset=base + start, shape=shape)[rows])
        self.names_read.add(name)
        return (from_bf16_bits(a) if t['dtype'] == 'BF16' else a).astype(self.dtype, copy=False)


def attention_weights(ck, layer):
    """A layer's MLA weights by glm54_ref's roles, with the indexer's (ix_*) on the layers that have one."""
    p = f'{TEXT}layers.{layer}.self_attn.'
    names = {'q_a': 'q_a_proj.weight', 'q_norm': 'q_a_layernorm.weight', 'q_b': 'q_b_proj.weight',
             'kv_a': 'kv_a_proj_with_mqa.weight', 'kv_norm': 'kv_a_layernorm.weight', 'kv_b': 'kv_b_proj.weight',
             'o': 'o_proj.weight'}
    if ck.has(p + 'indexer.wk.weight'):
        names.update({'ix_q': 'indexer.wq_b.weight', 'ix_k': 'indexer.wk.weight', 'ix_norm': 'indexer.k_norm.weight',
                      'ix_bias': 'indexer.k_norm.bias', 'ix_w': 'indexer.weights_proj.weight'})
    return {role: ck.read(p + name) for role, name in names.items()}


def mlp_weights(ck, prefix):
    """gate, up and down of a dense MLP, the shared expert or one routed expert."""
    return tuple(ck.read(f'{prefix}{k}_proj.weight') for k in ('gate', 'up', 'down'))


def bf16_experts(ck):
    """The default expert reader: expert e of `layer` from the checkpoint itself."""
    return lambda layer, e: mlp_weights(ck, f'{TEXT}layers.{layer}.mlp.experts.{e}.')
