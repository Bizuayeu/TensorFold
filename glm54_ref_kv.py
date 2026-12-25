"""What glm54_ref's attention reads back from a cache that rounds its rows.

`bf16` is the cache the engine keeps today. `kv4` is the 4-bit row of FORMAT_TFP6.md 5.4: a latent in 4 bits, a rotary key and
an index key in 8, by the format's own reference (tfq6_trellis.py of the TFQ repository, put beside this file). In
both, a later cycle's own rows stay bf16: the engine keeps only the window's few of them, in a ring.
`kv8` is kv4 with the latent in 8 bits as the rotary key is (584 bytes a row, not 360).
"""
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tfq6_trellis as tfq


def bf16(x):
    """x as binary32, then the nearest bf16 (ties to even), as binary32."""
    u = np.array(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + (u >> 16 & 1)) & 0xFFFF0000).view(np.float32)


def hadamard(x):
    """The definition's orthonormal butterflies over the last axis; its own inverse."""
    n, stride = x.shape[-1], 1
    while stride < n:
        pairs = x.reshape(len(x), -1, 2, stride)
        x = np.stack([pairs[:, :, 0] + pairs[:, :, 1], pairs[:, :, 0] - pairs[:, :, 1]], axis=2).reshape(len(x), n)
        stride *= 2
    return x * n ** -0.5


@dataclass(frozen=True)
class Cache:
    """How a row's latent and turned rotary key come back, a later cycle's (ring), and an index key."""
    latent: Callable
    key: Callable
    ring: tuple = (bf16, bf16)
    index: Callable | None = None

    def row(self, latent, k_rot, later):
        """The row as attention reads it, in the row's dtype."""
        fit = self.ring if later else (self.latent, self.key)
        return tuple(f(v).astype(v.dtype) for f, v in zip(fit, (latent, k_rot)))

    def index_key(self, k):
        """The index key turned back after rounding: it is stored turned by the definition's Hadamard, as the query is."""
        return self.index(k) if self.index else hadamard(self.key(hadamard(k)).astype(k.dtype))


def eight(x):
    """E4M3 codes under the row's power-of-two scale, as the format's keys have."""
    return tfq.tfq6_kv8_segment_ref(bf16(x))


CACHES = {'bf16': Cache(bf16, bf16), 'kv8': Cache(eight, eight), 'kv4': Cache(lambda x: tfq.tfq6_kv4_segment_ref(bf16(x)), eight)}
