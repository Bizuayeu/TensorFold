"""GLM-5.4's text model in float64 (or float32) from its published definition: token ids to logits, and each expert's use.

    python -B glm54_ref.py MODEL_DIR MANIFEST OUT_DIR [--steps N] [--workers W] [--float32]
                           [--cache NAME ...] [--index-inputs]

The definition is transformers' modeling_glm_loop.py (PR #52355 at 253bd4a). MANIFEST is a JSON list of {id, ids}.
OUT_DIR gets <id>.npy (float32, row t predicts ids[t + 1], the last row dropped) and experts.npy
([steps, experts], how many tokens chose each expert). The routed experts are 1.35 TiB, so every sequence goes through a
layer before the next layer is read. With --workers, row blocks and experts go to W threads: set
OPENBLAS_NUM_THREADS=1 then. OUT_DIR/state.npz holds the run after its last whole step: the same command goes on from
there, and the end removes it. Text positions only: with T = H = W, MRoPE is the plain RoPE. No MTP, no vision.
--cache bf16, kv8 or kv4 rounds the KV rows and index keys as that cache would (glm54_ref_kv.py), and none keeps them.
Several names run side by side over one reading of the weights, each with its own OUT_DIR/NAME of the files above.
--index-inputs keeps what every indexer read in the unrounded run, as bf16 bits: OUT_DIR/index/L<layer>-<id>.npy [tokens, hidden].
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's own dir off the path

from glm54_ref_load import TEXT, Checkpoint, attention_weights, bf16_experts, mlp_weights

VOCAB_CHUNK = 8192
ROW_BLOCK = 256
INDEX_NORM_EPS = 1e-6  # GlmLoopIndexer's k_norm
GATE_EPS = 2.0 ** -23  # the gate's F.rms_norm names none: torch computes bf16 in fp32 and takes fp32's epsilon


@dataclass(frozen=True)
class Config:
    """The constants the text model reads from config.json's text_config."""
    layers: int
    dense: int
    prelude: int
    loop: int
    cycles: int
    window: int
    heads: int
    nope: int
    rot: int
    value: int
    latent: int
    theta: float
    eps: float
    index_heads: int
    index_dim: int
    topk: int
    experts: int
    chosen: int
    scale: float

    @classmethod
    def read(cls, root):
        """From MODEL_DIR/config.json; stops on a routing or RoPE form this file does not write out."""
        c = json.loads((Path(root) / 'config.json').read_text(encoding='utf-8'))['text_config']
        want = {'scoring_func': 'sigmoid', 'topk_method': 'noaux_tc', 'n_group': 1, 'norm_topk_prob': True,
                'rope_interleave': True, 'indexer_rope_interleave': True, 'hidden_act': 'silu'}
        off = {k: c[k] for k, v in want.items() if c[k] != v}
        if off or c['rope_parameters']['rope_type'] != 'default' or c['num_key_value_heads'] != c['num_attention_heads']:
            raise ValueError(f'a form this reference does not cover: {off or c["rope_parameters"]}')
        return cls(layers=c['num_hidden_layers'], dense=c['first_k_dense_replace'], prelude=c['loop_prelude_layers'],
                   loop=c['loop_layers'], cycles=c['loop_cycles'], window=c['loop_swa_window'],
                   heads=c['num_attention_heads'], nope=c['qk_nope_head_dim'], rot=c['qk_rope_head_dim'],
                   value=c['v_head_dim'], latent=c['kv_lora_rank'], theta=c['rope_parameters']['rope_theta'],
                   eps=c['rms_norm_eps'], index_heads=c['index_n_heads'], index_dim=c['index_head_dim'],
                   topk=c['index_topk'], experts=c['n_routed_experts'], chosen=c['num_experts_per_tok'],
                   scale=c['routed_scaling_factor'])

    def steps(self):
        """(layer, cycle) in execution order; cycle is None outside the loop."""
        end = self.prelude + self.loop
        return ([(i, None) for i in range(self.prelude)]
                + [(i, c) for c in range(self.cycles) for i in range(self.prelude, end)]
                + [(i, None) for i in range(end, self.layers)])


def blocks(f, n, each):
    """f(slice) for each block of n rows, stacked."""
    return np.concatenate(list(each(lambda r: f(slice(r, min(r + ROW_BLOCK, n))), range(0, n, ROW_BLOCK))))


def rms_norm(x, eps, weight=1.0):
    """x over its root mean square (eps under the root), times the weight."""
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * weight


def rope(x, theta):
    """Adjacent pairs of x [T, ..., rot] turned by position t = 0 .. T - 1."""
    d = x.shape[-1]
    angle = np.arange(len(x))[:, None] * theta ** (-np.arange(0, d, 2) / d)
    angle = angle.reshape((len(x),) + (1,) * (x.ndim - 2) + (d // 2,))
    a, b, out = x[..., 0::2], x[..., 1::2], np.empty_like(x)
    out[..., 0::2] = a * np.cos(angle) - b * np.sin(angle)
    out[..., 1::2] = b * np.cos(angle) + a * np.sin(angle)
    return out


def index_scores(x, q_low, w, cfg, each=map, cache=None):
    """The indexer's score of key s for row t: the heads' w * relu(q . k), summed. [T, T]

    The definition turns q and k by one orthonormal Hadamard before the product; in exact arithmetic q . k is the same, so
    only a cache that rounds k needs it.
    """
    q = (q_low @ w['ix_q'].T).reshape(len(x), cfg.index_heads, cfg.index_dim)
    k = x @ w['ix_k'].T
    k = k - k.mean(axis=1, keepdims=True)
    k = k / np.sqrt((k * k).mean(axis=1, keepdims=True) + INDEX_NORM_EPS) * w['ix_norm'] + w['ix_bias']
    q[..., :cfg.rot] = rope(q[..., :cfg.rot], cfg.theta)
    k[:, :cfg.rot] = rope(k[:, :cfg.rot], cfg.theta)
    k = cache.index_key(k) if cache else k
    head = x @ w['ix_w'].T * (cfg.index_heads * cfg.index_dim) ** -0.5

    def block(r):
        return sum(np.maximum(q[r, h] @ k.T, 0.0) * head[r, h, None] for h in range(cfg.index_heads))
    return blocks(block, len(x), each)


def select(scores, topk):
    """For each row t, the topk best keys among 0 .. t (all of them while t < topk), as a boolean [T, T]."""
    allow = np.tri(len(scores), dtype=bool)
    for t in range(topk, len(scores)):
        allow[t] = False
        allow[t, np.argpartition(-scores[t, :t + 1], topk - 1)[:topk]] = True
    return allow


def window_mask(n, width):
    """Row t sees keys t - width + 1 .. t."""
    return np.tri(n, dtype=bool) & ~np.tri(n, k=-width, dtype=bool)


def expand(latent, k_rot, w, cfg, each=map):
    """Keys [heads, T, nope + rot] and values [heads, T, value] from the cached latent and the shared rotary key."""
    kv = blocks(lambda r: latent[r] @ w['kv_b'].T, len(latent), each)
    kv = kv.reshape(len(latent), cfg.heads, cfg.nope + cfg.value).transpose(1, 0, 2)
    shared = np.broadcast_to(k_rot, (cfg.heads,) + k_rot.shape)
    return np.concatenate([kv[..., :cfg.nope], shared], axis=-1), kv[..., cfg.nope:]


def attention(x, w, cfg, allow=None, first=None, each=map, cache=None):
    """MLA over the selected keys. Returns the output, the selection and this pass's (latent, k_rot).

    allow is the selection to reuse; None runs this layer's indexer. first is cycle 0's (latent, k_rot) of the layer: a
    later cycle attends in one softmax over cycle 0's bank under `allow` and its own bank under the window. cache
    (glm54_ref_kv.py) rounds the rows as an engine's cache does.
    """
    n = len(x)
    q_low = rms_norm(blocks(lambda r: x[r] @ w['q_a'].T, n, each), cfg.eps, w['q_norm'])
    q = blocks(lambda r: q_low[r] @ w['q_b'].T, n, each).reshape(n, cfg.heads, cfg.nope + cfg.rot)
    q[..., cfg.nope:] = rope(q[..., cfg.nope:], cfg.theta)
    kv = x @ w['kv_a'].T
    own = rms_norm(kv[:, :cfg.latent], cfg.eps, w['kv_norm']), rope(kv[:, cfg.latent:], cfg.theta)
    own = cache.row(*own, first is not None) if cache else own
    if allow is None:
        allow = select(index_scores(x, q_low, w, cfg, each, cache), cfg.topk)
    banks = [(own, allow)] if first is None else [(first, allow), (own, window_mask(n, cfg.window))]
    banks = [(*expand(*bank, w, cfg, each), mask) for bank, mask in banks]

    def rows(r):
        """The heads' outputs for a block of rows, over the keys up to its last row in every bank."""
        masked = ~np.concatenate([mask[r, :r.stop] for _, _, mask in banks], axis=1)
        out = np.empty((r.stop - r.start, cfg.heads, cfg.value), dtype=x.dtype)
        for h in range(cfg.heads):
            s = q[r, h] @ np.concatenate([k[h, :r.stop] for k, _, _ in banks]).T * (cfg.nope + cfg.rot) ** -0.5
            np.copyto(s, -np.inf, where=masked)
            s = np.exp(s - s.max(axis=1, keepdims=True))
            out[:, h] = (s / s.sum(axis=1, keepdims=True)) @ np.concatenate([v[h, :r.stop] for _, v, _ in banks])
        return out.reshape(len(out), -1) @ w['o'].T
    return blocks(rows, n, each), allow, own


def mlp(x, gate, up, down):
    """SiLU-gated MLP."""
    g = x @ gate.T
    return (g / (1.0 + np.exp(-g)) * (x @ up.T)) @ down.T


def route(x, weight, bias, cfg):
    """Each row's chosen experts [T, chosen] and their weights: the bias steers the choice, not the weights."""
    score = 1.0 / (1.0 + np.exp(-(x @ weight.T)))
    pick = np.argpartition(-(score + bias), cfg.chosen - 1, axis=1)[:, :cfg.chosen]
    share = np.take_along_axis(score, pick, axis=1)
    return pick, share / (share.sum(axis=1, keepdims=True) + 1e-20) * cfg.scale


def moe(x, ck, layer, expert, cfg, each=map):
    """The shared expert plus the chosen routed ones, and each row's choice."""
    p = f'{TEXT}layers.{layer}.mlp.'
    pick, share = route(x, ck.read(p + 'gate.weight'), ck.read(p + 'gate.e_score_correction_bias'), cfg)
    shared = mlp_weights(ck, p + 'shared_experts.')
    out = blocks(lambda r: mlp(x[r], *shared), len(x), each)

    def routed(e):
        rows, at = np.nonzero(pick == e)
        return rows, mlp(x[rows], *expert(layer, int(e))) * share[rows, at, None]
    for rows, add in each(routed, np.unique(pick)):
        out[rows] += add
    return out, pick


def loop_gate(x, ck, cycle):
    """beta [T, 1] of a cycle, from the cycle's input."""
    p = f'loop_region_gate_1_{cycle}.'
    return 1.0 / (1.0 + np.exp(-(rms_norm(x, GATE_EPS) @ ck.read(p + 'weight').T + ck.read(p + 'bias'))))


def state_key(seqs, cfg, dtype, tag):
    """What a kept state must share with the run that takes it up. `tag` stands for the weights, which are not looked at."""
    return hashlib.sha256(repr((tag, cfg, np.dtype(dtype).name, [[int(t) for t in s] for s in seqs])).encode()).hexdigest()


def save_state(path, key, x, allow, first, gate, uses):
    """The run after len(uses) steps, written beside `path` and moved onto it whole. Masks as bits."""
    z = {'key': key, 'x': x, 'uses': np.array(uses), 'layers': np.array(sorted(first), dtype=np.int64)}
    z |= {f'allow{i}': np.packbits(m) for i, m in enumerate(allow)}
    z |= dict(zip(('enter', 'beta'), gate))
    for layer, kept in first.items():
        for i, (mask, (latent, k_rot)) in enumerate(kept):
            z |= {f'mask{layer}_{i}': np.packbits(mask), f'latent{layer}_{i}': latent, f'rot{layer}_{i}': k_rot}
    part = Path(path).with_suffix('.part.npz')
    np.savez(part, **z)
    os.replace(part, path)


def load_state(path, key, lens):
    """save_state's x, allow, first, gate and uses for sequences of `lens` tokens; ValueError when it is another run's."""
    with np.load(path) as z:
        if str(z['key']) != key:
            raise ValueError(f'{path} is of other ids, constants, dtype, experts or cache: remove it to start over')

        def mask(name, i):
            return np.unpackbits(z[f'{name}{i}'], count=lens[i] ** 2).astype(bool).reshape(lens[i], lens[i])
        first = {int(n): [(mask(f'mask{n}_', i), (z[f'latent{n}_{i}'], z[f'rot{n}_{i}'])) for i in range(len(lens))]
                 for n in z['layers']}
        gate = (z['enter'], z['beta']) if 'beta' in z else ()
        return z['x'], [mask('allow', i) for i in range(len(lens))], first, gate, list(z['uses'])


def run(seqs, ck, cfg, expert=None, steps=None, say=lambda text: None, each=map, state=None, tag='', cache=None, tap=None):
    """The hidden states after the first `steps` steps (default all), before the final norm, and [steps, sequences, experts] uses.

    With `state`, a path, each step ends by keeping the run there, and a file already there is gone on from if it is of the same ids,
    constants, dtype, `cache` and `tag` (a name for `expert`). `cache` names a rounding of glm54_ref_kv.py, one for all sequences or a list of
    one each; None keeps every row as computed. tap(layer, inputs) sees each sequence's input to a layer whose indexer runs.
    """
    expert = expert or bf16_experts(ck)
    lens = [len(ids) for ids in seqs]
    names = cache if isinstance(cache, list) else [cache] * len(seqs)
    cuts, key = np.cumsum(lens)[:-1], state_key(seqs, cfg, ck.dtype, (tag, names))
    caches = [None] * len(seqs)
    if any(names):
        from glm54_ref_kv import CACHES
        caches = [name and CACHES[name] for name in names]
    if state and Path(state).exists():
        x, allow, first, gate, uses = load_state(state, key, lens)
    else:
        x = ck.read(f'{TEXT}embed_tokens.weight', rows=np.concatenate([np.asarray(ids) for ids in seqs]))
        allow, first, gate, uses = [None] * len(seqs), {}, (), []
    for n, (layer, cycle) in list(enumerate(cfg.steps()[:steps]))[len(uses):]:
        t0 = time.monotonic()
        if cycle is not None and layer == cfg.prelude:
            gate = x, loop_gate(x, ck, cycle)
        p = f'{TEXT}layers.{layer}.'
        w = attention_weights(ck, layer)
        h = np.split(rms_norm(x, cfg.eps, ck.read(p + 'input_layernorm.weight')), cuts)
        if cycle:
            kept = first[layer] if cycle < cfg.cycles - 1 else first.pop(layer)
            done = [attention(a, w, cfg, *k, each=each, cache=c) for a, k, c in zip(h, kept, caches, strict=True)]
        else:
            if tap and 'ix_k' in w:
                tap(layer, h)
            done = [attention(a, w, cfg, None if 'ix_k' in w else m, each=each, cache=c)
                    for a, m, c in zip(h, allow, caches, strict=True)]
            allow = [m for _, m, _ in done]  # the coda goes on from cycle 0's last selection
            if cycle == 0:
                first[layer] = [(m, own) for _, m, own in done]
        x = x + np.concatenate([out for out, _, _ in done])
        del w, done  # the attention's weights and the feed-forward's need not be held together
        t1 = time.monotonic()
        h = rms_norm(x, cfg.eps, ck.read(p + 'post_attention_layernorm.weight'))
        if layer < cfg.dense:
            weights = mlp_weights(ck, p + 'mlp.')
            out, pick = blocks(lambda r: mlp(h[r], *weights), len(h), each), np.empty((len(h), 0), dtype=np.int64)
        else:
            out, pick = moe(h, ck, layer, expert, cfg, each)
        x = x + out
        uses.append(np.stack([np.bincount(p.ravel(), minlength=cfg.experts) for p in np.split(pick, cuts)]))
        if cycle is not None and layer == cfg.prelude + cfg.loop - 1:
            (enter, beta), gate = gate, ()
            x = enter + beta * (x - enter)
            say(f'cycle {cycle}: beta {beta.min():.4f} .. {beta.max():.4f}, mean {beta.mean():.4f}')
        if state:
            save_state(state, key, x, allow, first, gate, uses)
        say(f'step {n} layer {layer} cycle {cycle}: attention {t1 - t0:.1f} s, mlp {time.monotonic() - t1:.1f} s,'
            f' experts used {len(np.unique(pick))}, finite {bool(np.isfinite(x).all())}')
    return np.split(x, cuts), np.array(uses)


def logits(x, ck, cfg, each=map):
    """The final norm and lm_head, as float32 rows, in vocab chunks."""
    x = rms_norm(x, cfg.eps, ck.read(f'{TEXT}norm.weight'))
    vocab = ck.shape('lm_head.weight')[0]
    out = np.empty((len(x), vocab), dtype=np.float32)

    def chunk(r):
        out[:, r:r + VOCAB_CHUNK] = x @ ck.read('lm_head.weight', rows=slice(r, r + VOCAB_CHUNK)).T
    for _ in each(chunk, range(0, vocab, VOCAB_CHUNK)):
        pass
    return out


def main(argv=None):
    """See the module's docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument('model_dir')
    ap.add_argument('manifest')
    ap.add_argument('out_dir')
    ap.add_argument('--steps', type=int, help='run only the first N steps, then the head (a timing check)')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--float32', action='store_true')
    ap.add_argument('--cache', nargs='+', choices=('none', 'bf16', 'kv8', 'kv4'), default=['none'],
                    help='round the KV rows and index keys as this cache does; several run side by side')
    ap.add_argument('--index-inputs', action='store_true', help='keep what each indexer reads in the unrounded run')
    a = ap.parse_args(argv)
    if len(set(a.cache)) < len(a.cache):
        ap.error(f'--cache {" ".join(a.cache)}: name each cache once')
    if a.index_inputs and 'none' not in a.cache:
        ap.error('--index-inputs keeps the unrounded run\'s: name none in --cache')
    cfg, out = Config.read(a.model_dir), Path(a.out_dir)
    ck = Checkpoint(a.model_dir, np.float32 if a.float32 else np.float64)
    entries = json.loads(Path(a.manifest).read_text(encoding='utf-8'))
    dirs = [out / name if len(a.cache) > 1 else out for name in a.cache]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    tap = None
    if a.index_inputs:
        from glm54_ref_kv import bf16
        (out / 'index').mkdir(exist_ok=True)

        def tap(layer, inputs):
            for s, x in zip(entries, inputs[a.cache.index('none') * len(entries):]):
                np.save(out / f'index/L{layer}-{s["id"]}.npy', (bf16(x).view(np.uint32) >> 16).astype(np.uint16))
    with ThreadPoolExecutor(a.workers) as pool:
        xs, uses = run([s['ids'] for _ in a.cache for s in entries], ck, cfg, steps=a.steps,
                       say=lambda text: print(text, flush=True), each=pool.map, state=out / 'state.npz', tag='',
                       cache=[None if name == 'none' else name for name in a.cache for _ in entries], tap=tap)
        for i, d in enumerate(dirs):
            own = slice(i * len(entries), (i + 1) * len(entries))
            np.save(d / 'experts.npy', uses[:, own].sum(axis=1))
            for s, x in zip(entries, xs[own]):
                rows = logits(x[:-1], ck, cfg, pool.map)
                if not np.isfinite(rows).all():
                    sys.exit(f'{d.name} {s["id"]}: non-finite logits')
                np.save(d / f'{s["id"]}.npy', rows)
                print(f'{d.name} {s["id"]}: {rows.shape[0]} x {rows.shape[1]} float32', flush=True)
    (out / 'state.npz').unlink()
    return 0


if __name__ == '__main__':
    sys.exit(main())
