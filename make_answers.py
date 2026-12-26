"""The reference's 20 best tokens for every position of each sequence, one small file a sequence.

    python -B make_answers.py MANIFEST LOGITS_DIR OUT_DIR

LOGITS_DIR/<id>.npy holds one row of logits a scored token: row t predicts ids[t + 1]. OUT_DIR/<id>.npz gets
ids (int32), top_ids (rows by 20, best first), top_logprobs (float32), logprob (that of ids[t + 1]) and logsumexp
(add it to a log-probability for the logit).
"""
import json
import sys
from pathlib import Path

import numpy as np

K = 20


def best(logits, ids, block=256):
    top, lps, own, lse = [], [], [], []
    for s in range(0, len(logits), block):
        x = np.asarray(logits[s:s + block], dtype=np.float64)
        m = x.max(1, keepdims=True)
        z = m[:, 0] + np.log(np.exp(x - m).sum(1))
        i = np.argpartition(-x, K, axis=1)[:, :K]
        v = np.take_along_axis(x, i, 1)
        o = np.lexsort((i, -v), axis=1)  # equal logits: the lower id first
        i, v = np.take_along_axis(i, o, 1), np.take_along_axis(v, o, 1)
        nxt = np.asarray(ids[s + 1:s + 1 + len(x)])
        top.append(i.astype(np.int32)); lps.append((v - z[:, None]).astype(np.float32))
        own.append((x[np.arange(len(x)), nxt] - z).astype(np.float32)); lse.append(z.astype(np.float32))
    return map(np.concatenate, (top, lps, own, lse))


def main(manifest, logits_dir, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for q in json.loads(Path(manifest).read_text(encoding='utf-8')):
        x = np.load(Path(logits_dir) / f'{q["id"]}.npy', mmap_mode='r')
        if len(x) != len(q['ids']) - 1:
            raise SystemExit(f'{q["id"]}: {len(x)} rows for {len(q["ids"])} ids')
        top, lps, own, lse = best(x, q['ids'])
        np.savez_compressed(out / f'{q["id"]}.npz', ids=np.asarray(q['ids'], np.int32), top_ids=top, top_logprobs=lps, logprob=own, logsumexp=lse)
        print(f'{q["id"]}: {len(top)} rows, NLL {-own.mean():.4f}, top-1 {100 * (top[:, 0] == np.asarray(q["ids"][1:])).mean():.2f}%, '
              f'listed mass {np.exp(lps.astype(np.float64)).sum(1).mean():.4f}, {(out / (q["id"] + ".npz")).stat().st_size} bytes')


if __name__ == '__main__':
    main(*sys.argv[1:])
