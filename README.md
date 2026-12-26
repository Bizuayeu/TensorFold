# A numpy reference for GLM-5.4's text model

Token ids in, logits out, from the BF16 checkpoint (`zai-org/GLM-5.4-BF16`). It needs only numpy, and holds one layer in memory at a time. It is written to be read and compared against, not to serve.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B glm54_ref.py GLM-5.4-BF16 texts.json out --float32 --workers 20
```

`texts.json` is a list of `{"id": "a", "ids": [1, 2, 3]}`. `out/a.npy` gets the logits, where row `t` predicts token `t + 1`. The same command goes on from the last whole layer if it was stopped. Leave `--float32` out for float64.

- **The loop**: 106 layer passes over 78 stored layers. In the second cycle a row attends in one softmax over the first cycle's keys, under the same picks, and its own keys of the last 128 tokens. Then the gate blends each cycle's output with its input. Its norm takes epsilon 2^-23.
- **Not in it**: MTP, vision, and the drafters.
- **`--cache bf16|kv8|kv4`** rounds the KV rows as a cache would. It needs `tfq6_trellis.py` from the TFQ repository beside it. Leave the option out for the exact model.

**Checked against** transformers' `modeling_glm_loop.py` (PR #52355 at `253bd4a`) on a synthetic checkpoint: the logits differ by 1.3e-6 of the largest one, for a whole sequence at once and for one token at a time through its cache.

## Answers

`answers/` holds what this reference gives for four texts, to check an engine against without the 1.5 TB: float32, every layer, no rounding in the cache. Each `.npz` has

- `ids`: the token ids, to send as they are;
- `top_ids`, `top_logprobs`: the 20 best tokens for each row, best first. Row `t` predicts token `t + 1`;
- `logprob`: that of the text's own next token;
- `logsumexp`: add it to a log-probability to get the logit.

| File | Text | Rows | NLL | Top-1 | Mass in the 20 |
| --- | --- | --- | --- | --- | --- |
| `en-wikitext2-test` | the start of WikiText-2's test split, CC BY-SA 3.0 | 4,095 | 0.2475 | 92.99% | 0.996 |
| `ja-note-weave` | two Japanese articles from note.com, shared by their author | 4,095 | 1.4357 | 66.08% | 0.957 |
| `code-zig-mlx-batch` | TensorFold's `engines/mlx_tf/src/batch.zig`, Apache-2.0 | 4,095 | 0.6283 | 85.69% | 0.982 |
| `ledger-lookup` | a made-up table, then 184 questions about it | 3,873 | 1.3463 | 68.91% | 0.872 |

**Do not expect equality, or a KL near zero.** This model amplifies rounding, probably where two experts are nearly tied. On the Japanese text, float64 against float32 alone gives a mean KL of 0.0097 and the same best token on 96.0% of rows. A cache in bf16 gives 0.0148 over the first three texts. Compare means over a whole text, not single rows. `make_answers.py` wrote these files from the full logits.

Apache-2.0, as TensorFold.
