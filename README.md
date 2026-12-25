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

Apache-2.0, as TensorFold.
