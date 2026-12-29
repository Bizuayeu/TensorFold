# TensorFold 1.5.0 with mERNIE's memory

This branch is **a modified copy of [TensorFold](https://github.com/ashhart/TensorFold) 1.5.0**. It is not part of the upstream project and its maintainers do not support it. Please report problems with it to [mERNIE](https://github.com/Bizuayeu/mERNIE/issues).

It adds one thing. ERNIE-5.5-Flash-Preview's six sparse-attention layers can read a memory file together with the conversation, and the engine can write such a file from a prompt. Without `TF_ERNIE55_MEMORY` and `TF_ERNIE55_MEMORY_DUMP` it behaves like 1.5.0.

- **Set it up:** follow [mERNIE's setup guide](https://github.com/Bizuayeu/mERNIE/blob/main/docs/setup.md). The README's installer and release archives give you upstream TensorFold, without the memory. There is no archive of this branch, so build it from source.
- **How it works and what the variables mean:** [How the memory works](https://github.com/Bizuayeu/mERNIE/blob/main/docs/how-it-works.md) and [Tensor memory](https://github.com/Bizuayeu/mERNIE/blob/main/docs/tensor-memory.md).

## Changed files

Changed by Bizuayeu in December 2026, under the same Apache License 2.0 as the rest ([LICENSE](LICENSE), [NOTICE](NOTICE)).

Added:

- `MERNIE.md`
- `zig/src/families/ernie5_5/memory.zig`
- `zig/src/families/ernie5_5/memory_attention.zig`
- `zig/src/native/cuda_ernie_cache_test.zig`
- `zig/tests/cuda/ernie5_5_memory.zig`
- `zig/tests/cuda/ernie5_5_memory_share.zig`

Modified:

- `README.md`, the note at its top
- `zig/build/cuda.zig`
- `zig/kernels/cuda/ernie5_5/hca.cu`
- `zig/src/families/ernie5_5/backend.zig`
- `zig/src/families/ernie5_5/cuda.zig`
- `zig/src/families/ernie5_5/cuda_hca.zig`
- `zig/src/families/ernie5_5/dsa_local.zig`
- `zig/src/families/ernie5_5/follower.zig`
- `zig/src/families/ernie5_5/forward.zig`
- `zig/src/families/ernie5_5/model.zig`
- `zig/src/families/ernie5_5/native.zig`
- `zig/src/families/ernie5_5/snap.zig`
- `zig/src/families/ernie5_5/tp.zig`
- `zig/src/native/cuda_snaps.zig`
- `zig/src/platform/environment_ernie5_5_rules.zig`
- `zig/src/platform/environment_ernie5_5_valid.zig`
- `zig/tests/cuda/ernie5_5_compile.zig`
- `zig/tests/cuda/ernie5_5_layer_dsa.zig`
- `zig/tests/cuda/ernie5_5_layer_dsa_ref.zig`
- `zig/tests/cuda/main.zig`
