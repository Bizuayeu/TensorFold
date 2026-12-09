# GLM-5.3-Flash on CUDA: `ring` and `bi` on each neighbour's own link (`TF_GLM_LINK_GRAPHS`), receipt

Built from `c0e7ec9d41` (this change on main `61f2746d8a`), TP=4 on four GB10s cabled as a switchless ring, each
host linked only to its two neighbours (`runs/`):

| | main, gather (2 arms) | this head, gather (2 arms) | ring + links (4 arms) | bi + links (4 arms) |
|---|---|---|---|---|
| cold prefill 4K (s, median) | 2.593 | 2.571 (×0.992) | 2.813 (×1.085) | 2.505 (×0.966) |
| cold prefill 32K (s, median) | 18.132 | 18.067 (×0.996) | 18.368 (×1.013) | 16.329 (×0.901) |
| cold prefill 64K (s, median) | 36.208 | 35.863 (×0.990) | 36.451 (×1.007) | 32.398 (×0.895) |
| decode, 1 stream (tok/s, median of the arms) | 39.41 | 40.27 | 40.23 | 40.20 |
| decode, 4 concurrent (sum, median of the arms) | 81.88 | 84.39 | 80.31 | 83.37 |
| TTFT, 14-token prompt (ms, median) | 75.3 | 74.4 | 97.7 | 94.1 |
| TTFT, 32-token prompt (ms, median) | 104.6 | 104.1 | 126.9 | 120.5 |

Main runs with `TF_GLM_PREFILL_REDUCE=gather`: on this ring main's default (`split`), its `ring` and its `bi` don't
start (the recipe's "More ranks"; `bi`: `extra/refusals/xbx.txt`), and without the variable `ring` still doesn't
(`rcrx` below). "This head, gather" is the change
with the variable unset. Every arm sets `TF_GLM_PROMPT_TAIL=1`, `TF_GLM_EXPERT_FORM=factored` and
`NCCL_CUMEM_ENABLE=1`; the arms ran main, head, ring, bi twice, then ring, bi twice more, with no heat-cap switch on any
host (`runs/heat-cap.txt`). Cold prefill is two cold requests a length an arm (`prefill_seconds`, `cached_tokens` 0);
decode is 1,024-token prompts and 256 greedy tokens at 1 and 4 streams; TTFT is five 14- and five 32-token prompts an
arm, streamed. Decode doesn't go through the links (they carry the prompt chunks' pieced exchanges): its arms spread
over main 81.7 to 82.0, the head's gather 82.8 to 86.0, ring + links 79.6 to 81.6 and bi + links 79.6 to 84.0 tok/s
at 4 streams. A short prompt is one piece a site, so nothing hides the exchange, and its first token waits on the
links' dependent steps (`earlier/` has where that time goes).

| Check | Result |
|---|---|
| Parity (`runs/ARM-beta.json`, `runs/ARM-cmp.txt`) | 16 greedy raw completions of 4 to 33,143 tokens with `prompt_logprobs` on every prompt row and `"draft": false`: text, `token_sha` and every row's logprob equal main's first arm (`rcm1`) in all 11 others. The lengths end the last 2,048-row chunk on pieces of 119, 121, 122 and 128 rows; prompts of 4 to 53 tokens are one piece. |
| Concurrent and drafted (`runs/ARM-concurrent.txt`, `tools/bench_concurrent.py --alone --serial`, 64 tokens) | In all 12 arms, at 4 streams every concurrent reply equals its request alone (4 of 4, for the code and the chat prompt), and the alone runs, drafts on (33 and 41 drafts accepted), equal `"draft": false`. At 1 stream the alone check has no overlap to compare, as the tool says. Again on ring + links at 256 tokens and 3 reps (`runs/rccr1-concurrent.txt`): 12 of 12 at 4 streams for each prompt, 167 and 146 drafts accepted. |
| GPU checks at TP=4 (`check/`) | `glm-solo-check` (`TF_GLM_CHUNK_SOLO=4096`) and `glm-pair-check`, each on bi + links, ring + links and gather: 8 and 6 prompts, one with a mark at chunk 1, each equal to its twin a chunk a step in the first token, the next window's logits and tokens, the rings' bases and every state byte; every rank PASS. |
| Ring without links (`rcrx`, the head) | The start stops: two ranks' queue pairs toward a neighbour time out in `ibv_modify_qp` (26 and 27 times), then `ncclGroupEnd` reports an unhandled system error, and the others stop with them. |
| Bare `bi` on main (`extra/refusals/xbx.txt`) | The same (the arm ended after 132 s): two ranks' queue pairs time out in `ibv_modify_qp` (30 and 33 times), one rank's `ncclGroupEnd` reports an unhandled system error, and the others stop with it. |

`earlier/0d116cde/` is from `0d116cde04`, this change on main `c6a7778d93` before the rebase onto `61f2746d8a`, which
took only main's pin table: NCCL's collective calls (`NCCL_DEBUG_SUBSYS=COLL`) over a 2,048- and a 4,096-token prompt
on every rank, summed by op, communicator size and type (`nccl-counts.txt`), and `TF_GLM_PROF=1`'s prompt spans
for 14- and 32-token prompts, 20 chunks per mode (`prompt-spans.txt`). A 2,048-row chunk is three pieces at each of 45
layers and 2 exchange sites: per rank, gather makes 270 all-gathers (4 ranks, f32), ring on links 3,240 f32 and 1,620
bf16 broadcasts (2 ranks), bi on links 2,160 and 1,620. At 14 tokens the main stream waits on the links' exchange for
28.4 ms a chunk on bi and 32.1 ms on ring, against 8.8 ms of gather's all-gather.

Tested implementation: the binaries (`binaries.txt`) are built from `c0e7ec9d41`'s tree on main `61f2746d8a`, each with
an empty Zig global cache under `setarch -R`; every one of main's 199 kernel images is among the head's 237, byte-equal
but 2 whose SASS is the same. Test date: 2026-12-09 (`earlier/`: 2026-12-08). Platform: 4 × GB10 (sm_121, 128 GB
shared memory each) over direct RoCE cables, driver 580.178.04, Ubuntu 24.04.5, NCCL 2.30.7. Toolchain: Zig 0.17.0,
nvcc 13.3 (V13.3.73), `-Dsm=121`. Checkpoint: `Bizuayeu/GLM-5.3-Flash-XSFP4` at
`88736f916f8939607fde8a4b881dcae749f7551d`, the `factored` expert form on every serve.

## Extra rows (2026-12-09, `extra/`)

The same binaries and hosts, the same lines in every arm. Main and the head with gather, ring and bi on links, each
twice, in the order main, head, ring, bi: first fresh (`xm1`, `xh1`, `xr1`, `xb1`), then resuming (`xm2`, `xh2`,
`xr2`, `xb2`), with no heat-cap switch on any host.

| | main, gather | this head, gather | ring + links | bi + links |
|---|---|---|---|---|
| decode, 8 concurrent (sum, tok/s: each arm's mean of 3 reps) | 105.04, 106.95 | 107.07, 107.14 | 104.07, 105.15 | 106.47, 106.64 |
| decode, 8 concurrent (a stream, tok/s: each arm's median of the reps' medians) | 12.77, 13.21 | 13.14, 13.25 | 12.77, 12.96 | 13.12, 13.09 |

| Check | Result |
|---|---|
| 8 streams (`runs/ARM-x.json`, `runs/link-and-streams.txt`) | The serve's widest (`--parallel 8`; rank 0 takes "8 streams at once" in every arm). Eight 1,024-token prompts of their own, 256 greedy tokens, drafts off, three reps an arm, each stream's tokens a second from its first chunk to its last. A rep counts only when all eight spans overlap; they overlapped 14.0 to 15.3 s. As at 4 streams, a stream's window can hold the others' prompt passes, which do post on the links. |
| Concurrent and drafted at 8 (`runs/ARM-concurrent.txt`, 64 tokens) | In all 8 arms every concurrent reply equals its request alone (8 of 8, for the code and the chat prompt), and the alone runs, drafts on (41 and 33 drafts accepted), equal `"draft": false`. |
| Resumed against fresh (`runs/xcmp.txt`) | Four prompts of 4,146, 4,473, 8,567 and 35,193 tokens. Fresh: each alone (`cached_tokens` 0). Resumed: first a prefix of it, which `TF_GLM_PROMPT_TAIL=1` keeps at its last chunk start, then the whole prompt, which resumes there (`cached_tokens` 4,096, 4,096, 6,144 and 32,768: tails of 50 rows, one piece; 377; and 2,423 and 2,425, a chunk and more). 64 greedy tokens, drafts off: `token_sha256` in all 8 arms, fresh and resumed, equals main's fresh arm `xm1` for all four. |
| The vote (`refusals/xv1.txt`, `refusals/xv2.txt`, the head) | `bi` on every rank with the links on ranks 0 and 1 alone, and `ring` with the links on every rank but 3: each start stops before the weights, every rank with `TF_GLM_LINK_GRAPHS="…": set on some ranks only; every rank or none` (the files' directory cut here). |

## Scope

`TF_GLM_LINK_GRAPHS` (default unset: off) carries `ring`'s and `bi`'s pieced prompt exchanges on a two-rank
communicator per neighbour. This receipt qualifies, on GB10 at TP=4 over a switchless ring of four: served speed at 1,
4 and 8 streams and exactness of both modes on links against main's gather on the same hosts, fresh and resumed, the
change unset against main, the solo and paired prompt steps on links through the GPU checks, and the refusal when only
some ranks set the variable. It does not qualify links against bare `ring` and `bi` (neither starts here), other GPUs or
world sizes (refused), the server's full output logits (the GLM server offers prompt logprobs; the GPU checks compare
logits), or drafted speed.

## Files

- `runs/`: per arm (`rcm` main, `rch` the head with gather, `rcr` ring on links, `rcb` bi on links), `ARM-beta.json`
  (`tools/beta_bench.py`: the parity replies' hashes and the rows), `ARM-cmp.txt` (`tools/beta_cmp.py` against `rcm1`)
  and `ARM-concurrent.txt` (`tools/bench_concurrent.py`'s cells; `tools/concurrent_sum.py` sums them), and
  `rccr1-concurrent.txt` (ring on links again, 256 tokens and 3 reps); `table.md`
  (`tools/rcpt_table.py`), `link-inits.txt` (each rank's two-rank inits: 2 on links, 0 on gather), `look.txt`,
  `heat-cap.txt` (hosts as ranks).
- `check/`: `CASE-rR.txt`, each rank's engine lines and verdict, for `sb`, `sr`, `sg` (solo on bi, ring, gather) and
  `pb`, `pr`, `pg` (paired).
- `earlier/0d116cde/`: `nccl-counts.txt`, `prompt-spans.txt`.
- `extra/`: `runs/ARM-x.json` (`tools/beta_x.py`: the four prompts' hashes, `cached_tokens` and widths, and the
  8-stream rows), `ARM-concurrent.txt` at 8, `xcmp.txt` (`tools/beta_xcmp.py`), `link-and-streams.txt`, `look.txt`,
  `heat-cap.txt`; `refusals/`: each refused start's engine lines a rank, from its warm-up on (the full logs are mostly
  NCCL's lines).
- `tools/`: the clients above (`bench_concurrent.py` is upstream's), and `link_graphs.py`, which wrote this ring's
  `TF_GLM_LINK_GRAPHS` files.
- `binaries.txt`, `SHA256SUMS`.
