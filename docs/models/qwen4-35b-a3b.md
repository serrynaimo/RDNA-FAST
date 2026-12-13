# Qwen4 35B-A3B

[Qwen's Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): a 35B mixture-of-experts model (256 experts, 8 used
per token plus a shared one, about 3B active) with vision. 30 of its 40 layers are Gated DeltaNet, which keeps a
fixed-size state instead of a cache; the other 10 use sparse attention, where an indexer picks the blocks of the
context each token reads. A table of bigram and trigram embeddings (15.4 GB) feeds its second layer.

**Needs:** a 20 GB card, 32 GB of RAM and the model on an NVMe SSD without NTFS compression. 128k tokens of context
and two slots; more than half of the experts stay in VRAM, the CPU computes the rest from RAM
([expert handoff](../expert-handoff.md)).

## Files

- Unsloth's UD-Q5_K_M, two parts, 42.4 GB:
  [part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf)
  (27.0 GB, the model),
  [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf)
  (15.4 GB, the n-gram table). Keep both in one folder and pass the first.
- Smaller and faster, a little further from BF16: UD-Q4_K_M, 35.2 GB
  ([part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf),
  [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf)),
  with the same command ([which quant](#what-we-learned)).
- [`mmproj-BF16.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf) (0.9 GB) for
  vision.

## Run

```
set "PATH=C:\TheRock\rocm-10.2\bin;%PATH%"
set LLAMA_MAX_QUEUED=3

llama-server -m Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --mmproj mmproj-BF16.gguf --no-mmproj-offload ^
  -dev ROCm0 -ngl 999 -fa on --jinja --load-mode mmap --gpu-keepalive-ms 2000 ^
  --expert-cache auto --vram-reserve-mib 2048 -ot per_layer_token_embd=CPU ^
  -c 131072 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q4_0 -ctv q4_0 -b 2048 -ub 2048 ^
  --spec-type ngram-map-k4v --spec-draft-n-max 4 ^
  --ctx-checkpoints 8 --checkpoint-min-step 2048 ^
  --cache-ram 0 --cache-disk D:\llama-cache --cache-disk-limit 65536 --cache-disk-checkpoints 4 ^
  --temp 1 --top-p 0.95 --top-k 20 --min-p 0.05 ^
  --reasoning-budget 4096 --reasoning-budget-message "I have thought enough, so I will act on my plan now." ^
  --alias qwen4-35b-a3b --host 0.0.0.0 --port 1234 --api-key-file api-keys.txt
```

The sampling is Qwen's recommendation for thinking mode, with `--min-p 0.05` instead of 0 as a guard against
unlikely tokens at temperature 1. A load takes 35-45 s, about 6 s of it for copying the experts
the VRAM cache misses into locked RAM. Every expert-handoff flag is in
[expert-handoff.md](../expert-handoff.md#settings-for-the-best-speed).

## Speed

RX 7900 XT 20 GB, Ryzen 9 7900, 32 GB DDR5, ROCm 10.2, v1.2.5 (build 14048), 13 December 2026: the command above
without `--cache-disk`, greedy answers; the code-edit row is the README's bench at temperature 1, with the SSD cache.

| | |
| --- | ---: |
| 3.8k-token prompt | 1,887 t/s |
| 15k-token prompt | 1,947 t/s |
| 93k-token prompt | 1,952 t/s |
| Answers | 85.3 t/s |
| Answers after a 15k-token prompt, the other slot holding a conversation | 76.8 t/s |
| Code edits that copy the prompt, with n-gram drafting | 261 t/s |
| Two requests at once | 139 t/s together |
| VRAM | 18.5 GB, plus 1.2 GB of pinned buffers in shared memory; nothing spilled |

With the SSD cache on, as in the command, the two-agent session of the README's [Speed](../../README.md#speed)
section takes 57 s, with prompts at 1,748-1,824 t/s and answers at 83-87 t/s; LM Studio takes 114 s with the
smaller UD-Q4_K_M.

## What we learned

- **Expert handoff makes 128k fit.** Without its n-gram table the UD-Q5_K_M holds 27.0 GB of weights, more than the
  card has beside 128k of context and two slots. 5,792 of the 10,240 routed experts (57%) stay in VRAM; the CPU
  computes the others from a 10.2 GB copy in locked RAM. The cache swaps in the experts the conversation uses: with
  the UD-IQ4_XS, the VRAM hit rate rose from about 76% to 91% within the first minute.
- **Prompts in batches of 2048 tokens.** Every prompt batch uploads the experts the VRAM cache misses, about 10 GB
  with the UD-Q5_K_M, whatever the batch size, so twice the batch means half the uploads. With the UD-Q5_K_M (build
  13933, 6 December 2026), `-ub 2048` read prompts 42-47% faster than `-ub 1024`: 1,906, 1,976 and 1,972 t/s at 3.8k,
  15k and 93k tokens, against 1,295, 1,381 and 1,389. Answers stayed within 4%. `-ub 4096` made prompts another
  6-16% faster, but its larger compute buffers left 6% fewer experts in VRAM, and answers ran 5-7% slower.
- **Fewer kernels per answer token.** Each of Qwen4's 80 hyper-connection steps per token ran two small Q8_0
  products with a scale, an activation and the mix as separate kernels; v1.2.5 runs them as two. The MoE gate, up and
  GLU now run as one launch beside the expert handoff too (a view of the expert cache had kept them apart). On the
  UD-Q5_K_M, greedy answers went from 81.1 to 85.3 t/s, two requests at once from 131 to 139 t/s, prompts unchanged.
  On a 3-bit quant whose experts all fit in VRAM, the handoff now reads them in place: answers 10% faster, 8k-token
  prompts 23% faster, with no expert uploads.
- **The n-gram table stays on the SSD.** `-ot per_layer_token_embd=CPU` keeps the 15.4 GB table out of VRAM and RAM,
  and each token reads its rows from the file. Windows ran those reads one at a time on the file's handle, which
  capped prompts near 540 t/s; RDNA-FAST keeps 16 reads in flight per thread.
- **Sparse attention on the matrix cores.** Qwen4 has 16 query heads on 2 KV heads. RDNA-FAST's sparse-attention
  prompt kernel filled its matrix-core tiles for 6 and 12 heads per KV head only, so Qwen4's prompts fell back to dense
  attention over the whole cache; groups of 6 queries by 8 heads now fill the same tiles. With the overlapped reads
  above, the UD-IQ4_XS's 15k-token prompts went from 693 to 1,876 t/s and its 93k-token prompts from 666 to 1,970.
- **Two slots, each with its own attention state.** The sparse attention keeps a per-conversation summary of the
  context's blocks. With one shared summary, an answer after a 15k-token prompt ran at 49 t/s on the UD-IQ4_XS while
  the other slot held a conversation, against 74-78 alone. Each slot now keeps its own, and that answer runs at 83 t/s.
- **N-gram drafting, not MTP.** Qwen4's MTP head made answers 23% slower with 3-token drafts: its 4-token verify
  batches route to experts the VRAM cache misses, so each pass waits for the CPU. Shorter drafts lose too. With 1-token
  drafts, answers at temperature 1 ran 6% slower (80.3 to 75.3 t/s) and prompts 12-17% slower: the head's own experts
  take VRAM, so 62.5% of UD-Q4_K_M's main experts fit instead of 67.5%, and the head also runs over the prompt. 2-token drafts
  were slower still. `--spec-type ngram-map-k4v` drafts from the context where the
  answer repeats it: copied text went from 90 to 201 t/s and copied code from 78 to 184. Answers that repeat nothing
  get no drafts.
- **UD-Q5_K_M is the closest to BF16.** Against the BF16 on our agent text (8 x 2,048 tokens), the mean KL
  divergence is 0.041 for UD-Q5_K_M, 0.044 for UD-Q4_K_M, 0.054 for UD-IQ4_NL, 0.066 for UD-IQ4_XS and 0.090 for
  ggml-org's Q4_K_M, the GGUF Qwen's announcement links (the same top token 90.6%, 90.2%, 89.0%, 87.9% and 86.4% of
  the time). Smaller quants are faster, because bigger experts leave more of them to the CPU: at `-ub 1024`, 58% of
  UD-Q5_K_M's experts fit in VRAM, 68% of UD-Q4_K_M's and 81% of UD-IQ4_XS's. On build 13879, UD-Q5_K_M ran prompts
  16-31% slower than UD-Q4_K_M and answers 3% slower; UD-Q4_K_M ran prompts 7-9% slower than UD-IQ4_XS and answers
  8% slower. On an earlier build, UD-IQ4_NL ran
  prompts 16-27% slower than UD-IQ4_XS and ggml-org's Q4_K_M 18-30% slower, both further from BF16 than UD-Q4_K_M.
  RadixArk's calibrated NVFP4 experts spliced into the UD-IQ4_XS scored 0.071, no better than the UD-IQ4_XS.
- **A race in the expert uploads, fixed.** Long prompts sometimes answered "3333…" after the cache's first swaps: the
  upload engine could reuse ring space that a queued copy had not read yet, once several copies waited behind slow
  reads. RDNA-FAST now waits for the copy that frees the space. Inkling 2 Mini and Swift 1.5 Flash-Next use the same
  engine.
- **The SSD prompt cache keeps the whole state.** An entry holds the attention and indexer caches and the recurrent
  state; the sparse attention rebuilds its block summary from them. With the UD-IQ4_XS, a 17-18k-token conversation
  came back from the SSD in 1.0-1.3 s instead of 10-11 s, 2.3 s after a server restart, and a new chat with the same 10k-token system
  prompt started in 0.8 s instead of 6.0 s, with the right answers each time, also when the other slot kept its own
  conversation in the shared pool. Entries are small: 0.36 GB for 18k tokens with three checkpoints, saved in 0.3 s.
  Keep `--no-cache-idle-slots`: without it, every new request saves the idle slot to the SSD and clears it.
- **Checked:** tool calls, a turn with a tool result, an image, and the reasoning efforts `off`, `low` and `high`
  (the default; `xhigh` is the other level).
- **Vision on the CPU.** `--no-mmproj-offload` keeps the projector in RAM, which leaves the VRAM to the experts and the
  context.
