# Qwen4 35B-A3B

[Qwen's Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): a 35B mixture-of-experts model (256 experts, 8 used
per token plus a shared one, about 3B active) with vision. 30 of its 40 layers are Gated DeltaNet, which keeps a
fixed-size state instead of a cache; the other 10 use sparse attention, where an indexer picks the blocks of the
context each token reads. A table of bigram and trigram embeddings (11.5 GB) feeds its second layer.

**Needs:** a 20 GB card, 32 GB of RAM and the model on an NVMe SSD without NTFS compression. 128k tokens of context
and two slots; 81% of the experts stay in VRAM, the CPU computes the rest from RAM
([expert handoff](../expert-handoff.md)).

## Files

- Unsloth's UD-IQ4_XS, two parts, 32.0 GB:
  [part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
  (20.5 GB, the model),
  [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf)
  (11.5 GB, the n-gram table). Keep both in one folder and pass the first.
- [`mmproj-BF16.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf) (0.9 GB) for
  vision.

## Run

```
set "PATH=C:\TheRock\rocm-10.2\bin;%PATH%"
set LLAMA_MAX_QUEUED=3

llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mmproj mmproj-BF16.gguf --no-mmproj-offload ^
  -dev ROCm0 -ngl 999 -fa on --jinja --load-mode mmap --gpu-keepalive-ms 2000 ^
  --expert-cache auto --vram-reserve-mib 2048 -ot per_layer_token_embd=CPU ^
  -c 131072 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q4_0 -ctv q4_0 -b 2048 -ub 1024 ^
  --spec-type ngram-map-k4v --spec-draft-n-max 4 ^
  --ctx-checkpoints 8 --checkpoint-min-step 2048 ^
  --cache-ram 0 --cache-disk D:\llama-cache --cache-disk-limit 65536 --cache-disk-checkpoints 4 ^
  --temp 1 --top-p 0.95 --top-k 20 --min-p 0 ^
  --reasoning-budget 4096 --reasoning-budget-message "I have thought enough, so I will act on my plan now." ^
  --alias qwen4-35b-a3b --host 0.0.0.0 --port 1234 --api-key-file api-keys.txt
```

The sampling is Qwen's recommendation for thinking mode. A load takes about 30 s, 2 s of it for copying the experts
the VRAM cache misses into locked RAM. Every expert-handoff flag is in
[expert-handoff.md](../expert-handoff.md#settings-for-the-best-speed).

## Speed

RX 7900 XT 20 GB, Ryzen 9 7900, 32 GB DDR5, ROCm 10.2, greedy answers, 4 December 2026: the command above without
`--cache-disk`, and without `--spec-type` except in the drafting rows (build 13879; the drafting rows on build 13876).

| | |
| --- | ---: |
| 3.8k-token prompt | 1,920 t/s |
| 15k-token prompt | 1,827 t/s |
| 93k-token prompt | 1,761 t/s |
| Answers | 85.8 t/s |
| Answers after a 15k-token prompt, the other slot holding a conversation | 83.3 t/s |
| Answers that copy from the context, with n-gram drafting | 211-219 t/s |
| A summary after a 15k-token prompt, with n-gram drafting | 168 t/s |
| Two requests at once | 138 t/s together |
| VRAM | 18.5 GB, plus 0.75 GB of pinned upload buffers in shared memory; nothing spilled |

## What we learned

- **Expert handoff makes 128k fit.** Without its n-gram table the UD-IQ4_XS holds 20.5 GB of weights, more than the
  card has beside 128k of context and two slots. 8,278 of the 10,240 routed experts (81%) stay in VRAM; the CPU
  computes the others from a 3.1 GB copy in locked RAM. The cache swaps in the experts the conversation uses: in our
  tests the VRAM hit rate rose from about 76% to 91% within the first minute.
- **The n-gram table stays on the SSD.** `-ot per_layer_token_embd=CPU` keeps the 11.5 GB table out of VRAM and RAM,
  and each token reads its rows from the file. Windows ran those reads one at a time on the file's handle, which
  capped prompts near 540 t/s; RDNA-FAST keeps 16 reads in flight per thread.
- **Sparse attention on the matrix cores.** Qwen4 has 16 query heads on 2 KV heads. RDNA-FAST's sparse-attention
  prompt kernel filled its matrix-core tiles for 6 and 12 heads per KV head only, so Qwen4's prompts fell back to dense
  attention over the whole cache; groups of 6 queries by 8 heads now fill the same tiles. With the overlapped reads
  above, 15k-token prompts went from 693 to 1,876 t/s and 93k-token prompts from 666 to 1,970.
- **Two slots, each with its own attention state.** The sparse attention keeps a per-conversation summary of the
  context's blocks. With one shared summary, an answer after a 15k-token prompt ran at 49 t/s while the other slot held
  a conversation, against 74-78 alone. Each slot now keeps its own, and that answer runs at 83 t/s.
- **N-gram drafting, not MTP.** Qwen4's MTP head made answers 23% slower: its 4-token verify batches route to experts
  the VRAM cache misses, so each pass waits for the CPU. `--spec-type ngram-map-k4v` drafts from the context where the
  answer repeats it: copied text 99 to 219 t/s, copied code 87 to 211, a summary after a 15k-token prompt 85 to 168.
  Other answers get no drafts and lose nothing.
- **UD-IQ4_XS is the fastest 4-bit quant here.** On the same build, Unsloth's UD-IQ4_NL ran prompts 16-27% slower and
  answers 3% slower; ggml-org's Q4_K_M (the GGUF Qwen's announcement links) ran prompts 18-30% slower and answers 7%
  slower. Bigger experts leave more of them to the CPU: 81% of UD-IQ4_XS's fit in VRAM, 76% of UD-IQ4_NL's, 72% of
  the Q4_K_M's. Against the BF16 on our agent text (8 x 2,048 tokens), the mean KL divergence is 0.044 for UD-Q4_K_M,
  0.054 for UD-IQ4_NL, 0.066 for UD-IQ4_XS and 0.090 for ggml-org's Q4_K_M (the same top token 90.2%, 89.0%, 87.9%
  and 86.4% of the time): UD-IQ4_XS is faster and closer to BF16 than ggml-org's Q4_K_M, and the slower UD quants are
  closer still. RadixArk's calibrated NVFP4 experts spliced into the UD-IQ4_XS scored 0.071, no better.
- **A race in the expert uploads, fixed.** Long prompts sometimes answered "3333…" after the cache's first swaps: the
  upload engine could reuse ring space that a queued copy had not read yet, once several copies waited behind slow
  reads. RDNA-FAST now waits for the copy that frees the space. Inkling 2 Mini and Swift 1.5 Flash-Next use the same
  engine.
- **The SSD prompt cache keeps the whole state.** An entry holds the attention and indexer caches and the recurrent
  state; the sparse attention rebuilds its block summary from them. A 17-18k-token conversation came back from the
  SSD in 1.0-1.3 s instead of 10-11 s, 2.3 s after a server restart, and a new chat with the same 10k-token system
  prompt started in 0.8 s instead of 6.0 s, with the right answers each time, also when the other slot kept its own
  conversation in the shared pool. Entries are small: 0.36 GB for 18k tokens with three checkpoints, saved in 0.3 s.
  Keep `--no-cache-idle-slots`: without it, every new request saves the idle slot to the SSD and clears it.
- **Checked:** tool calls, a turn with a tool result, an image, and the reasoning efforts `off`, `low` and `high`
  (the default; `xhigh` is the other level).
- **Vision on the CPU.** `--no-mmproj-offload` keeps the projector in RAM, which leaves the VRAM to the experts and the
  context.
