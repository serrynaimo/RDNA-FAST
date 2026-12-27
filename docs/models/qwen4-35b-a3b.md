# Qwen4 35B-A3B

[Qwen's Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): a 35B mixture-of-experts model (256 experts, 8 used
per token plus a shared one, about 3B active) with vision. 30 of its 40 layers are Gated DeltaNet, which keeps a
fixed-size state instead of a cache; the other 10 use sparse attention, where an indexer picks the blocks of the
context each token reads. A table of bigram and trigram embeddings (41 GB in BF16) feeds its second layer.
The recipe runs [UkisAI's Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF), a fine-tune
of it that thinks about half as much and, in UkisAI's benchmarks, scores higher on agentic coding and coding.

**Needs:** RDNA-FAST [v1.2.8](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.8) or later, a 20 GB card, 32 GB
of RAM and 66 GB on an NVMe SSD without NTFS compression. 128k tokens of context and two slots; more than half of the
experts stay in VRAM, the CPU computes the rest from RAM ([expert handoff](../expert-handoff.md)).

## Files

- UkisAI's Swift-Qwen4-35B-A3B Q4_K_XL,
  [part 1](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/blob/main/Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf)
  (24.7 GB, the model). Its part 2 holds the n-gram table in IQ4_NL; the recipe reads the BF16 table instead.
- The n-gram table in BF16:
  [part 3 of Unsloth's BF16](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf)
  (41.0 GB, nothing but the table). Swift's table holds the same bytes as Qwen's, so this is Swift's table at full
  precision. `--ple` loads it from any folder or drive.
- Qwen's own weights, the closest to BF16: Unsloth's UD-Q5_K_M, 27.0 GB
  ([part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf)),
  or the smaller UD-Q4_K_M, 23.7 GB
  ([part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf)),
  with the same command and the same BF16 table ([which file](#what-we-learned)).
- [`mmproj-BF16.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf) (0.9 GB) for
  vision.

## Run

```
set "PATH=C:\TheRock\rocm-10.2\bin;%PATH%"
set LLAMA_MAX_QUEUED=3

llama-server -m Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf --ple Qwen4-35B-A3B-BF16-00003-of-00003.gguf ^
  --mmproj mmproj-BF16.gguf --no-mmproj-offload ^
  -dev ROCm0 -ngl 999 -fa on --jinja --load-mode mmap --gpu-keepalive-ms 2000 ^
  --expert-cache auto --vram-reserve-mib 2048 -ot per_layer_token_embd=CPU ^
  -c 131072 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q4_0 -ctv q4_0 -b 4096 -ub 4096 ^
  --spec-type ngram-map-k4v --spec-draft-n-max 4 ^
  --ctx-checkpoints 8 --checkpoint-min-step 2048 ^
  --cache-ram 0 --cache-disk D:\llama-cache --cache-disk-limit 65536 --cache-disk-checkpoints 4 ^
  --temp 1 --top-p 0.95 --top-k 20 --min-p 0.05 ^
  --reasoning-budget 4096 --reasoning-budget-message "I have thought enough, so I will act on my plan now." ^
  --alias qwen4-35b-a3b --host 0.0.0.0 --port 1234 --api-key-file api-keys.txt
```

`--ple` puts the BF16 n-gram table in place of the model's own; part 2 is not read and need not be on the disk.
The sampling is Qwen's recommendation for thinking mode, with `--min-p 0.05` instead of 0 as a guard against
unlikely tokens at temperature 1. Requests that name no `reasoning_effort` think at `high`, the chat template's default.
UkisAI trained and benchmarked Swift at `xhigh`; name it per request where the longer thinking pays. Not with
`--reasoning-effort` or `--chat-template-kwargs` on the server: the template then rejects every request that turns
thinking off, such as the web UI's titles. A load takes 30-45 s, about 4 s of it for copying the experts
the VRAM cache misses into locked RAM. Every expert-handoff flag is in
[expert-handoff.md](../expert-handoff.md#settings-for-the-best-speed).

## Speed

RX 7900 XT 20 GB, Ryzen 9 7900, 32 GB DDR5, ROCm 10.2, v1.2.6 (build 14057), 14 December 2026: the command above
without `--cache-disk`, with Swift's IQ4_NL table, greedy answers, the best of two fresh starts; the code-edit row is
the status page's Run bench. The BF16 table reads prompts within 4% and answers within 2% of these
([below](#what-we-learned)).

| | |
| --- | ---: |
| 3.8k-token prompt | 2,554 t/s |
| 15k-token prompt | 2,257 t/s |
| 93k-token prompt | 2,155 t/s |
| Answers | 93.9 t/s |
| Answers after a 15k-token prompt, the other slot holding a conversation | 85.6 t/s |
| Code edits that copy the prompt, with n-gram drafting | 354 t/s |
| Two requests at once | 163 t/s together |
| VRAM | 18.6 GB, plus 2.0 GB of pinned buffers in shared memory; nothing spilled |

Without the SSD cache, the two-agent session of the README's [Speed](../../README.md#speed) section takes 49 s, with
prompts at 2,118-2,202 t/s and answers at 90-92 t/s. With the SSD cache on, it takes 52 s against
LM Studio's 114 s.

### Against LM Studio

![Swift Qwen4 35B-A3B against LM Studio (llama.cpp) on an RX 7900 XT](../../media/speed-vs-lmstudio-qwen4.svg)

| | LM Studio | this runtime |
|---|---:|---:|
| **the session, wall-clock** | **114 s** | **52 s** |
| prefill t/s, cold 4k prompt | 924 | 2,026 |
| prefill t/s, 4.3k new tokens at 17k depth | 902 | 2,120 |
| prefill t/s, 4.0k new tokens at 41k depth | 768 | 2,156 |
| decode t/s at 4k depth | 43.5 | 91.3 |
| decode t/s at 17k depth | 42.5 | 90.6 |
| decode t/s at 41k depth | 40.7 | 91.7 |
| decode t/s, code edit that copies the prompt | no option | 354 |

<sub>5 and 14 December 2026. Both run Qwen4 35B-A3B at `-c 131072` with flash attention, a q4_0 KV cache and two
sessions, the best of two runs for each value; this runtime the command above on v1.2.6 with Swift's Q4_K_XL (36.2 GB,
in the tensor types of Unsloth's UD-Q4_K_XL), LM Studio on Unsloth's UD-Q4_K_M of Qwen's weights (35.2 GB). Every
request of the session writes its full token count, so Swift's shorter thinking does not shorten it. LM Studio is its
ROCm llama.cpp runtime 2.86.0 with batch 2048 / 1024 and 30% of the expert layers on the CPU, its fastest setting on
this machine: with fewer the model spills out of VRAM, its MoE expert cache fits in RAM only beside more expert layers
on the CPU, which answer slower, and MTP drafting does not fit in the 32 GB of RAM. The edit row is n-gram drafting,
the best of three edits; LM Studio's settings offer no n-gram drafting.</sub>

## Radeon AI PRO R9700

Not measured: we have no R9700. The settings follow from which of our kernels run on RDNA4 and from the planned
memory use; please report what you see. Use the `gfx120X` package of a
[release](https://github.com/serrynaimo/RDNA-FAST/releases) or build for `gfx1201`.

**The whole model fits into 32 GB, so drop the expert handoff.** In the command above, take out
`--expert-cache auto --vram-reserve-mib 2048` (keep `-ot per_layer_token_embd=CPU`) and replace the cache and drafting
lines with:

```
  -c 131072 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 ^
  --spec-type "draft-mtp,ngram-map-k4v" --spec-draft-n-max 3 --spec-draft-p-min 0.6 ^
```

**v1.2.7 to v1.2.14 cannot start this model with MTP drafting** (`failed to create MTP context`). With those, keep the
`--spec-type ngram-map-k4v --spec-draft-n-max 4` line of the command above.

Planned VRAM with Swift's Q4_K_XL: about 28 GB with MTP drafting, 26.5 GB without. Unsloth's UD-Q5_K_M needs about 2 GB
more, which is tight beside a Windows desktop.

- **Why MTP here and not on 20 GB.** The MTP head lost on the RX 7900 XT because its drafts route to experts that are not
  in VRAM, and the CPU has to compute them. With every expert in VRAM that cost is gone. The head is in Swift's file and
  takes about 1 GB.
- **Why `-ub 2048`.** 4,096 pays on 20 GB because every prompt batch uploads the missing experts. Here nothing is
  uploaded, and the smaller batch saves 2 GB.
- **What does not carry over.** Our sparse-attention kernels are for RDNA3. On RDNA4 Qwen4 computes its attention over
  the whole cache, so expect long prompts to lose speed with depth, unlike in the table above. `--sparse-kv-vram` below
  does nothing there either.

## Long contexts with an 8-bit cache: page the K/V cache

Experimental and off by default; it needs a build newer than v1.2.14.

Each of Qwen4's ten sparse-attention layers reads at most 512 blocks of 4 tokens (and up to 3 single ones) per token,
however long the conversation is. So the K and V rows need not all be in VRAM: with `--sparse-kv-vram N` they live in
RAM, or in a file on the SSD, and N MiB of VRAM hold the blocks in use. The index that picks the blocks stays in VRAM,
0.34 GB at 128k. In the command above, change the cache types and add one flag:

```
  -ctk q8_0 -ctv q8_0 --sparse-kv-vram 320 ^
```

To keep most of it on the SSD instead of in RAM, add two more; the folder has to exist:

```
  --sparse-kv-ram 512 --sparse-kv-dir D:\llama-cache ^
```

RX 7900 XT 20 GB, 26 December 2026, 128k of context with an 8-bit cache, one slot, no drafting, one run each:

| | all in VRAM | 320 MiB, rest in RAM | 640 MiB, rest in RAM | 320 MiB, 512 MiB of RAM, rest on the SSD |
|---|---:|---:|---:|---:|
| prompt to 12k tokens | 2,079 t/s | 2,106 | 2,110 | 2,115 |
| prompt from 12k to 60k | 2,432 t/s | 2,406 | 2,430 | 2,338 |
| prompt from 60k to 120k | 837 t/s | 2,058 | 2,190 | 1,775 |
| answer at 12k | 64.6 t/s | 55.8 | 54.9 | 57.3 |
| answer at 60k | 69.6 t/s | 61.1 | 60.5 | 57.8 |
| answer at 120k | 51.3 t/s | 55.2 | 54.7 | 47.1 |

<sub>Answers are 128 greedy tokens right after the prompt, before the expert cache has adapted to the conversation, so they
are slower than those under [Speed](#speed); compare the columns with each other.</sub>

**Where it works best**

- **An 8-bit cache in conversations beyond about 100k tokens on a 20 GB card.** All in VRAM, the 8-bit cache no longer
  fits from about 105k tokens on: Windows moves part of the VRAM to system RAM, and a batch of 4,096 prompt tokens takes
  14 s instead of 2. Paged, it stays at full speed to the end. What 8 bits gain over 4 on Qwen4 is not measured; on
  [Muse Glimmer 1.5](muse-glimmer-1.5.md) the 4-bit cache costs accuracy.
- **Probably where the cache is far larger than the part in use,** none of it measured yet: contexts beyond 128k,
  several long conversations on one `--kv-unified` pool, and a 16-bit cache (2.7 GB at 128k).

**Where to leave it off**

- **Below about 100k tokens, or with the 4-bit cache of the command above.** The 4-bit cache takes 0.8 GB at 128k and
  fits: on the same day it read the prompt from 60k to 120k at 2,186 t/s. Paging adds 2-3 ms to every answer token,
  because the CPU looks up the blocks for each sparse layer while the GPU waits: up to 60k, answers were 11-17% slower.
- **Other cards and models.** It needs an RDNA3 card (RX 7000), flash attention, K and V of the same type (`f16`, `q8_0`
  or `q4_0`) and, with several slots, `--kv-unified`. Otherwise the server logs the reason and keeps the cache in VRAM.
  RDNA3.5 APUs have the kernels too, but their graphics memory is the same RAM, so nothing is gained there.
  Models without block-sparse attention read their whole cache for every token, so there is nothing to page.
  Conversations with images have not been tested with it.

**How to set it**

- **320 MiB is enough.** 640 MiB made long prompts 6% faster and answers no faster. The least depends on the batch, about
  170 MiB with `-ub 4096` and an 8-bit cache; a smaller value is raised to it. `--expert-cache auto` fills the VRAM this
  frees with experts: 7,208 instead of 6,690 of the 10,240.
- **RAM first, the SSD only when RAM is short.** The whole cache takes 1.5 GB of RAM at 128k with 8 bits, 0.8 GB with 4.
  From the SSD, prompts at 60k-120k were 14% slower than from RAM and answers there 3 ms per token slower.
- **For the SSD, a drive with fast random reads.** Blocks are read in pieces of 4.6 KB: a Crucial P5 Plus read 1,000 of
  them in 5 ms, while a P3 Plus took up to 4.6 ms for a single one after large writes. The file is as large as the whole
  cache and is deleted when the server stops. Use a folder without NTFS compression.

## What we learned

- **Expert handoff makes 128k fit.** Without its n-gram table the Q4_K_XL holds 24.7 GB of weights, more than the
  card has beside 128k of context and two slots. 6,825 of the 10,240 routed experts (67%) stay in VRAM while it
  answers, nearly four layers of them in the part of the compute buffer that only prompt batches use; the CPU computes
  the others from a 9.3 GB copy in locked RAM, which also holds those layers for the prompts. The cache swaps in
  the experts the conversation uses: with
  the UD-IQ4_XS, the VRAM hit rate rose from about 76% to 91% within the first minute.
- **Prompts in batches of 4096 tokens.** Every prompt batch uploads the experts the VRAM cache misses, about 10 GB
  with the UD-Q5_K_M, whatever the batch size, so twice the batch means half the uploads. With the UD-Q5_K_M (build
  13933, 6 December 2026), `-ub 2048` read prompts 42-47% faster than `-ub 1024`: 1,906, 1,976 and 1,972 t/s at 3.8k,
  15k and 93k tokens, against 1,295, 1,381 and 1,389. Answers stayed within 4%. `-ub 4096` made prompts another
  6-16% faster, but its larger compute buffer left 6% fewer experts in VRAM, and answers ran 5-7% slower. Answers use
  a few MiB of that buffer, so v1.2.6 keeps whole layers of experts in the rest; a prompt batch that needs the space
  uploads those layers, and they are back 0.1 s after it. On a Q4_K_XL, `-ub 4096` on v1.2.6 reads prompts
  at 2,573, 2,266 and 2,165 t/s against 2,213, 2,044 and 2,007 at `-ub 2048` on v1.2.5, and answers at 93.9 t/s
  instead of 90.7.
- **Fewer kernels per answer token.** Each of Qwen4's 80 hyper-connection steps per token ran two small Q8_0
  products with a scale, an activation and the mix as separate kernels; v1.2.5 runs them as two. The MoE gate, up and
  GLU now run as one launch beside the expert handoff too (a view of the expert cache had kept them apart). On the
  UD-Q5_K_M, greedy answers went from 81.1 to 85.3 t/s, two requests at once from 131 to 139 t/s, prompts unchanged.
  v1.2.6 runs the shared expert's gate, up and GLU as one Q8_0 kernel and the router with the shared expert's gate as
  one launch: 1,250 kernels per token instead of 1,290, and a Q4_K_XL's greedy answers went from 90.3 to 92.1 t/s.
  On a 3-bit quant whose experts all fit in VRAM, the handoff now reads them in place: answers 10% faster, 8k-token
  prompts 23% faster, with no expert uploads.
- **The n-gram table in BF16.** Swift's file holds the table in IQ4_NL, 72 bytes a row; BF16 takes 256, both well
  under the 4 KB page each read fetches, so a token reads as many pages either way. Run back to back on v1.2.6, the
  BF16 table read prompts at 2,279, 2,187 and 2,112 t/s (3.8k, 15k and 93k tokens) against 2,271, 2,274 and 2,164,
  and answered at 86.6 t/s against 88.4. In daily use its answers are clearly better; the KL divergence on our agent
  text does not show it (0.049 against 0.047).
- **The n-gram table stays on the SSD.** `-ot per_layer_token_embd=CPU` keeps the 41 GB table out of VRAM and RAM,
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
- **UkisAI's fine-tune.** Swift-Qwen4-35B-A3B is Qwen4 35B-A3B trained to drop the thinking that runs long without
  helping: UkisAI reports 54% fewer thinking tokens on Terminal-Bench 2.1 and higher scores on agentic coding, coding
  and math, all at `xhigh`. Its Q4_K_XL has the tensor types of Unsloth's UD-Q4_K_XL. On four tool-calling tasks,
  three runs each, it solved 12 of 12 at `high` and at `xhigh`. Against Qwen's BF16 on our agent text its mean KL
  divergence is 0.049 (the same top token 89.5% of the time), with the fine-tuning counted in.
- **Of Qwen's own weights, UD-Q5_K_M is the closest to BF16.** Against the BF16 on our agent text (8 x 2,048 tokens), the mean KL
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
- **Checked:** tool calls, a turn with a tool result, an image (Unsloth's projector works with the fine-tune), and the
  reasoning efforts `off`, `low` and `high` (the default; `xhigh` is the other level).
- **Vision on the CPU.** `--no-mmproj-offload` keeps the projector in RAM, which leaves the VRAM to the experts and the
  context.
