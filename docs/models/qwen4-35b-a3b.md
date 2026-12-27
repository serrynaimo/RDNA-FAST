# Qwen4 35B-A3B

[Qwen's Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): a 35B mixture-of-experts model (256 experts, 8 used
per token, about 3B active) with vision and the fastest long prompts here. The recipe runs
[UkisAI's Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF), a fine-tune that thinks about
half as much and, in UkisAI's benchmarks, scores higher on coding and agentic coding.

**Needs:** RDNA-FAST [v1.2.8](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.8) or later, a 20 GB card,
32 GB of RAM and 66 GB on an NVMe SSD without NTFS compression. Two thirds of the experts stay in VRAM, the CPU
computes the rest from RAM ([expert handoff](../expert-handoff.md)).

## Files

- Swift-Qwen4-35B-A3B Q4_K_XL,
  [part 1](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/blob/main/Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf)
  (24.7 GB). Part 2 is not needed: it holds a smaller version of the next file.
- The model's n-gram table in BF16,
  [part 3 of Unsloth's BF16](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf)
  (41.0 GB). It stays on the SSD.
- [`mmproj-BF16.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf) (0.9 GB) for
  vision.

For Qwen's own weights, use Unsloth's
[UD-Q5_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf)
(27.0 GB, the closest to BF16) or
[UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf)
(23.7 GB, faster) with the same command and table.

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

- **Reasoning:** without a `reasoning_effort` in the request the model thinks at `high`; UkisAI trained Swift at
  `xhigh`. Set it per request, not on the server: otherwise requests that turn thinking off are rejected.
- **Sampling:** Qwen's recommendation, with `--min-p 0.05` as a guard against unlikely tokens.

A load takes 30-45 s. The expert-handoff flags are explained in
[expert-handoff.md](../expert-handoff.md#settings-for-the-best-speed).

## Speed

RX 7900 XT 20 GB, Ryzen 9 7900, 32 GB DDR5, ROCm 10.2, v1.2.6, 14 December 2026, greedy answers, with the table of part
2 (the BF16 table is within 4%).

| | |
| --- | ---: |
| 3.8k / 15k / 93k-token prompt | 2,554 / 2,257 / 2,155 t/s |
| Answers | 93.9 t/s |
| Answers after a 15k-token prompt, the other slot holding a conversation | 85.6 t/s |
| Code edits that copy the prompt | 354 t/s |
| Two requests at once | 163 t/s together |
| VRAM | 18.6 GB |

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

<sub>The two-agent session of the README's [Speed](../../README.md#speed) section, 5 and 14 December 2026, the best of two
runs. Both at `-c 131072` with flash attention, a q4_0 KV cache and two sessions. This runtime: v1.2.6 with Swift's
Q4_K_XL. LM Studio: ROCm llama.cpp runtime 2.86.0 with Unsloth's UD-Q4_K_M, batch 2048 / 1024 and 30% of the expert layers
on the CPU, its fastest setting on this machine. Both write the same number of tokens.</sub>

## Radeon AI PRO R9700

Not measured: we have no R9700, so please report what you see. Use the `gfx120X` package of a
[release](https://github.com/serrynaimo/RDNA-FAST/releases).

**The whole model fits into 32 GB, so drop the expert handoff.** Take out
`--expert-cache auto --vram-reserve-mib 2048`, keep `-ot per_layer_token_embd=CPU`, and replace the cache and drafting
lines with:

```
  -c 131072 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 ^
  --spec-type "draft-mtp,ngram-map-k4v" --spec-draft-n-max 3 --spec-draft-p-min 0.6 ^
```

MTP drafting needs a release after v1.2.14. Until then keep the `--spec-type` line of the command above.

Planned VRAM: about 28 GB with MTP drafting, 26.5 GB without.

- **Why MTP here.** Its drafts use experts that a 20 GB card has to leave to the CPU. Here all of them are in VRAM.
- **Why `-ub 2048`.** No experts have to be uploaded, so larger batches should gain nothing, and 2 GB of VRAM stay
  free.
- **Worth a try: our sparse attention.** `set ROCMFPX_RDNA4_KERNELS=1` (releases after v1.2.14) runs it on RDNA4's
  matrix cores. Without it, long prompts lose speed with depth. It has never run on an RDNA4 card.

## Long contexts with an 8-bit cache: page the K/V cache

Experimental, off by default, in releases after v1.2.14. Qwen4 reads at most about 2,050 tokens of the context per
layer and token, so the rest of the K/V cache can live in RAM: `--sparse-kv-vram N` keeps the parts in use in N MiB of
VRAM. Change the cache types and add the flag:

```
  -ctk q8_0 -ctv q8_0 --sparse-kv-vram 320 ^
```

To keep most of it on the SSD instead, add (the folder has to exist):

```
  --sparse-kv-ram 512 --sparse-kv-dir D:\llama-cache ^
```

RX 7900 XT 20 GB, 26 December 2026, 128k of context with an 8-bit cache, one slot, no drafting, one run each:

| | all in VRAM | rest in RAM | rest on the SSD |
|---|---:|---:|---:|
| prompt to 12k tokens | 2,079 t/s | 2,106 | 2,115 |
| prompt from 12k to 60k | 2,432 t/s | 2,406 | 2,338 |
| prompt from 60k to 120k | 837 t/s | 2,058 | 1,775 |
| answer at 12k | 64.6 t/s | 55.8 | 57.3 |
| answer at 60k | 69.6 t/s | 61.1 | 57.8 |
| answer at 120k | 51.3 t/s | 55.2 | 47.1 |

- **Use it for an 8-bit cache in conversations beyond about 100k tokens** on a 20 GB card. From there on the cache no
  longer fits into VRAM, and without paging prompts run at less than half the speed. It should also help with contexts
  beyond 128k and with several long conversations at once; we have not measured those.
- **Leave it off below 100k tokens or with the 4-bit cache** of the command above, which fits as it is. Paging makes
  answers 11-17% slower there.
- **320 MiB is enough.** Twice as much made long prompts 6% faster and answers no faster. The cache takes 1.5 GB of RAM
  at 128k with 8 bits.
- **Prefer RAM.** Use the SSD only when RAM is short, on a drive with fast random reads and without NTFS compression.
- **RDNA3 cards, or RDNA4 with the switch above.** It needs flash attention, K and V of the same type and, with several
  slots, `--kv-unified`; the log says why when it stays off. Not tested with images.

## What we learned

- **The expert cache learns.** 6,825 of the 10,240 experts (67%) stay in VRAM. The cache swaps in the ones the
  conversation uses: with the UD-IQ4_XS its hit rate rose from about 76% to 91% within the first minute.
- **Large prompt batches pay.** Every batch uploads the experts the VRAM misses, whatever its size, so `-ub 4096` reads
  prompts 6-16% faster than 2048.
- **The BF16 table gives better answers in daily use** than the smaller one in part 2, at nearly the same speed. The KL
  divergence does not show it.
- **N-gram drafting, not MTP.** On 20 GB, MTP drafts wait for experts on the CPU and made answers 6-23% slower. N-gram
  drafting doubles the speed of copied text and costs nothing elsewhere.
- **Tool calls are reliable.** Swift solved 12 of 12 runs of four tool-calling tasks at `high` and at `xhigh`.
- **Closest to BF16:** UD-Q5_K_M with a mean KL divergence of 0.041 on our agent text, then UD-Q4_K_M with 0.044 and
  UD-IQ4_XS with 0.066. UD-Q5_K_M reads prompts 16-31% slower than UD-Q4_K_M and answers 3% slower.
- **Conversations come back fast.** A 17k-token conversation returns from the SSD in about 1 s instead of 10, and in
  2.3 s after a server restart. Keep `--no-cache-idle-slots`: without it, every request saves the idle slot to the SSD
  and clears it.
