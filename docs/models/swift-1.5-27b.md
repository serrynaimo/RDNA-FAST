# Swift 1.5 27B

[UkisAI's Swift 1.5](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b), a fine-tune of Qwen3.8-27B: a dense 27B
model with its own multi-token-prediction (MTP) head and vision. Our default for agent work: the fastest model here,
tested the longest, with the most reliable tool calls.

**Needs:** RDNA-FAST [v1.2.8](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.8) or later and a 20 GB card (RX
7900 XT, RX 7900 XTX, Radeon PRO W7800 and up). The whole model and 96k tokens of context stay in VRAM.

## Files

- [`Swift-1.5-Qwen3.8-27B-IQ4_XS.gguf`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/blob/main/Swift-1.5-Qwen3.8-27B-IQ4_XS.gguf)
  (15.5 GB). Against the model's Q8_0 it picks the same top token 93.5% of the time (mean KL divergence 0.021,
  wikitext-2).
- [`mmproj-Qwen3.8-27B-BF16.gguf`](https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF/blob/main/mmproj-Qwen3.8-27B-BF16.gguf),
  the base model's vision projector.

Alternative: our ROCmFPX quant of the same model, `Swift-1.5-Qwen3.8-27B-ROCmFP4-FP6` (16.1 GB). Prompts run about 2%
faster, at 92.8% the same top token (KL divergence 0.026):
[recipe and tensor policy](../rocmfpx/swift-1.5-qwen3.8-27b-rocmfp4-fp6.md).

## Run

```
set "PATH=C:\TheRock\rocm-10.2\bin;%PATH%"
set GGML_CUDA_NO_PINNED=1
set LLAMA_MAX_QUEUED=3
set ROCMFPX_DRAFT_VOCAB=24576

llama-server -m Swift-1.5-Qwen3.8-27B-IQ4_XS.gguf --mmproj mmproj-Qwen3.8-27B-BF16.gguf ^
  -dev ROCm0 -ngl 999 -fa on --jinja --load-mode dio --gpu-keepalive-ms 2000 ^
  -c 98304 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 -b 2048 -ub 2048 --no-mmproj-offload ^
  --ctx-checkpoints 8 --checkpoint-min-step 2048 ^
  --cache-ram 0 --cache-disk D:\llama-cache --cache-disk-limit 65536 --cache-disk-checkpoints 4 ^
  --spec-type "draft-mtp,ngram-map-k4v" --spec-draft-n-max 4 --spec-draft-p-min 0.60 ^
  --chat-template-kwargs "{\"reasoning_effort\":\"low\"}" ^
  --reasoning-budget 4096 --reasoning-budget-message "I have thought enough, so I will act on my plan now." ^
  --reasoning-preserve --temp 1 ^
  --alias qwen/qwen3.8-27b --host 0.0.0.0 --port 1234 --api-key-file api-keys.txt
```

Every flag and variable is explained in [FLAGS.md](../FLAGS.md).

## Speed

RX 7900 XT 20 GB, ROCm 10.2, the command above, 3 December 2026 (v1.1.0), the session of the README's
[Speed](../../README.md#speed) section, best of four runs. LM Studio ran the same IQ4_XS at `-c 98304` on its ROCm
llama.cpp runtime 2.69.0 with MTP drafting, flash attention, a q4_0 KV cache, two sessions and batch 2048 / 1024, best
of two runs.

| | |
| --- | ---: |
| Two-agent session (4k to 41k tokens, 14 requests) | 88 s (LM Studio: 130 s) |
| Prompts at 4k / 17k / 41k depth | 1,052 / 926 / 725 t/s (LM Studio: 738 / 705 / 543) |
| Answers at 4k / 17k / 41k depth | 75.3 / 73.3 / 71.1 t/s (LM Studio: 48.6 / 56.1 / 49.2) |
| Code edit that copies the prompt | 322 t/s |
| Answers, prose / code (peak) | 67.9 / 104.1 t/s |

The same session with each quant we tested:

| quant | size | session | session, LM Studio | prompts t/s at 4k / 17k / 41k | answers t/s at 4k / 17k / 41k | code edit t/s |
|---|---:|---:|---:|---:|---:|---:|
| [Q4_K_M](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/blob/main/Swift-1.5-Qwen3.8-27B-Q4_K_M.gguf)\* | 17.4 GB | 146.8 s | 1,211 s (spill) | 408 / 548 / 431 | 50.6 / 50.8 / 48.2 | 238 |
| [Q4_K_S](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/blob/main/Swift-1.5-Qwen3.8-27B-Q4_K_S.gguf) | 16.4 GB | 112.6 s | 1,139 s (spill) | 889 / 769 / 616 | 49.2 / 51.7 / 48.8 | 247 |
| [IQ4_XS](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/blob/main/Swift-1.5-Qwen3.8-27B-IQ4_XS.gguf) | 15.5 GB | 87.9 s | 130.1 s | 1,052 / 926 / 725 | 75.3 / 73.3 / 71.1 | 322 |

<sub>\* At 64k (`-c 65536`) and `-ub 512`: the smaller context and prompt batches keep Q4_K_M's spill into system RAM
down while staying above Hermes' 64,000-token minimum. The other quants ran at 96k with `-ub 1024`, IQ4_XS at `-ub 2048`
since. The better of two runs (IQ4_XS: best of four runs of v1.1.0, Q4_K_M: one). LM Studio's Q4_K_S and Q4_K_M (runtime
2.64.0) sit at the edge of the card's memory and read every prompt again in full.</sub>

## Radeon AI PRO R9700

Not measured: we have no R9700. The settings follow from which of our kernels run on RDNA4 and from the planned
memory use; please report what you see. Use the `gfx120X` package of a
[release](https://github.com/serrynaimo/RDNA-FAST/releases) or build for `gfx1201`.

**Take the
[Q4_K_M](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/blob/main/Swift-1.5-Qwen3.8-27B-Q4_K_M.gguf)
(17.4 GB) here, not the IQ4_XS**, with 128k of context and an 8-bit KV cache:

```
llama-server -m Swift-1.5-Qwen3.8-27B-Q4_K_M.gguf --mmproj mmproj-Qwen3.8-27B-BF16.gguf ^
  ...
  -c 131072 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -b 2048 -ub 2048 ^
```

The other lines stay as above, without `--no-mmproj-offload`: the vision projector fits on the card, and images answer
sooner. Planned VRAM: about 23.5 GB, plus about 1.6 GB for the projector.

- **Why Q4_K_M.** MTP checks up to 5 tokens at once. From 3 tokens on, RDNA4 has a matrix-core kernel for Q4_K, tuned on
  an RX 9070 XT, and none for IQ4_XS. Q4_K_M lost on the RX 7900 XT because it spilled out of the 20 GB.
- **More accuracy for some speed:**
  [Q5_K_M](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/blob/main/Swift-1.5-Qwen3.8-27B-Q5_K_M.gguf)
  (20.9 GB) uses the same kernel and still fits.
- **What does not carry over.** Our 16-bit prompt kernel is for RDNA3; prompts run on llama.cpp's 8-bit kernel with its
  RDNA4 tuning.
- **Worth a try:** `set ROCMFPX_FP8_GEMM=1` sends prompts through RDNA4's FP8 matrix cores. It has never run on an RDNA4
  card and costs a little accuracy ([flags](../FLAGS.md#environment-variables)).

## What we learned

- **IQ4_XS over K-quants.** On AMD cards the IQ quants are smaller than K-quants of similar quality and decode faster:
  IQ4_XS decodes about 40% faster than Q4_K_M and leaves room for the context.
- **MTP plus n-gram drafting.** The MTP head drafts every answer; where an answer repeats text from the prompt, as code
  edits do, n-gram drafting copies it in long runs (up to 5x faster). Keep `ROCMFPX_DRAFT_VOCAB=24576`: the draft
  ranks only the most used part of the vocabulary, which makes each draft step cheaper.
- **Reasoning effort low.** On 26 replayed chief-of-staff agent turns, `low` passed 25 and medium or xhigh did no
  better, at more thinking per reply (the template's default, xhigh, took three times as long on routine tasks).
  Don't switch thinking off: without it the model made real errors on simple tasks. The reasoning budget stops the
  rare reply that thinks for thousands of tokens.
- **Temperature 1.** Qwen3.8's answers get worse at greedy sampling; keep `--temp 1`.
- **Vision on the CPU.** `--no-mmproj-offload` keeps the projector off the card, which leaves about 1.6 GB of VRAM to
  the context. An image then takes 7-12 s to the first token instead of 3-5.5 s.
- **Two slots on one pool.** `-np 2 --kv-unified` lets a chat turn run beside a worker agent; the reserve makes a
  request wait instead of overflowing the shared cache.
- **Context.** 96k leaves room for a Windows desktop beside the model. With little else on the card, 128k
  (`-c 131072`) fits too; a context that spills into shared memory makes every prompt up to 2x slower.
- **`-ub 2048`** made prompts 3-4% faster than 1024 at the same VRAM.
- **Small inputs in one upload.** The decode work for Inkling 2 Mini (a step's small inputs uploaded by one kernel,
  Q8_0 products on the 32-bit activations) also cut Swift's time per verify pass by 7% (41.6 to 38.7 ms): answers
  4-8% faster, the two-agent session 91 to 89 s on average.
