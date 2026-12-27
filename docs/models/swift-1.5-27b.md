# Swift 1.5 27B

[UkisAI's Swift 1.5](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b), a fine-tune of Qwen3.8-27B: a dense 27B
model with its own multi-token-prediction (MTP) head and vision. The model we have tested the longest, with the most
reliable tool calls.

**Needs:** RDNA-FAST [v1.2.8](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.8) or later and a 20 GB card.
The whole model and 96k tokens of context stay in VRAM.

## Files

- [`Swift-1.5-Qwen3.8-27B-IQ4_XS.gguf`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/blob/main/Swift-1.5-Qwen3.8-27B-IQ4_XS.gguf)
  (15.5 GB). It picks the same top token as the Q8_0 93.5% of the time.
- [`mmproj-Qwen3.8-27B-BF16.gguf`](https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF/blob/main/mmproj-Qwen3.8-27B-BF16.gguf)
  for vision.

Alternative: our own [ROCmFP4-FP6 quant](../rocmfpx/swift-1.5-qwen3.8-27b-rocmfp4-fp6.md) (16.1 GB). Prompts run about
2% faster, with the same top token 92.8% of the time.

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

RX 7900 XT 20 GB, ROCm 10.2, v1.1.0, 3 December 2026, the two-agent session of the README's
[Speed](../../README.md#speed) section. LM Studio ran the same file at the same context, with MTP drafting.

| | this runtime | LM Studio |
| --- | ---: | ---: |
| Two-agent session (4k to 41k tokens, 14 requests) | 88 s | 130 s |
| Prompts at 4k / 17k / 41k depth | 1,052 / 926 / 725 t/s | 738 / 705 / 543 t/s |
| Answers at 4k / 17k / 41k depth | 75.3 / 73.3 / 71.1 t/s | 48.6 / 56.1 / 49.2 t/s |
| Code edit that copies the prompt | 322 t/s | |
| Answers, prose / code (peak) | 67.9 / 104.1 t/s | |

The K-quants are larger and slower on a 20 GB card: the session takes 113 s with the
[Q4_K_S](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/blob/main/Swift-1.5-Qwen3.8-27B-Q4_K_S.gguf) and
147 s with the
[Q4_K_M](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/blob/main/Swift-1.5-Qwen3.8-27B-Q4_K_M.gguf), which
spills into system RAM even at 64k.

## Radeon AI PRO R9700

Not measured: we have no R9700, so please report what you see. Use the `gfx120X` package of a
[release](https://github.com/serrynaimo/RDNA-FAST/releases).

**Take the
[Q4_K_M](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/blob/main/Swift-1.5-Qwen3.8-27B-Q4_K_M.gguf)
(17.4 GB) here,** with 128k of context and an 8-bit KV cache. The other lines stay as above, without
`--no-mmproj-offload`:

```
llama-server -m Swift-1.5-Qwen3.8-27B-Q4_K_M.gguf --mmproj mmproj-Qwen3.8-27B-BF16.gguf ^
  ...
  -c 131072 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -b 2048 -ub 2048 ^
```

Planned VRAM: about 23.5 GB, plus 1.6 GB for the vision projector.

- **Why Q4_K_M.** RDNA4 has a matrix-core kernel for checking a draft with Q4_K weights, and none for IQ4_XS.
- **More accurate, somewhat slower:**
  [Q5_K_M](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/blob/main/Swift-1.5-Qwen3.8-27B-Q5_K_M.gguf)
  (20.9 GB) uses the same kernel and still fits.
- **Worth a try: faster prompts.** `set ROCMFPX_FP8_GEMM=1` sends prompts through RDNA4's FP8 matrix cores, for a
  little accuracy. It has never run on an RDNA4 card ([flags](../FLAGS.md#environment-variables)).

## What we learned

- **MTP plus n-gram drafting.** The MTP head drafts every answer; where an answer repeats the prompt, as code edits do,
  n-gram drafting copies it in long runs. `ROCMFPX_DRAFT_VOCAB=24576` makes each draft step cheaper.
- **Reasoning effort low.** On 26 replayed agent turns `low` passed 25, and more thinking did no better. Don't switch
  thinking off: the model then made real errors on simple tasks.
- **Keep `--temp 1`.** Qwen3.8's answers get worse at greedy sampling.
- **Vision on the CPU** leaves about 1.6 GB of VRAM to the context. An image then takes 7-12 s to the first token
  instead of 3-5.5 s.
- **Context.** 96k leaves room for a Windows desktop. With little else on the card, `-c 131072` fits too; a context
  that spills into system RAM makes prompts up to 2x slower.
