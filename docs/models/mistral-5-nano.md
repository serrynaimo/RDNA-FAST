# Mistral 5 Nano

Mistral's Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B): a 95B mixture-of-experts model with 6.7B active
parameters. Gated DeltaProduct layers do most of the sequence work, and eight attention layers read only the 2,048
most relevant earlier tokens each, picked by a small indexer, so long prompts stay fast. It runs on a 20 GB card
through [expert handoff](../expert-handoff.md): the most used experts in VRAM, the next ones in RAM, the rest read
from the SSD.

**Needs:** RDNA-FAST [v1.2.8](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.8) or later, a 20 GB card, 32 GB
of RAM and the model on an NVMe SSD without NTFS compression. 128k tokens of context and two slots. Close other
programs: the experts take all the RAM there is.

## Files

- [`NemoChonk-Nano-95B-A7B-Preview-IQ3_XXS.gguf`](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-IQ3_XXS.gguf)
  (41.4 GB), Xylolabs' 3-bit quant. Its KL divergence from Mistral's MXFP4 weights is 0.022, with the same top token
  94.2% of the time (Xylolabs' figures). Xylolabs replaced the file on 27 December 2026; the one before (40.6 GB, KL
  divergence 0.095) is the one we measured below, so download it again if you have that one.
- The chat template in this repository,
  [`models/templates/mistralai-NemoChonk.jinja`](../../models/templates/mistralai-NemoChonk.jinja): the GGUF carries
  none. It handles tool calls, the reasoning and `reasoning_effort`.

## Run

```
set "PATH=C:\TheRock\rocm-10.2\bin;%PATH%"
set GGML_CUDA_NO_PINNED=1

llama-server -m NemoChonk-Nano-95B-A7B-Preview-IQ3_XXS.gguf ^
  --jinja --chat-template-file models\templates\mistralai-NemoChonk.jinja ^
  -dev ROCm0 -ngl 999 -fa on --gpu-keepalive-ms 2000 ^
  --load-mode mmap --expert-cache auto --vram-reserve-mib 2048 ^
  -c 131072 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots -b 2048 -ub 2048 ^
  --ctx-checkpoints 8 --checkpoint-min-step 2048 ^
  --cache-ram 0 --cache-disk D:\llama-cache --cache-disk-limit 65536 --cache-disk-checkpoints 4 ^
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 ^
  --alias mistral-5-nano --host 0.0.0.0 --port 1234 --api-key-file api-keys.txt
```

The sampling is Mistral's recommendation. Set `reasoning_effort` per request (`low`, `high` or `max`; the default is
`high`), for example `"chat_template_kwargs": {"reasoning_effort": "low"}`. A load takes about 90 seconds: the experts
the VRAM cache misses are copied into locked RAM first. Every expert-handoff flag is in
[expert-handoff.md](../expert-handoff.md#settings-for-the-best-speed).

## Speed

RX 7900 XT 20 GB, Ryzen 9 7900, 32 GB DDR5, ROCm 10.2, 18 December 2026 (build 14152, the code of v1.2.8). One run of
each request, reasoning effort low unless noted. The first six rows with one slot, 64k of context and no profile; the
rest with the command above.

| | |
| --- | ---: |
| 6k / 24k / 48k-token prompt | 514 / 620 / 594 t/s |
| Answers, 700 tokens at temperature 1 | 48.2-54.9 t/s |
| Answers, short, with a tool call | 44.7-47.5 t/s |
| Answers after a 24k / 48k-token prompt | 49.6 / 54.7 t/s |
| Reasoning at effort high (442 tokens) | 46.5 t/s |
| Load, start to first request | 85 s |
| 13k / 26k-token prompt, one per slot | 579 / 582 t/s |
| Answers continuing a conversation, the other slot holding its own | 49.7-58.6 t/s |
| Two answers at once | 35.8 t/s each, 57 together |
| A 17k-token conversation back from the SSD | 4 s instead of 33 s |
| The same after a server restart | 2.8 s |

## Radeon AI PRO R9700

Not measured: we have no R9700. The settings follow from which of our kernels run on RDNA4 and from the planned
memory use; please report what you see. Use the `gfx120X` package of a
[release](https://github.com/serrynaimo/RDNA-FAST/releases) or build for `gfx1201`.

**Same command, smaller file:**
[`IQ2_S`](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-IQ2_S.gguf)
(34.0 GB). `--expert-cache auto` then holds all but a few GB of the experts in VRAM, and the rest fits into RAM. Xylolabs
gives it a KL divergence of 0.054, with the same top token 91.1% of the time. We have not run it.

- **Fastest, less accurate:** the
  [`IQ2_XXS`](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf)
  (28.2 GB, KL divergence 0.166, 85.6%) should leave next to nothing for the CPU.
- **More accurate:** the IQ3_XXS of the recipe, with about 12 GB more of its experts in VRAM than on a 20 GB card.
- **What does not carry over.** Our kernel for the indexer that picks the 2,048 tokens is for RDNA3; RDNA4 uses
  llama.cpp's for that step. Everything else works the same.

## What we learned

- **Long context holds up.** A fact hidden at 21-63% of a 6k, 24k or 48k-token prompt came back every time, and
  prompts stay near 600 t/s from 24k to 48k tokens: the sparse attention reads 2,048 tokens per layer however long
  the conversation is.
- **The cache learns fast.** A third of the experts fit in VRAM. The first answer served 34% of the routed experts
  from there, the requests after it 65-80%, without a profile.
- **RAM is the limit.** The RAM copy held 7,327 of the 9,670 experts the VRAM cache misses (16.7 of 22.1 GiB); the
  rest come from the SSD. With 40 GB of RAM or more, all of them fit.
- **Two slots and the SSD cache work as for Qwen4.** Each conversation keeps its own state while the other slot
  works, two requests run side by side, and a conversation that comes back after another took its slot is restored
  from the SSD with the right answers, also after a restart. A new chat that shares a long system prompt with an
  earlier one resumes from that entry's last checkpoint before the shared part ends (here 7.8k of 9.8k tokens).
- **Context is cheap.** A token costs 8 KB of cache (eight attention layers with one KV head each); 128k is what we
  tested.
- **Not tested yet:** the MTP draft head (this GGUF has none), vision (the model reads images; needs an `mmproj`) and
  the lossless MXFP4 weights (53.4 GB).
