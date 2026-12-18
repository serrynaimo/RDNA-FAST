# Mistral 5 Nano

Mistral's Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B): a 95B mixture-of-experts model with 6.7B active
parameters. Gated DeltaProduct layers do most of the sequence work, and eight attention layers read only the 2,048
most relevant earlier tokens each, picked by a small indexer, so long prompts stay fast. It runs on a 20 GB card
through [expert handoff](../expert-handoff.md): the most used experts in VRAM, the next ones in RAM, the rest read
from the SSD.

**Needs:** a 20 GB card, 32 GB of RAM and the model on an NVMe SSD without NTFS compression. Close other programs:
the experts take all the RAM there is.

## Files

- [`NemoChonk-Nano-95B-A7B-Preview-IQ3_XXS.gguf`](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-IQ3_XXS.gguf)
  (40.6 GB), Xylolabs' 3-bit quant. Its KL divergence from Mistral's MXFP4 weights is 0.095, with the same top token
  87.9% of the time (Xylolabs' figures).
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
  -c 65536 -np 1 -b 2048 -ub 2048 --cache-ram 0 ^
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 ^
  --alias mistral-5-nano --host 0.0.0.0 --port 1234 --api-key-file api-keys.txt
```

The sampling is Mistral's recommendation. Set `reasoning_effort` per request (`low`, `high` or `max`; the default is
`high`), for example `"chat_template_kwargs": {"reasoning_effort": "low"}`. A load takes about 90 seconds: the experts
the VRAM cache misses are copied into locked RAM first. Every expert-handoff flag is in
[expert-handoff.md](../expert-handoff.md#settings-for-the-best-speed).

## Speed

RX 7900 XT 20 GB, Ryzen 9 7900, 32 GB DDR5, ROCm 10.2, the command above, 18 December 2026 (v1.2.8, build 14152).
One run of each request, without a profile and without the SSD cache, reasoning effort low unless noted.

| | |
| --- | ---: |
| 6k / 24k / 48k-token prompt | 514 / 620 / 594 t/s |
| Answers, 700 tokens at temperature 1 | 48.2-54.9 t/s |
| Answers, short, with a tool call | 44.7-47.5 t/s |
| Answers after a 24k / 48k-token prompt | 49.6 / 54.7 t/s |
| Reasoning at effort high (442 tokens) | 46.5 t/s |
| Load, start to first request | 85 s |

## What we learned

- **Long context holds up.** A fact hidden at 21-63% of a 6k, 24k or 48k-token prompt came back every time, and
  prompts stay near 600 t/s from 24k to 48k tokens: the sparse attention reads 2,048 tokens per layer however long
  the conversation is.
- **The cache learns fast.** A third of the experts fit in VRAM. The first answer served 34% of the routed experts
  from there, the requests after it 65-80%, without a profile.
- **RAM is the limit.** The RAM copy held 7,327 of the 9,670 experts the VRAM cache misses (16.7 of 22.1 GiB); the
  rest come from the SSD. With 40 GB of RAM or more, all of them fit.
- **One slot, 64k.** A token of context costs 8 KB of cache (eight attention layers with one KV head each), so more
  context is cheap; 64k is what we tested.
- **Not tested yet:** the MTP draft head (this GGUF has none), vision (the model reads images; needs an `mmproj`) and
  the lossless MXFP4 weights (53.4 GB).
