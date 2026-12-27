# Muse Glimmer 1.5

[Meta's Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B): a dense 30B model for agent work
and coding, with vision. Meta trained it for 4-bit weights. Three of every four layers look back only 2,048 tokens, so
long prompts stay fast and a long context takes little memory.

**Needs:** RDNA-FAST [v1.2.14](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.14) or later and a 20 GB card.
The model, Meta's drafter and 128k tokens of context stay in VRAM, about 18.1 GB in all.

## Files

- [`Muse-Glimmer-1.5-30B-NVFP4.gguf`](https://huggingface.co/TizzyT566/Muse-Glimmer-1.5-30B-NVFP4-GGUF-Compatible/blob/main/Muse-Glimmer-1.5-30B-NVFP4.gguf)
  (17.6 GB), TizzyT566's conversion of
  [Meta's NVFP4 weights](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4).
- [`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf)
  (1.7 GB) for vision. The projector of Glimmer 1.0 does not fit this model.
- [`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf)
  (1.9 GB), Meta's [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant).

Meta's
[INT4 file](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf)
(15.7 GB) runs with the same command and takes the same VRAM. It is slightly slower and less accurate: Meta reports an
average loss of 2.0% against BF16, and 1.3% for NVFP4.

## Run

```
set "PATH=C:\TheRock\rocm-10.2\bin;%PATH%"
set GGML_CUDA_NO_PINNED=1
set LLAMA_MAX_QUEUED=3

llama-server -m Muse-Glimmer-1.5-30B-NVFP4.gguf ^
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --no-mmproj-offload ^
  -md dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -ngld 999 ^
  -dev ROCm0 -ngl 999 -fa on --jinja --load-mode mmap --gpu-keepalive-ms 2000 ^
  -c 131072 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024 ^
  --spec-type draft-dflash --spec-draft-n-max 15 --spec-draft-n-ubatch 256 ^
  --spec-draft-sampling probabilistic ^
  --ctx-checkpoints 8 --checkpoint-min-step 2048 ^
  --cache-ram 0 --cache-disk D:\llama-cache --cache-disk-limit 65536 --cache-disk-checkpoints 4 ^
  --temp 1 --top-p 0.95 --top-k 64 --min-p 0 ^
  --alias muse-glimmer-1.5 --host 0.0.0.0 --port 1234 --api-key-file api-keys.txt
```

- **Reasoning:** set `reasoning_effort` per request to `low`, `medium`, `high` or `xhigh` (the default). Meta
  recommends `high` or `xhigh` for coding and agent work. Thinking cannot be turned off.
- **Context:** if little else uses the card, `-c 163840` fits too, with 18.35 GB. If other programs need VRAM,
  `-ctk q4_0 -ctv q4_0` saves about 0.5 GB and costs accuracy.
- **Drafter:** it guesses up to 15 tokens at a time and Glimmer checks them in one pass. With
  `--spec-draft-sampling probabilistic` it samples at the request's temperature, which makes answers at temperature 1
  about 9% faster.

The sampling is Meta's recommendation. Every flag is explained in [FLAGS.md](../FLAGS.md).

## Speed

RX 7900 XT 20 GB, Ryzen 9 7900, 32 GB DDR5, ROCm 10.2, v1.2.14, 25 December 2026. 14 prompts at temperature 1,
reasoning effort low, with a 4-bit KV cache at `-c 196608`; the 8-bit cache of the command is as fast.

| | |
| --- | ---: |
| Agent turns with tools, after 12k-21k tokens | 69 t/s |
| Code | 112 t/s |
| Code edits | 181 t/s |
| Prose | 52 t/s |
| 20k-token prompt | 1,184 t/s |

Without the drafter, answers run at 37-39 t/s. A small image takes about 5 s from request to answer.

In the two-agent session of the README's [Speed](../../README.md#speed) section it takes 87 s, LM Studio with the INT4
file 136 s.

## RX 7900 XTX and Radeon PRO W7800

Not measured yet. With 24 GB or more the drafter fits beside 192k of context and full-size prompt batches, about 20 GB
in all. Replace the `-c` and `-ctk` lines with:

```
  -c 196608 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 ^
```

## Radeon AI PRO R9700

Not measured: we have no R9700, so please report what you see. Use the `gfx120X` package of a
[release](https://github.com/serrynaimo/RDNA-FAST/releases).

**Take the INT4 file here,** with 192k of context and full-size prompt batches. The other lines stay as above:

```
llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf ^
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf ^
  ...
  -c 196608 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 ^
```

Planned VRAM: about 20 GB, plus 2 GB for the vision projector.

- **Why INT4.** RDNA4 has a matrix-core kernel for checking a draft with Q4_K weights. NVFP4 falls back to 8-bit
  integers, which took 1.7-2.1 times as long on the RX 7900 XT.
- **Worth a try: NVFP4 with our kernels.** `set ROCMFPX_RDNA4_KERNELS=1` (releases after v1.2.14) runs NVFP4 on RDNA4's
  matrix cores, which could make it the better file here too. It has never run on an RDNA4 card.
- **Worth a try: faster prompts.** `set ROCMFPX_FP8_GEMM=1` sends prompts through RDNA4's FP8 matrix cores, for a
  little accuracy. It has never run on an RDNA4 card ([flags](../FLAGS.md#environment-variables)).

## What we learned

- **Use Meta's own 4-bit files as they are.** They are the trained model itself. Requantizing them rounds the values a
  second time.
- **The 8-bit KV cache is worth its VRAM.** On 32k tokens of agent text, a 4-bit cache changes Glimmer's likeliest next
  token at 6.1% of the positions, an 8-bit cache at 1.0%.
- **Context is cheap.** The 8-bit cache takes 0.9 GB for 128k tokens, because only 13 of the 52 layers keep the whole
  conversation.
- **Long context holds up.** A fact hidden at 21-63% of a 6k, 24k or 48k-token prompt came back every time.
- **The drafter helps most with code and copied text.** Glimmer accepts 32-41% of the drafted tokens in code, 80% in an
  edit and 6-19% in prose.
- **It always thinks a little.** At `low` a short answer reasons for up to 50 tokens, at `xhigh` a one-word question
  took 230-420. `--reasoning-budget N` caps it at N tokens.
- **Not tested yet:** the drafter on a 24 or 32 GB card, and video input.
