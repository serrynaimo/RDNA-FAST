# Muse Glimmer 1.5

[Meta's Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B): a dense 30B model for agent work
and coding, with vision. Three of every four layers look back only 2,048 tokens, so long prompts stay fast and a long
context takes little memory. Meta trained it for 4-bit weights and publishes those weights as a GGUF.

**Needs:** RDNA-FAST [v1.2.9](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.9) or later (the 1.5 vision
projector) and a 20 GB card. The whole model and 192k tokens of context stay in VRAM, 17.7 GB in all.

## Files

- [`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf)
  (15.7 GB), Meta's INT4 weights from quantization-aware distillation, stored exactly as Q4_K. Meta reports a 2.0%
  average accuracy loss against the BF16 model. Use it as it is: requantizing re-rounds the trained values (Meta: about
  3% worse perplexity).
- [`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf)
  (1.7 GB), the 1.5 vision projector. The projector of Glimmer 1.0 encodes image positions differently and does not
  fit this model.

## Run

```
set "PATH=C:\TheRock\rocm-10.2\bin;%PATH%"
set GGML_CUDA_NO_PINNED=1
set LLAMA_MAX_QUEUED=3

llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf ^
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --no-mmproj-offload ^
  -dev ROCm0 -ngl 999 -fa on --jinja --load-mode mmap --gpu-keepalive-ms 2000 ^
  -c 196608 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 ^
  --spec-type ngram-map-k4v --spec-draft-n-max 4 ^
  --ctx-checkpoints 8 --checkpoint-min-step 2048 ^
  --cache-ram 0 --cache-disk D:\llama-cache --cache-disk-limit 65536 --cache-disk-checkpoints 4 ^
  --temp 1 --top-p 0.95 --top-k 64 --min-p 0 ^
  --alias muse-glimmer-1.5 --host 0.0.0.0 --port 1234 --api-key-file api-keys.txt
```

The sampling is Meta's recommendation. The chat template comes with the GGUF. Set `reasoning_effort` per request to
`low`, `medium`, `high` or `xhigh`. The default is `xhigh`; Meta recommends `high` or `xhigh` for coding and agent
work. The template rejects other names such as `none` or `max`, and thinking cannot be turned off. The vision
projector runs on the CPU, which leaves the VRAM for the context. Every flag is explained in [FLAGS.md](../FLAGS.md).

## Speed

RX 7900 XT 20 GB, Ryzen 9 7900, 32 GB DDR5, ROCm 10.2, 19 December 2026 (build 14156, the code of v1.2.9), the
command above. One run of each request, reasoning effort low.

| | |
| --- | ---: |
| 6k / 24k / 48k-token prompt | 1,125 / 1,117 / 1,033 t/s |
| Answers, 800-3,500 tokens at temperature 1 | 37.1-38.0 t/s |
| Answers, short, with a tool call | 38.5-38.9 t/s |
| Answers after a 6k / 24k / 48k-token prompt | 36.8 / 35.6 / 32.9 t/s |
| A small image, sent to answered | about 5-6 s |
| Two answers at once | 34.7 t/s each, 60 together |
| An 8k-token conversation back from the SSD after a restart | 3.0 s instead of 8.0 s |
| Load, start to first request | 10-22 s |

## 24 GB cards and up: the DFlash-2 drafter

Meta's [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) guesses up to 15 tokens at
a time from Glimmer's own hidden states, and Glimmer checks them in one pass. It pays on code and most on edits that
copy text; on prose it does little. It needs about 2.2 GB more VRAM than a 20 GB card has left at 192k of context, so
it is for 24 GB cards and up (RX 7900 XTX, Radeon PRO W7800, Radeon AI PRO R9700): about 20 GB with the command below.

- [`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf)
  (1.9 GB), five layers trained for 4-bit weights like the model; it uses Glimmer's own output layer.

In the command above, replace `--spec-type ngram-map-k4v --spec-draft-n-max 4` with:

```
  -md dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -ngld 999 ^
  --spec-type draft-dflash --spec-draft-n-max 15 --spec-draft-n-ubatch 256 ^
```

`--spec-draft-n-ubatch 256` keeps the drafter's working memory small.

Measured on the RX 7900 XT at a context that fits there with the drafter (one slot, `-c 32768`, `-ub 512`), same day
and build, one run of each request, reasoning effort low, 17.3 GB of VRAM. Without the drafter = n-gram drafting, as
in the command above. Not measured on a 24 GB card yet.

| | Without the drafter | With the drafter |
| --- | ---: | ---: |
| Code, 1,800 tokens | 38.7 t/s | 110-134 t/s |
| An edit that copies most of its prompt | 38.0 t/s | 238 t/s |
| A short answer after a 5.6k-token prompt | 38.6 t/s | 46.5 t/s |
| Prose, 900 tokens | 38.9 t/s | 37-68 t/s |
| 2k-6k-token prompts | 898-936 t/s | 810-851 t/s |

Glimmer accepted 32-41% of the drafted tokens in code, 80% in the edit and 6-19% in prose. N-gram drafting on top of
the drafter (`--spec-type draft-dflash,ngram-map-k4v`) changed little: the edit 250 t/s, the rest within the spread.

## What we learned

- **Meta's own 4-bit file is the one to use.** At 15.7 GB it is the trained model itself, not a rounding of it, and it
  is smaller than the generic Q4_K_M (19.2 GB), which keeps attention at 8 bits.
- **Context is cheap.** Only the 13 global layers keep the whole conversation, with two KV heads each: about 7 KB a
  token at q8_0, 1.4 GB for 192k. The other 39 layers keep 2,048 tokens.
- **Long context holds up.** A fact hidden at 21-63% of a 6k, 24k or 48k-token prompt came back every time, and
  prompts stay above 1,000 t/s to 48k tokens.
- **It always thinks a little.** At `low` a short answer still reasons for up to 50 tokens; at the default `xhigh` a
  one-word question took 230-420. `--reasoning-budget` has no effect on this model yet: our chat parser for its
  format does not mark where the reasoning ends.
- **Two slots, vision and the SSD cache work as for Qwen4.** Images on one slot while the other holds a long text
  conversation, both at once, colours read in the right order; conversations come back from the SSD after a restart.
- **Not tested yet:** the drafter on a 24 GB card, video input (needs `ffmpeg` on the PATH), and Meta's hybrid KV
  cache with 4-bit global layers (llama.cpp #35154, open).
