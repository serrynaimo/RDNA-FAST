# Muse Glimmer 1.5

[Meta's Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B): a dense 30B model for agent work
and coding, with vision. Three of every four layers look back only 2,048 tokens, so long prompts stay fast and a long
context takes little memory. Meta trained it for 4-bit weights in two formats, NVFP4 and INT4; this recipe runs NVFP4,
the more accurate one.

**Needs:** RDNA-FAST [v1.2.13](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.13) or later (earlier versions
answer nonsense with the NVFP4 file; the INT4 file below runs from
[v1.2.9](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.9) on) and a 20 GB card.
[v1.2.14](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.14) runs it faster and in 0.4 GB less VRAM, which makes
room for the 8-bit KV cache below; with an earlier version use `-ctk q4_0 -ctv q4_0`. The model, Meta's drafter and 128k
tokens of context stay in VRAM, about 18.1 GB in all.

## Files

- [`Muse-Glimmer-1.5-30B-NVFP4.gguf`](https://huggingface.co/TizzyT566/Muse-Glimmer-1.5-30B-NVFP4-GGUF-Compatible/blob/main/Muse-Glimmer-1.5-30B-NVFP4.gguf)
  (17.6 GB), TizzyT566's conversion of
  [Meta's NVFP4 weights](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) from quantization-aware
  distillation, with all 417 matrices as Meta trained them. Meta reports a 1.3% average accuracy loss against the BF16
  model, 2.0% for the INT4 weights. It takes as much VRAM as the INT4 file; the extra 1.9 GB are the token embeddings,
  which stay in RAM.
- [`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf)
  (1.7 GB), the 1.5 vision projector. The projector of Glimmer 1.0 encodes image positions differently and does not
  fit this model.
- [`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf)
  (1.9 GB), Meta's [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant): five layers
  trained for 4-bit weights like the model. It uses Glimmer's own output layer. Meta's NVFP4 drafter ran no faster.

The INT4 weights,
[`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf)
(15.7 GB), run with the same command. They are stored exactly as Q4_K. Use the file as it is: requantizing re-rounds the
trained values (Meta: about 3% worse perplexity).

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

The sampling is Meta's recommendation. The chat template comes with the GGUF. Set `reasoning_effort` per request to
`low`, `medium`, `high` or `xhigh`. The default is `xhigh`; Meta recommends `high` or `xhigh` for coding and agent
work. The template rejects other names such as `none` or `max`, and thinking cannot be turned off. The vision
projector runs on the CPU, which leaves the VRAM for the context. Every flag is explained in [FLAGS.md](../FLAGS.md).

The drafter guesses up to 15 tokens at a time from Glimmer's own hidden states, and Glimmer checks them in one pass. It
pays on code and tool calls, and most on edits that copy text; on prose it does little. To make room for it on a 20 GB
card, the command keeps 128k of context and processes prompts 1,024 tokens at a time (`-ub 1024`), and
`--spec-draft-n-ubatch 256` keeps the drafter's own working memory small. Prompts lose about a sixth of their speed for it.

The KV cache is 8-bit because 4 bits cost accuracy on this model ([numbers](#what-we-learned)). If little else uses the
card, `-c 163840` fits too, with 18.35 GB. If you need VRAM for other programs, `-ctk q4_0 -ctv q4_0` saves about 0.5 GB.

`--spec-draft-sampling probabilistic` makes the drafter sample at the request's temperature, as Glimmer does, and Glimmer
checks the draft by rejection sampling, which keeps the distribution of its answers. At temperature 1 answers come about
9% faster than with a drafter that always offers its likeliest token.

## Speed

RX 7900 XT 20 GB, Ryzen 9 7900, 32 GB DDR5, ROCm 10.2, the command above with q4_0 KV at `-c 196608`, reasoning effort
low, 14 prompts at temperature 1. NVFP4 on 25 December 2026, the INT4 file on 24 December (v1.2.13):

| | NVFP4, v1.2.14 | NVFP4, v1.2.13 | INT4 Q4_K |
| --- | ---: | ---: | ---: |
| One round: draft 15 tokens and check them | 45.5 ms | 48.2 ms | 50.6 ms |
| Tokens per round | 3.9 | 3.7 | 4.2 |
| Agent turns with tools, after 12k-21k tokens | 69 t/s | 63 t/s | 60 t/s |
| Code | 112 t/s | 89 t/s | 105 t/s |
| Code edits | 181 t/s | 155 t/s | 177 t/s |
| Prose | 52 t/s | 51 t/s | 54 t/s |
| 20k-token prompt | 1,184 t/s | 1,038 t/s | 1,033 t/s |
| VRAM after the run | 17.95 GB | 18.35 GB | 18.28 GB |

14 answers with each NVFP4 version and 70 with INT4. At temperature 1 the answers differ from run to run, so the time per
round is the fair comparison.

The 8-bit KV cache costs no speed: at q8_0 and `-c 163840` the same 14 prompts took 45.1 ms per round, the 20k-token
prompt ran at 1,169 t/s and the VRAM ended at 18.32 GB.

With the INT4 file on the same PC, 19 December 2026 (build 14156, the code of v1.2.9). One run of
each request, reasoning effort low, before `--spec-draft-sampling probabilistic` joined the command.

| | With the drafter | Without the drafter |
| --- | ---: | ---: |
| Code, 2,300-3,500 tokens | 123 t/s | 38.0 t/s |
| An edit that copies most of its prompt\* | 238 t/s | 38.0 t/s |
| Prose, 800-1,100 tokens | 37.6 t/s | 37.3 t/s |
| Short answers with a tool call | 104-147 t/s | 38.7-38.8 t/s |
| Other short answers, 40-250 tokens | 36-116 t/s | 38.6-38.9 t/s |
| A short answer after a 6k-token prompt | 81.8 t/s | 36.8 t/s |
| 6k-token prompt | 930 t/s | 1,120 t/s |
| A small image, sent to answered | 4.5-4.7 s | 6.2-6.4 s |
| Load, start to first request | about 23 s | 10-22 s |

Without the drafter = n-gram drafting (`--spec-type ngram-map-k4v --spec-draft-n-max 4`) at 192k, q8_0 KV and
`-ub 2048`.

\* Measured with the drafter at `-c 32768`, one slot and q8_0 KV.

With an 80k and a 20k-token conversation in the context at once, the VRAM stayed at 18.0 GB (128k, q4_0 KV).

Against LM Studio with the INT4 file, the two-agent session of the README's [Speed](../../README.md#speed) section takes
87 s against 136 s, and a code edit runs at up to 327 t/s against 37. With the INT4 file and the same settings on both
sides it was 95 s against 136 s (v1.2.9).

What sampled drafts add at temperature 1, on 24 December 2026 (v1.2.11, INT4 file, q4_0 KV, `-c 196608`), 14 prompts with four seeds each:

| | Sampled drafts | Likeliest-token drafts |
| --- | ---: | ---: |
| Agent turns with tools, after 12k-21k tokens | 60 t/s | 55 t/s |
| Code | 103 t/s | 100 t/s |
| Code edits | 171 t/s | 131 t/s |
| Prose | 57 t/s | 55 t/s |

## RX 7900 XTX and Radeon PRO W7800

With 24 GB (RX 7900 XTX) or 32 GB (Radeon PRO W7800) the drafter fits beside 192k of context and full-speed prompts. In
the command above, replace the `-c` and `-ctk` lines with:

```
  -c 196608 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 ^
```

That needs about 20 GB. Not measured on these cards yet.

## Radeon AI PRO R9700

Not measured: we have no R9700. The settings follow from which of our kernels run on RDNA4 and from the planned
memory use; please report what you see. Use the `gfx120X` package of a
[release](https://github.com/serrynaimo/RDNA-FAST/releases) or build for `gfx1201`.

**Take the INT4 file here, not NVFP4**, and use the 32 GB for 192k of context and full-size prompt batches:

```
llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf ^
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf ^
  ...
  -c 196608 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 ^
```

The other lines, the drafter's among them, stay as above. Planned VRAM: about 20 GB, plus about 2 GB for the vision
projector, which has room on the card without `--no-mmproj-offload`.

- **Why INT4.** With the drafter, most of the time goes into checking 16 tokens at once. RDNA4 has a matrix-core kernel
  for such small batches of Q4_K, tuned on an RX 9070 XT. Our NVFP4 kernels are written for the RX 7000 series only, so
  NVFP4 falls back to 8-bit integers, which took 1.7-2.1 times as long as Q4_K for a check on the RX 7900 XT. NVFP4
  stays the more accurate file (Meta: 1.3% against 2.0% average loss).
- **What carries over.** The 8-bit KV cache is read in place by the matrix-core attention, and the drafter, sampled
  drafts and the SSD cache work as on the RX 7900 XT.
- **What does not.** Our 16-bit prompt kernel is for RDNA3; prompts run on llama.cpp's 8-bit kernel with its RDNA4
  tuning.
- **Worth a try:** `set ROCMFPX_FP8_GEMM=1` sends prompts through RDNA4's FP8 matrix cores. It has never run on an RDNA4
  card and costs a little accuracy ([flags](../FLAGS.md#environment-variables)).

## What we learned

- **Meta's own 4-bit weights are the ones to use.** NVFP4 and INT4 are the trained model itself, not a rounding of it,
  and both take less VRAM than the generic Q4_K_M (19.2 GB), which keeps attention at 8 bits.
- **NVFP4 needs no FP4 hardware to be fast.** RDNA3 has no FP4 math, and the usual way around it, 8-bit integers, took
  1.7-2.1 times as long as Q4_K for a draft check. RDNA-FAST decodes the weights to FP16 without rounding and multiplies
  them on the matrix cores. From v1.2.14 on it also stores them in VRAM in the order in which the GPU reads them: a
  16-token check takes 29.6 ms, against 31.7 ms before and 34.8 ms with the INT4 file.
- **8-bit KV is worth its VRAM here.** Against a full-precision (f16) KV cache, on 32k tokens of recorded agent text,
  q4_0 changes Glimmer's likeliest next token at 6.1% of the positions and q8_0 at 1.0%; the mean KL divergence is 0.048
  against 0.003.
- **Context is cheap.** Only the 13 global layers keep the whole conversation, with two KV heads each: about 3.7 KB a
  token at q4_0 (0.5 GB for 128k), 7 KB at q8_0 (0.9 GB for 128k). The other 39 layers keep 2,048 tokens.
- **Long context holds up.** A fact hidden at 21-63% of a 6k, 24k or 48k-token prompt came back every time at q8_0. At
  q4_0 so did facts at 37% of an 80k-token prompt and 70% of a 20k-token one.
- **The drafter is right most on code and copies.** Glimmer accepted 32-41% of the drafted tokens in code, 80% in an
  edit and 6-19% in prose. N-gram drafting on top (`--spec-type draft-dflash,ngram-map-k4v`) changed little.
- **At temperature 1 the drafter should sample too.** Glimmer then accepts more of each draft: 4.2 tokens per pass
  instead of 3.8, in the same 50 ms. Stopping unsure drafts early (`--spec-draft-p-min 0.3`) brought no clear gain.
- **It always thinks a little.** At `low` a short answer still reasons for up to 50 tokens; at the default `xhigh` a
  one-word question took 230-420.
- **A reasoning budget works from v1.2.12 on.** A multiplication that takes 3,000-3,800 reasoning tokens at `xhigh`
  stopped at about 500 with `--reasoning-budget 512`, and the answer was still complete. Earlier versions ignore the
  budget on this model.
- **Two slots, vision and the SSD cache work as for Qwen4.** Images on one slot while the other holds a long text
  conversation, both at once, colours read in the right order, with and without the drafter; conversations come back
  from the SSD after a restart.
- **LM Studio needs one change to the chat template.** Its template parser (runtime 2.89.0) stops at Meta's
  `is not sameas false`, so every chat request fails. Written as `is not false` and `is false` (three tests, all in
  the tool part), set as the model's prompt template in LM Studio, the template renders the same prompts as this
  server. LM Studio's DFlash setting loaded the drafter but never drafted.
- **Not tested yet:** the drafter on a 24 or 32 GB card, video input (needs `ffmpeg` on the PATH), and Meta's hybrid KV
  cache with 4-bit global layers (llama.cpp #35154, open).
