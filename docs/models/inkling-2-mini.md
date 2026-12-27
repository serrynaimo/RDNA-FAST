# Inkling 2 Mini

[Thinking Machines' Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): a 26B mixture-of-experts
model (128 experts, 8 used per token) with vision. Its middle layers run three times per token, so it thinks with 48
layers' worth of compute from the weights of 24. Most of its attention looks at the last 1,024 tokens, so a long
context costs little memory.

**Needs:** RDNA-FAST [v1.2.8](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.8) or later and a 20 GB card.
The whole model and 128k tokens of context stay in VRAM.

## Files

- [`Inkling-2-Mini-NVFP4.gguf`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-NVFP4.gguf)
  (17.6 GB) from ggml-org.
- [`mmproj-Inkling-2-Mini-Q8_0.gguf`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/main/mmproj-Inkling-2-Mini-Q8_0.gguf)
  (0.35 GB) for vision.

Use ggml-org's files: some early GGUFs of this model, unsloth's among them, don't load.

## Run

```
set "PATH=C:\TheRock\rocm-10.2\bin;%PATH%"
set GGML_CUDA_NO_PINNED=1
set LLAMA_MAX_QUEUED=3

llama-server -m Inkling-2-Mini-NVFP4.gguf --mmproj mmproj-Inkling-2-Mini-Q8_0.gguf --no-mmproj-offload ^
  -dev ROCm0 -ngl 999 -fa on --jinja --load-mode dio --gpu-keepalive-ms 2000 ^
  -c 131072 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q4_0 -ctv q4_0 -b 2048 -ub 1024 ^
  --spec-type ngram-map-k4v --spec-draft-n-max 4 ^
  --ctx-checkpoints 8 --checkpoint-min-step 2048 ^
  --cache-ram 0 --cache-disk D:\llama-cache --cache-disk-limit 65536 --cache-disk-checkpoints 4 ^
  --reasoning-budget 4096 --reasoning-budget-message "I have thought enough, so I will act on my plan now." ^
  --alias inkling-2-mini --host 0.0.0.0 --port 1234 --api-key-file api-keys.txt
```

Sampling comes from the model file, so there is no `--temp` here. The reasoning effort defaults to `high`; `none`,
`minimal`, `low`, `medium` and `xhigh` are the other levels.

## Speed

RX 7900 XT 20 GB, ROCm 10.2, the command above, greedy answers, 3 December 2026.

| | |
| --- | ---: |
| 3.9k / 15.5k / 100k-token prompt | 2,236 / 2,153 / 1,422 t/s |
| Answers | 82.6 t/s |
| Answers after a 15.5k-token prompt | 77.2 t/s |
| Answers that copy from the context | 187 t/s |
| Two requests at once | 121 t/s together |
| VRAM after the 100k prompt | 19.6 GB |

## Radeon AI PRO R9700

Not measured: we have no R9700, so please report what you see. Use the `gfx120X` package of a
[release](https://github.com/serrynaimo/RDNA-FAST/releases).

Same file. The 32 GB have room for an unquantized KV cache, larger prompt batches, the vision projector and a drafter,
[`Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/blob/main/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf)
(0.5 GB). Leave out `--no-mmproj-offload` and replace the cache and drafting lines with:

```
  -ctk f16 -ctv f16 -b 2048 -ub 2048 ^
  -md Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf -ngld 999 ^
  --spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-n-ubatch 256 ^
```

Planned VRAM: about 25 GB without the projector.

- **Why f16.** Inkling has to rotate a quantized cache before every store and back after every read. An f16 cache skips
  that.
- **The drafter is for one request at a time.** If two agents work side by side, keep the `ngram-map-k4v` line.
- **Use v1.2.15 or later.** It runs the NVFP4 experts on RDNA4's matrix cores, with a kernel we could test only on the
  RX 7900 XT. If answers look wrong, `set ROCMFPX_RDNA4_KERNELS=0` and please tell us.

## What we learned

- **128k needs RDNA-FAST.** llama.cpp builds Inkling's attention bias for all heads at once, which takes 51 GB at 128k.
  RDNA-FAST adds it inside the attention.
- **NVFP4 is the most accurate file of its size.** It keeps most experts as Thinking Machines released them: a mean KL
  divergence of 0.0055 against the Q8_0, half that of the IQ4_NL.
- **Keep `-ub 1024`.** It makes prompts 6-8% faster than 512 and still fits.
- **A drafter pays from 24 GB on.** The DFlash2 drafter above makes one request 46% faster. With two requests at once
  it makes both slower, and it does not fit beside 128k and two slots in 20 GB ([flags](../FLAGS.md#block-drafters)).
- **Tool calls work for plain requests.** Asked to say what it will do first and then call the tool, it usually stops
  after the sentence. `"tool_choice": "required"` makes it call every time.
