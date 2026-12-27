# Inkling 2 Mini

[Thinking Machines' Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): a 26B mixture-of-experts
model (128 experts, 8 used per token) with vision. Its middle layers (6 to 18 of 24) run three times per token, so it
thinks with 48 layers' worth of compute from the weights of 24. Most of its attention looks at the last 1,024 tokens,
so a long context costs little memory.

**Needs:** RDNA-FAST [v1.2.8](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.8) or later and a 20 GB card.
The whole model and 128k tokens of context stay in VRAM.

## Files

- [`Inkling-2-Mini-NVFP4.gguf`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-NVFP4.gguf)
  (17.6 GB) from ggml-org: the experts as Thinking Machines released them, everything else at Q8_0.
- [`mmproj-Inkling-2-Mini-Q8_0.gguf`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/main/mmproj-Inkling-2-Mini-Q8_0.gguf)
  (0.35 GB) for vision.

Use ggml-org's files: they carry the `inkling2_loop` architecture that llama.cpp released. Some early GGUFs of this
model (unsloth's among them) were made before that and don't load.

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

Sampling comes from the model file (Thinking Machines' defaults), so there is no `--temp` here.

## Speed

RX 7900 XT 20 GB, ROCm 10.2, the command above, greedy answers, 3 December 2026 (main after v1.1.0).

| | |
| --- | ---: |
| 3.9k-token prompt | 2,236 t/s |
| 15.5k-token prompt | 2,153 t/s |
| 100k-token prompt | 1,422 t/s |
| Answers | 82.6 t/s |
| Answers after a 15.5k-token prompt | 77.2 t/s |
| Answers that copy from the context | 187 t/s |
| Two requests at once | 121 t/s together |
| VRAM after the 100k prompt | 19.6 GB, nothing spilled to shared memory |

## Radeon AI PRO R9700

Not measured: we have no R9700. The settings follow from which of our kernels run on RDNA4 and from the planned
memory use; please report what you see. Use the `gfx120X` package of a
[release](https://github.com/serrynaimo/RDNA-FAST/releases) or build for `gfx1201`.

Same file. The 32 GB have room for an unquantized KV cache, larger prompt batches, the vision projector and a drafter,
[`Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/blob/main/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf)
(0.5 GB). In the command above, leave out `--no-mmproj-offload` and replace the cache and drafting lines with:

```
  -ctk f16 -ctv f16 -b 2048 -ub 2048 ^
  -md Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf -ngld 999 ^
  --spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-n-ubatch 256 ^
```

Planned VRAM: about 25 GB without the projector.

- **Why f16.** With a quantized cache Inkling rotates Q, K and V before every store and rotates the result back, and
  long batches convert the cache to f16 again. An f16 cache skips all of that.
- **The drafter is for one request at a time.** On the RX 7900 XT it took one request from 70 to 102 t/s and made two at
  once slower. If two agents work side by side, keep the `ngram-map-k4v` line.
- **What does not carry over.** Our matrix-core kernel for NVFP4 experts is for the RX 7000 series; here they run on the
  8-bit integer kernel. ggml-org's IQ4_NL uses that kernel too and read prompts about 6% faster with it on the
  RX 7900 XT, at twice the KL divergence. We would keep the NVFP4.

## What we learned

- **128k needs RDNA-FAST's attention for long batches.** Inkling adds a learned bias per head to attention, by the
  distance between tokens. llama.cpp builds it for all 24 heads at once, which takes 51 GB at 128k tokens of context
  and 2048-token batches, and 13 GB at 64k and 1024 (which ran, 10 GB of it in system RAM, at 164 t/s on a long
  prompt). RDNA-FAST builds it one head at a time for long batches, with the same results, which makes 128k fit.
- **One gather for the distance bias.** RDNA-FAST gathers the bias straight into the layout the attention reads;
  llama.cpp transposes the table, gathers, and transposes the result back. Prompts run 13-49% faster.
- **The distance bias inside the attention.** RDNA-FAST's attention now adds the bias itself from the small table of
  biases by distance (llama.cpp's API from #33178, the kernel of #33193) instead of reading a bias per head and token
  pair: prompts 21-36% faster. The table's own matmul and the attention sink's subtraction run as one kernel
  (prompts 3-4% faster).
- **Fewer, fused kernels.** A token runs 48 layer passes of small kernels. Fusing Inkling's SiTU gate, loop
  controllers, depth mix and short convolution (after unslothai's llama.cpp, MIT) cut the kernels per answer token from
  about 4,800 to 3,100: answers 16% faster, prompts 9-13%. The fusions and kernels of the 30 November sync added
  another 7% to answers; the depth mix computing its own RMS norm 1.5% more.
- **Small inputs in one upload.** An answer token needs 57 small inputs on the GPU, 48 of them Inkling's per-layer
  positions. On Windows each copy from ordinary memory took about 60 us, and the GPU sat idle 4.4 of 17.3 ms per
  token. RDNA-FAST copies them into pinned memory and uploads them with one kernel: answers 57.5 to 71.4 t/s.
- **8-bit weights on 32-bit activations.** Inkling's dense weights are Q8_0. For one or two tokens RDNA-FAST multiplies
  them with the 32-bit activations as they are instead of rounding those to 8 bits first, and the products that read
  the same input run as one launch (after Makdok's llama.cpp-inkling2-amd, MIT): answers 72 to 79 t/s, and closer to
  the Q8_0 reference (KL divergence 0.0054 against 0.0062 at one token per batch).
- **The rotated cache in fewer kernels.** With a quantized cache Inkling rotates Q, K and V by a Hadamard transform
  before the cache and rotates the attention output back. RDNA-FAST runs each norm, rotation and cache store as one
  kernel, the rotation back together with its sigmoid gate, and the one-token attention adds the distance bias itself:
  answers 79.6 to 82.6 t/s, after a 15.5k-token prompt 73.6 to 77.2, with the same results as the separate kernels.
- **NVFP4 keeps the experts as released.** Thinking Machines ship the experts of layers 0-19 in NVFP4 (4-bit values
  with a scale for every 16) and those of layers 20-23 in MXFP8. ggml-org's NVFP4 GGUF keeps the NVFP4 experts as they
  are and stores the rest at Q8_0; their IQ4_NL rounds the same experts a second time. Against a Q8_0, at the same
  17.6 GB: mean KL divergence 0.0055 for the NVFP4 and 0.0113 for the IQ4_NL, the same top token 97.4% and 96.2% of
  the time.
- **NVFP4 experts on the matrix cores.** The RX 7900 XT has no FP4 math. For prompts, each 4-bit tile of an expert is
  decoded to 16-bit once per tile of tokens and multiplied on the matrix cores in 16-bit with 32-bit sums, which is
  exact for NVFP4 (learned from vulkan_tf): prompts 24% faster than with the 8-bit integer kernel, and a lower KL
  divergence (0.0051 against 0.0057).
- **`-ub 1024`.** With the prompt kernels above, 1024-token batches make prompts 6-8% faster than 512 and still fit:
  19.4 GB after the load, 19.6 GB after a 100k-token prompt, nothing in shared memory.
- **An IQ4_XS.** We made an IQ4_XS from ggml-org's BF16 with their imatrix and their IQ4_NL recipe, only the gate and
  up experts of layers 0-19 at IQ4_XS (17.2 GB, not published). It scores like the IQ4_NL (mean KL divergence 0.0117
  against 0.0113) and ran prompts 15-16% faster than the NVFP4 until the NVFP4 experts got the matrix-core kernel
  above. We serve the NVFP4.
- **N-gram drafting.** The GGUF has no draft head. `--spec-type ngram-map-k4v` drafts from the context where the
  answer repeats it: an answer that copies a text runs at 187-204 t/s instead of 83. Other answers get no drafts and
  lose nothing.
- **Experts in the short-row shape.** At one token the RX 7900 XT ran each expert row with 8 warps, most of them idle
  on Inkling's short rows; one warp per row and four rows per block made answers 7% faster.
- **Two slots without a tax.** Each slot attends only over its own range of the shared pool, so a 35k-token
  conversation in the other slot no longer slows the active one: prompts 732 to 1,301 t/s, answers 49.6 to 54.4 t/s.
- **Block drafters on bigger cards.** Measured before the decode work of 3 December: on a 24 GB card, incoai's DFlash2
  drafter (Q8_0, 538 MB, 1.0 GB more VRAM) makes one request's greedy answers at 16k 46% faster (70 to 102 t/s),
  Inkling's own DSpark 15% (80 t/s). With two requests at once both are slower than none, and neither fits beside 128k
  and two slots in 20 GB.
  [Flags](../FLAGS.md#block-drafters)
- **Tool calls work for plain requests.** Asked to "check the weather in Singapore", it calls the tool. Asked to say
  what it will do first and then call the tool, it writes the sentence and ends its turn without the call (0 of 3).
  Two things change that: `"tool_choice": "required"` makes it call every time (3 of 3, after the sentence), and a
  higher reasoning effort (`"chat_template_kwargs": {"reasoning_effort": "xhigh"}`) sometimes (1 of 3). An agent
  that narrates before it acts may stop early with this model.
- **Reasoning effort.** The chat template defaults to `high`; `none`, `minimal`, `low`, `medium` and `xhigh` are the
  other levels. We haven't measured what each does to agent work yet.
- **Vision on the CPU.** `--no-mmproj-offload` keeps the projector in RAM, which leaves the VRAM to the context.
