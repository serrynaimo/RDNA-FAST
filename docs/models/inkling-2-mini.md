# Inkling 2 Mini

[Thinking Machines' Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): a 26B mixture-of-experts
model (128 experts, 8 used per token) with vision. Its middle layers (6 to 18 of 24) run three times per token, so it
thinks with 48 layers' worth of compute from the weights of 24. Most of its attention looks at the last 1,024 tokens,
so a long context costs little memory.

**Needs:** a 20 GB card. The whole model and 128k tokens of context stay in VRAM.

## Files

- [`Inkling-2-Mini-IQ4_NL.gguf`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-IQ4_NL.gguf)
  (17.6 GB) from ggml-org.
- [`mmproj-Inkling-2-Mini-Q8_0.gguf`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/main/mmproj-Inkling-2-Mini-Q8_0.gguf)
  (0.35 GB) for vision.

Use ggml-org's files: they carry the `inkling2_loop` architecture that llama.cpp released. Some early GGUFs of this
model (unsloth's among them) were made before that and don't load.

## Run

```
set "PATH=C:\TheRock\rocm-10.2\bin;%PATH%"
set GGML_CUDA_NO_PINNED=1
set LLAMA_MAX_QUEUED=3

llama-server -m Inkling-2-Mini-IQ4_NL.gguf --mmproj mmproj-Inkling-2-Mini-Q8_0.gguf --no-mmproj-offload ^
  -dev ROCm0 -ngl 999 -fa on --jinja --load-mode dio --gpu-keepalive-ms 2000 ^
  -c 131072 -np 2 --kv-unified --kv-unified-reserve 12288 --no-cache-idle-slots ^
  -ctk q4_0 -ctv q4_0 -b 2048 -ub 512 ^
  --spec-type ngram-map-k4v --spec-draft-n-max 4 ^
  --ctx-checkpoints 8 --checkpoint-min-step 2048 ^
  --cache-ram 0 --cache-disk D:\llama-cache --cache-disk-limit 65536 --cache-disk-checkpoints 4 ^
  --reasoning-budget 4096 --reasoning-budget-message "I have thought enough, so I will act on my plan now." ^
  --alias inkling-2-mini --host 0.0.0.0 --port 1234 --api-key-file api-keys.txt
```

Sampling comes from the model file (Thinking Machines' defaults), so there is no `--temp` here.

## Speed

RX 7900 XT 20 GB, ROCm 10.2, the command above, greedy answers, 30 November 2026 (v1.0.6).

| | |
| --- | ---: |
| 3.9k-token prompt | 1,307 t/s |
| 15.5k-token prompt | 1,149 t/s |
| Answers | 58 t/s |
| Answers that copy from the context | 117 t/s |
| VRAM after the 15.5k prompt | 18.9 GB, nothing spilled to shared memory |

## What we learned

- **128k needs RDNA-FAST's attention for long batches.** Inkling adds a learned bias per head to attention, by the
  distance between tokens. llama.cpp builds it for all 24 heads at once, which takes 51 GB at 128k tokens of context
  and 2048-token batches, and 13 GB at 64k and 1024 (which ran, 10 GB of it in system RAM, at 164 t/s on a long
  prompt). RDNA-FAST builds it one head at a time for long batches, with the same results, which makes 128k fit.
- **One gather for the distance bias.** RDNA-FAST gathers the bias straight into the layout the attention reads;
  llama.cpp transposes the table, gathers, and transposes the result back. Prompts run 13-49% faster.
- **Fewer, fused kernels.** A token runs 48 layer passes of small kernels. Fusing Inkling's SiTU gate, loop
  controllers, depth mix and short convolution (after unslothai's llama.cpp, MIT) cut the kernels per answer token from
  about 4,800 to 3,100: answers 16% faster, prompts 9-13%. The fusions and kernels of the 30 November sync added
  another 7% to answers.
- **Keep `-ub 512` with the IQ4_NL.** `-ub 768 -b 2304` (three full batches per chunk) makes prompts 5-8% faster, but
  takes 19.4 GB after a 15.5k prompt against 18.9 GB, and one of two starts on an empty card landed 1.7 GB in shared
  memory.
- **An IQ4_XS saves 0.4 GB.** We serve an IQ4_XS made from ggml-org's BF16 with their imatrix and their IQ4_NL recipe,
  only the gate and up experts of layers 0-19 at IQ4_XS (17.2 GB, not published). Against a Q8_0 it scores like the
  IQ4_NL (mean KL divergence 0.0113 against 0.0116) and leaves room for `-ub 768 -b 2304`.
- **N-gram drafting.** The GGUF has no draft head. `--spec-type ngram-map-k4v` drafts from the context where the
  answer repeats it: an answer that copies a text runs at about 120 t/s instead of 58. Other answers get no drafts and
  lose nothing.
- **Experts in the short-row shape.** At one token the RX 7900 XT ran each expert row with 8 warps, most of them idle
  on Inkling's short rows; one warp per row and four rows per block made answers 7% faster.
- **Two slots without a tax.** Each slot attends only over its own range of the shared pool, so a 35k-token
  conversation in the other slot no longer slows the active one: prompts 732 to 1,301 t/s, answers 49.6 to 54.4 t/s.
- **Block drafters on bigger cards.** On a 24 GB card, incoai's DFlash2 drafter (Q8_0, 538 MB, 1.0 GB more VRAM) makes
  one request's greedy answers at 16k 46% faster (70 to 102 t/s), Inkling's own DSpark 15% (80 t/s). With two requests
  at once both are slower than none, and neither fits beside 128k and two slots in 20 GB.
  [Flags](../FLAGS.md#block-drafters)
- **Tool calls work for plain requests.** Asked to "check the weather in Singapore", it calls the tool. Asked to say
  what it will do first and then call the tool, it writes the sentence and ends its turn without the call (0 of 3).
  Two things change that: `"tool_choice": "required"` makes it call every time (3 of 3, after the sentence), and a
  higher reasoning effort (`"chat_template_kwargs": {"reasoning_effort": "xhigh"}`) sometimes (1 of 3). An agent
  that narrates before it acts may stop early with this model.
- **Reasoning effort.** The chat template defaults to `high`; `none`, `minimal`, `low`, `medium` and `xhigh` are the
  other levels. We haven't measured what each does to agent work yet.
- **Vision on the CPU.** `--no-mmproj-offload` keeps the projector in RAM, which leaves the VRAM to the context.
