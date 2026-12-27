![RDNA-FAST — Agent server. Built for speed.](media/rdna-fast-banner.png)

# RDNA-FAST agent server

**Local agents on AMD consumer GPUs, RDNA3 and newer.** A light-speed
`llama-server` runtime optimized for **agentic work**: long tool-calling
sessions, several agents sharing one GPU, ideal for Hermes. It works incredibly
well with Meta's **Muse Glimmer 1.5**, with its drafter and 128k tokens of
context on a 20 GB RX 7900 XT.
Built on [ROCmFPX](https://github.com/ROCmFPX/ROCmFPX) (its FP4/FP6 weight
formats) and [llama.cpp](https://github.com/ggml-org/llama.cpp).
[Other cards](#other-cards)

## Highlights

- **Faster agent loops than LM Studio on the same card.** Leveraging ROCm 10
  and weeks of kernel optimization for maximum performance. With Muse Glimmer
  1.5, a scripted two-agent session finishes in 87 s instead of 136 s, and
  code edits run up to 8.8x faster.
  [Numbers](#speed)

- **Fast Multi-token prediction.** Meta's DFlash-2 drafter guesses up to 15
  tokens at a time for Muse Glimmer 1.5: code comes about 3x faster, edits up
  to 8x. Qwen4's own MTP head drafts tokens ahead, and when an answer repeats
  text from the prompt, n-gram drafting copies it up to 5x faster.
  DFlash2 (for Qwen3.8 and Inkling 2), DSpine and Inkling 2's DSpark drafters
  are supported too. [More](#other-cards)

- **Prompts on the matrix cores.** Prompt processing runs on RDNA3's WMMA units
  through [rocm_wmma_gemm](https://github.com/adelj88/rocm_wmma_gemm) by Adel
  Johar, for the stock 4-bit quants as well as the ROCmFPX formats.
  [More](#prompts-through-a-wmma-gemm)

- **A choice of models, each with a tested recipe.** Muse Glimmer 1.5, Meta's
  dense 30B for agents and coding, with vision, its drafter and 128k tokens of
  context on a 20 GB card; Swift Qwen4 35B-A3B, UkisAI's fine-tune of Qwen4,
  for agents and long documents, with vision;
  Swift 1.5 Flash-Next, a 125B MoE, for the most knowledge; Mistral 5 Nano, a
  95B MoE with fast long prompts; Inkling 2 Mini and Swift 1.5 27B too.
  [Models](#quick-start)

- **MoE models bigger than the card.** Expert handoff keeps the experts in
  system RAM and the ones the conversation uses most in VRAM, while the CPU
  computes the rest beside the GPU. [More](docs/expert-handoff.md)

- **Switching conversations costs seconds, not minutes.** Conversations are
  saved to SSD and restored when they come back, in seconds instead of a
  minute or more of re-reading, even after a restart. New conversations pick up
  from the system prompt and tools they share with earlier ones.
  [More](#the-ssd-prompt-cache)

- **Several agents on one GPU.** Two conversations share one memory pool, so a
  second agent runs beside the first, and an idle one costs nothing.
  [More](#several-slots-on-one-gpu)

- **A decision classifier on the same port**: yes/no, choice and score answers
  with calibrated probabilities, from a small model on the CPU.
  [More](#decision-classifier)

- **Request priority**, so the most urgent agent goes first. [More](#request-priority)

- **Fails fast when busy.** Requests are turned away once a few are waiting, so
  a client can fall back to another server.

Measured on one machine: RX 7900 XT 20 GB, Ryzen 9 7900, 32 GB RAM,
Windows 11, ROCm 10.1 and 10.2, one NVMe for models and cache. Performance reports
from other cards, filed as [Issues](https://github.com/serrynaimo/RDNA-FAST/issues),
are appreciated.

## Speed

![Speed against LM Studio (llama.cpp) on an RX 7900 XT](media/speed-vs-lmstudio.svg)

Against LM Studio on the same card, with Meta's 4-bit weights of Muse Glimmer
1.5 on both sides: one scripted two-agent session with identical prompts (14
requests; an orchestrator grows from 4k to 38k tokens, a 9k-token worker is
called twice in between):

| | LM Studio | this runtime |
|---|---:|---:|
| **the session, wall-clock** | **136 s** | **87 s** |
| prefill t/s, cold 4k prompt | 804 | 1,065 |
| prefill t/s, 4.1k new tokens at 16k depth | 680 | 1,024 |
| prefill t/s, 3.7k new tokens at 38k depth | 558 | 900 |
| decode t/s at 4k depth | 37.9 | 63.5 |
| decode t/s at 16k depth | 37.3 | 56.7 |
| decode t/s at 38k depth | 36.5 | 58.2 |
| decode t/s, code edit that copies the prompt | 37.1 | 327.3 |

<sub>This runtime: v1.2.14 on 25 December 2026, the
[Muse Glimmer 1.5 recipe](docs/models/muse-glimmer-1.5.md) at `-c 163840`, so
Meta's NVFP4 file, a q8_0 KV cache and Meta's DFlash-2 drafter, on ROCm 10.2.
One **Run bench** of the status page: the better of its two sessions (87 and
91 s) for each value, and the best of its three edits (137, 140 and 327 t/s).
LM Studio: its ROCm llama.cpp runtime 2.89.0 on 19 December 2026 with Meta's
`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15.7 GB) at `-c 131072`, a q4_0 KV cache
and Meta's sampling, the best of two sessions, which differed by less than 1%.
Both use flash attention, two sessions and batch 2048 / 1024. LM Studio ran
without the drafter: its DFlash setting loaded the drafter but never drafted,
and its load-time draft option refused it. Without the drafter this runtime
answers at LM Studio's 37-39 t/s; the drafter makes the decode and edit rows,
and at temperature 1 its luck varies from run to run. LM Studio cannot render
Glimmer's chat template as published (its template parser stops at `is not
sameas false`), so it got the same template with `sameas` removed, which renders
the bench's prompts exactly as ours. LM Studio's prefill is the same new tokens
over its time to the first token.</sub>

With Swift Qwen4 35B-A3B, an MoE with the fastest long prompts here, the same
session takes 52 s against LM Studio's 114 s:
[chart and numbers](docs/models/qwen4-35b-a3b.md#against-lm-studio).

**Which file.** We recommend Meta's NVFP4 weights,
`Muse-Glimmer-1.5-30B-NVFP4.gguf` (17.6 GB). Meta trained the model for 4-bit
weights, with a 1.3% average accuracy loss against the BF16 model for NVFP4 and
2.0% for the INT4 file that LM Studio runs above, in Meta's numbers. NVFP4 takes
no more VRAM and answers about 10% faster here. With the vision projector on the
CPU, the model, Meta's drafter and 128k tokens of context stay in VRAM, about
18.1 GB in all.
[Details](docs/models/muse-glimmer-1.5.md#what-we-learned)

Decode, 450-token answers at temperature 1, the median of nine on each side:

| decode t/s | LM Studio | this runtime |
|---|---:|---:|
| prose | 38.1 | 56.9 |
| code | 38.0 | 129.8 |

## Quick start

**1. Pick a model.** Each recipe has the files, the command, its speed on an
RX 7900 XT and what we learned running it.

| Model | Good for | Download | Context on 20 GB | Answers | |
|---|---|---:|---:|---:|---|
| **Muse Glimmer 1.5** NVFP4 | Meta's dense 30B for agents and coding, with vision: trained for 4-bit weights, and Meta's drafter triples the speed of code | 21.2 GB with the projector and the drafter | 128k | 38-120 t/s | [Recipe](docs/models/muse-glimmer-1.5.md) |
| **Swift Qwen4 35B-A3B** Q4_K_XL | Agent work and long documents: UkisAI's fine-tune of Qwen's 35B MoE, with vision and the fastest long prompts here; thinks about half as much; needs 32 GB of RAM | 65.7 GB with the BF16 n-gram table | 128k | ~90 t/s | [Recipe](docs/models/qwen4-35b-a3b.md) |
| **Swift 1.5 Flash-Next** Q2_0 | The most knowledge: a 125B MoE, bigger than the card; needs 32 GB of RAM | 66.5 GB | 64k | 40-65 t/s | [Recipe](docs/models/swift-1.5-flash-next.md) |
| **Mistral 5 Nano** IQ3_XXS | Mistral's 95B MoE preview, bigger than the card: sparse attention keeps long prompts near 600 t/s; needs 32 GB of RAM | 41.4 GB | 128k | 45-55 t/s | [Recipe](docs/models/mistral-5-nano.md) |
| **Inkling 2 Mini** NVFP4 | Thinking Machines' 26B MoE with vision and a long context | 17.6 GB | 128k | ~83 t/s | [Recipe](docs/models/inkling-2-mini.md) |
| **Swift 1.5 27B** IQ4_XS | A dense 27B for agent work, with vision | 15.5 GB | 96k | 65-75 t/s | [Recipe](docs/models/swift-1.5-27b.md) |

Not sure? Start with Muse Glimmer 1.5, the model of the LM Studio comparison
under [Speed](#speed).

**2. Build** with ROCm 10.2 (Ninja; about 6 minutes). AMD ships ROCm 10 for
Windows as a tarball, without an installer:
`therock-dist-windows-gfx110X-all-10.2.0.tar.gz` for RDNA3, `gfx120X-all` for
RDNA4, `gfx1151` for Strix Halo ([AMD's install guide](https://rocm.docs.amd.com/en/latest/install/rocm.html)).
Unpack it anywhere; nothing is set system-wide.

```
curl -L -o therock.tar.gz https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx110X-all-10.2.0.tar.gz
mkdir C:\TheRock\rocm-10.2
tar -xzf therock.tar.gz -C C:\TheRock\rocm-10.2 --strip-components=1

set "ROCM=C:\TheRock\rocm-10.2"
set "HIP_PATH=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "HIP_PLATFORM=amd"
set "HIP_DEVICE_LIB_PATH=%ROCM%\lib\llvm\amdgcn\bitcode"
set "PATH=C:\Program Files (x86)\Windows Kits\10\bin\10.0.22621.0\x64;%PATH%"
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER="%ROCM%\lib\llvm\bin\clang.exe" -DCMAKE_CXX_COMPILER="%ROCM%\lib\llvm\bin\clang++.exe" ^
  -DCMAKE_RC_COMPILER="C:/Program Files (x86)/Windows Kits/10/bin/10.0.22621.0/x64/rc.exe" ^
  -DCMAKE_PREFIX_PATH="%ROCM%" -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 -DCMAKE_HIP_ARCHITECTURES=gfx1100 ^
  -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_FORCE_MMQ=ON -DGGML_CUDA_FA_ALL_QUANTS=ON ^
  -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_SCHED_MAX_COPIES=4 ^
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build-hip --target llama-server -j 12
```

ROCm 10.2 brings no resource compiler or manifest tool, so the build takes the
Windows SDK's `rc.exe` and `mt.exe` (use the SDK version folder you have, with
forward slashes for `rc.exe`). The build
copies ROCm's HIP runtime (`amdhip64_7.dll`, `amd_comgr.dll`, `rocm_kpack.dll`)
next to `llama-server.exe`: Windows would otherwise load the AMD driver's older
runtime, on which ROCm 10's rocBLAS fails. The build also downloads the
RDNA-FAST web UI, with its live status page, from this repository's releases
and embeds it. To build the UI from source instead (needs Node.js), add
`-DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF`.

**3. Run** the command on your model's recipe page. The server speaks the
usual OpenAI-compatible API on `/v1`. Every flag and variable is explained in
[docs/FLAGS.md](docs/FLAGS.md).

**4. Open the UI and run the bench.** Open `http://127.0.0.1:1234/` in a
browser for the RDNA-FAST web UI. With `--api-key-file` set, it asks for one of
the file's keys on its first load. The status page at
`http://127.0.0.1:1234/#/status` shows the loaded model live: speed, slots, VRAM
and RAM, the SSD cache and the requests.

**Run bench** on its Speed tile measures the model with the prompts behind the
[Speed](#speed) numbers: two scripted agent sessions, three code edits that copy
the prompt, and eighteen prose and code answers. It runs at priority `xhigh`,
so other requests wait until it is done, and **Stop** ends it early. The results
stay in your browser, per model file: a speed card, which **Save image**
downloads, and a chart against earlier runs.

## Flags and switches

Every flag and variable of the model recipes, the flags this runtime adds (expert handoff among them) and
its switches, with what each does and where it helps: [docs/FLAGS.md](docs/FLAGS.md).

## Other cards

Everything above is tuned and measured on an RX 7900 XT. The fast paths are on
for every AMD card that can run their code, tuned or not; only the ones that
would likely not help elsewhere stay limited to the RX 7900 series. Most have a
switch in [Environment variables](docs/FLAGS.md#environment-variables).

- **Any backend (CPU, Vulkan, other GPUs).** The slot ranges on the shared
  pool, the shared pass of busy slots, the MTP changes, the draft vocabulary,
  the graph arenas and the SSD prompt cache live in the model core and the
  server and do not depend on the GPU. The tree builds with gcc (checked on
  29 October 2026) and with the Vulkan backend (3 November 2026).
- **Rollback by replay** runs where its op exists: the CPU and HIP/CUDA
  backends. Vulkan and the other backends, a recurrent cache split across GPUs,
  RPC devices and RDNA3.5 (whose tiled kernel for batches of 16 tokens and more
  has no replay variant) keep a state copy per drafted token.
- **Build targets.** Put your card's target in `-DGPU_TARGETS` and
  `-DCMAKE_HIP_ARCHITECTURES` (several separated by `;`): `gfx1100` RX 7900 XT
  / XTX / GRE, `gfx1101` RX 7800 XT / 7700 XT, `gfx1102` RX 7600, `gfx1103`
  Radeon 780M / 760M, `gfx1150` Radeon 890M / 880M, `gfx1152` Radeon 860M,
  `gfx1153` Radeon 820M, `gfx1151` Ryzen AI Max, `gfx1200` RX 9060 XT,
  `gfx1201` RX 9070 (XT) and AI PRO R9700. Checked to build: gfx1100, gfx1151,
  gfx1153, gfx1200 and gfx1201 (on RDNA4 the ROCmFPX weight types use the RDNA3
  matmul tiles). RDNA2 has not been checked again.
- **Every RDNA card** (RX 6000, 7000, 9000 and the Radeon iGPUs): attention
  that reads a q4_0 KV cache directly, six or seven query heads per attention
  block, and two weight rows per GPU block in decode for the K-quants and the
  2- and 3-bit types at 2 to 8 tokens (an MTP verify, parallel slots), as the
  stock code does on NVIDIA and older AMD cards. Thread layouts and block
  counts were tuned on gfx1100.
- **RDNA3 and RDNA4: small batches on the matrix cores.** Batches of a few
  tokens up to 16 (parallel slots, a drafted block) of Q4_K, Q5_K, Q6_K and
  IQ4_NL weights run through llama.cpp's few-row int8 WMMA kernel. On the
  RX 7000 series it takes over from the two-row decode at 4 tokens for Q4_K and
  Q5_K, 5 for Q6_K and 9 for IQ4_NL, where it measured faster; RDNA3.5 and
  RDNA4 use llama.cpp's own tables. Qwen3.8-27B Q4_K_M on the RX 7900 XT, decode
  with 4 / 8 / 16 parallel sequences: +14% / +73% / +16%.
- **RDNA3 and RDNA3.5:** the WMMA GEMM for prompts. Its configurations are
  tuned for gfx1100 and gfx1151; gfx1101 and gfx1102 build with the gfx1100
  ones, gfx1103, gfx1150, gfx1152 and gfx1153 with the gfx1151 ones.
- **RDNA3.0 only (RX 7000 series):** the int8 matmul in place of the
  dequantising WMMA kernel for quantized weights and MoE experts, and two rows
  per block for the 4- and 5-bit block types. RDNA4 never uses that kernel.
- **RDNA3.5 (Ryzen AI 300 and Ryzen AI Max):** prompts leave that kernel for the
  weight types it has no fast decode for: Q2_K to Q5_K, IQ2, IQ3, IQ4_XS, NVFP4,
  Q4_0 and Q4_1, and for MoE experts Q3_K, Q5_K, IQ2, IQ3, IQ4_XS and NVFP4. NVFP4
  also gets our matrix-core kernel for up to 511 tokens at once. We have no
  RDNA3.5 chip: on the RX 7900 XT the K-quant, IQ and NVFP4 products run 1.4 to
  4.4 times as fast this way. IQ4_NL, Q6_K, Q5_1 and ROCmI4 keep the kernel, which
  was tuned on a Ryzen AI Max.
- **RDNA3.0 and RDNA4:** the residual add inside the matmul kernel in verify
  batches. RDNA3.5 keeps the separate add, as its unrolled Q8_0 kernel has no
  fused form, and decodes K-quants in floats (AMD's kernel).
- **RDNA4, opt-in (`ROCMFPX_RDNA4_KERNELS=1`): our matrix-core kernels.**
  Qwen4's sparse attention and its indexer, NVFP4 weights and experts, and
  DeltaNet prompts, which are on by default on RDNA3 and RDNA3.5. RDNA4's
  matrix instruction lays out its operands differently, so each kernel has an
  RDNA4 version. They pass the operator tests on the RX 7900 XT with that
  instruction emulated, but have not run on an RDNA4 card.
- **RDNA4, opt-in FP8 prompts (`ROCMFPX_FP8_GEMM=1`).** RDNA4's FP8 matrix
  cores run at twice its FP16 rate. The FP8 GEMM (after the design AMD
  describes for its RDNA4 FP8 GEMM) rounds weights and activations to E4M3 with
  power-of-two scales per row and per token. It has not run on an RDNA4 card
  yet: on the RX 7900 XT the same kernel with E4M3 widened to f16 matches an
  emulation of the rounding on every product of the model.
- **RDNA4, attention and Q6_K prompts.** Heads above 256 (320, 512, 576) run on
  the WMMA attention kernel with rows tuned on gfx1201, and Q6_K prompts load
  their scales once per tile. Both come from rdna-boosts; they build for
  gfx1201 and the attention passes against the CPU when forced on the RX 7900
  XT, but neither has run on an RDNA4 card here.
- **Radeon AI PRO R9700 (RDNA4, 32 GB).** Every recipe has a section with the file and settings that should be fastest
  there. They follow from which kernels run on RDNA4 and from the planned memory use; none of it is measured, as we have
  no RDNA4 card.

  | Model | File on an R9700 | What changes | VRAM, planned |
  |---|---|---|---:|
  | [Muse Glimmer 1.5](docs/models/muse-glimmer-1.5.md#radeon-ai-pro-r9700) | INT4 Q4_K instead of NVFP4 | 192k, bigger prompt batches | 20 GB |
  | [Swift Qwen4 35B-A3B](docs/models/qwen4-35b-a3b.md#radeon-ai-pro-r9700) | Q4_K_XL | whole model in VRAM, MTP drafting | 28 GB |
  | [Swift 1.5 27B](docs/models/swift-1.5-27b.md#radeon-ai-pro-r9700) | Q4_K_M instead of IQ4_XS | 128k, 8-bit KV cache | 23.5 GB |
  | [Inkling 2 Mini](docs/models/inkling-2-mini.md#radeon-ai-pro-r9700) | NVFP4 | f16 KV cache, DFlash2 drafter | 25 GB |
  | [Swift 1.5 Flash-Next](docs/models/swift-1.5-flash-next.md#radeon-ai-pro-r9700) | Q2_0 | nothing; more experts in VRAM | fills the card |
  | [Mistral 5 Nano](docs/models/mistral-5-nano.md#radeon-ai-pro-r9700) | IQ2_S instead of IQ3_XXS | more experts in VRAM | fills the card |

- **Cards with 24 GB or more: DFlash2, DSpine and DSpark.** A block drafter (`-md`,
  e.g. the Qwen3.8-27B DFlash2 GGUF, Q8_0 2.06 GB) drafts a whole block of
  tokens per pass, for about 3-5 GB of memory on top of the model. On the
  RX 7900 XT at 8k, one slot (1.1 GB still paged out), DFlash2: code 76 t/s
  median, 95 peak (MTP + n-gram at 32k: 76, 86), prose 43 (MTP 51). MTP stays
  the default; DFlash2 is for code-heavy work on a bigger card. Tencent's
  DSpine drafter for Qwen3.8-27B loads the same way: on the CPU it accepts as
  many tokens per pass as DFlash2; it has not run on a GPU yet. Inkling 2
  Mini has two block drafters: its own DSpark (`--spec-type draft-dspark`,
  737 MB, 1.6 GB more VRAM) and incoai's DFlash2 (`--spec-type draft-dflash
  --spec-draft-n-max 3`, Q8_0 538 MB, 1.0 GB more VRAM). At 16k with one slot
  they raise greedy answers from 70 t/s to 80 (DSpark) and 102 (DFlash2: code
  116, prose 91). With four requests on two slots, DSpark is 25% slower than
  none and DFlash2 7% slower. [Flags](docs/FLAGS.md#block-drafters)
- **Settings.** `-c`, `-ub 2048` and the VRAM split in this README are sized
  for 20 GB of VRAM. The speed tables are for the RX 7900 XT.

## Prompts through a WMMA GEMM

Prompt processing is mostly matrix products of the FP4 weights: 62-72% of a
1,024-token batch at 0-41k depth, attention takes most of the rest. The int8
path (weights unpacked to int8, activations quantized to 8 bits, int8 WMMA)
does 40-44 TFLOPS on the model's shapes; an FP16 WMMA GEMM tuned for RDNA3
does 76-92 on the same shapes. So for batches of 512 tokens or more, the weight
rows are unpacked to f16, the activations are converted to f16, and
[rocm_wmma_gemm](https://github.com/adelj88/rocm_wmma_gemm) (Adel Johar, MIT, in `vendor/rocm_wmma_gemm`) computes the product with f32
accumulation.

| one matrix product | int8 path | WMMA GEMM |
|---|---:|---:|
| FP4 weights, the four shapes of the model, 1,024 tokens | 41-45 TFLOPS | 60-62 TFLOPS |
| FP6 weights, 1,024 tokens | 29-31 TFLOPS | 51-52 TFLOPS |
| stock quants (Q4_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS), 512 tokens | 39-48 TFLOPS | 45-48 TFLOPS |

With Swift 1.5 IQ4_XS, a cold 17k prompt runs at 864 t/s through the WMMA GEMM
and at 781 t/s on the int8 path.

On the model, cold prompts go from 682 to 923 t/s at 17k and from 621 to 815
t/s at 41k. Decode does not change (the same text at temperature 0: 56.1 and
58.6 t/s at 17k). The scratch costs 0.24 GB of VRAM and nothing more is paged.
f16 activations are more precise than the 8-bit ones of the int8 path; the
needle test, the two-slot test and 118 of 118 matrix product tests against the
CPU pass. Quality is unchanged: wikitext-2 perplexity 6.5080 with it and
6.5077 without (Swift 1.5, `-c 2048 -ub 1024`), and against the int8 path a
mean KL divergence of 0.0024 with the same top token 99.0% of the time.
Below 512 tokens the unpacking costs about what the GEMM saves, so
smaller batches stay on the int8 path.

The build makes one library per GPU architecture, `rocm_wmma_gemm_<arch>_accf32`,
next to the other binaries (`ggml/src/ggml-hip/wmma-gemm.cmake`; Python 3 is
needed at configure time to generate its kernels, `-DGGML_HIP_WMMA_GEMM=OFF`
skips it). Without that library the int8 path runs as before. The gfx1100
configuration adds entries for this model's products at 1,024 and 2,048 rows,
tuned with the library's own tuner; against the closest upstream entries they
move prefill by 3% or less.

## The SSD prompt cache

Qwen3.8 is a hybrid (16 attention + 48 recurrent layers), and recurrent state
cannot be rolled back to an arbitrary prefix, so stock llama.cpp re-prefills a
conversation from scratch once another request has taken its slot. Here the
conversation is written to SSD together with its checkpoints and restored when
it returns. Models with a sliding attention window have the same limit and use
the cache the same way: Muse Glimmer 1.5 answers in a new session with a known
20k system prompt in 0.8 s instead of 20.5 s. The table is Qwen3.8's:

| situation | stock | this runtime, median (range) |
|---|---|---|
| return to a 40-53k-token conversation after another agent used the slot | 77-105 s | **2.9 s** (1.5-7.3) |
| new session with the same 12-24k system prompt + tools | 20-42 s | **0.7 s** (0.4-25) |
| prompt diverges from the cached one before its end, 25-34k | 45-62 s | 7.5 s (6.5-10) |
| first request after a server restart, 18-27k | 30-50 s | 4.2 s (1.0-10.9) |

Off unless `--cache-disk` is given. Everything else has a working default.

| flag | default | meaning |
|---|---|---|
| `--cache-disk PATH` | off | cache directory. Put it on an NVMe. Every model can use the same one: each keeps its own entries. |
| `--cache-disk-limit N` | 8192 | size limit in MiB for the whole directory; least recently used entries go first, other models' before the running one's. A 16k-token entry is ~0.65 GB with one checkpoint, a 45k-token one ~1.8 GB with four. |
| `--cache-disk-checkpoints N` | -1 (all) | checkpoints written with each entry, newest first. More let a prompt that diverges mid-history resume closer to the divergence. |
| `--cache-disk-prefix-step N` | 4096 | spacing of the shared system-prompt entries; 0 disables them. |
| `--cache-disk-min-tokens N` | 2048 | shorter prompts (keep-alive pings, title requests) are never written. |

Each flag also reads `LLAMA_ARG_CACHE_DISK[_...]` from the environment.

- **The cache directory must not be NTFS-compressed** (fix with
  `compact /U /S:<dir>`): compression caps an NVMe at ~140 MB/s, against
  ~1.4 GB/s without (a 1.8 GB entry saves in 1.3 s and restores in 0.8 s).
- **Age-based cleanup of the directory is safe.** The server refreshes a
  file's timestamp whenever it uses it.
- **Make the agent rewrite history as little as possible.** Every rewrite is a
  cache break: set its compaction trigger well below the context size.
  Auxiliary calls (titles, summaries, vision) take the slot too; the cache
  makes that cheap, not free.

## Request priority

Add `"priority"` to a request so the agent you talk to never waits behind
background work. It works with every model and needs no server setting; a
request without it is `default`.

| `"priority"` | waiting for a slot | while it runs |
|---|---|---|
| `low` | last | leaves one slot free for the others |
| `default` | after `high` and `xhigh` | shares the GPU |
| `high` | after `xhigh` | shares the GPU |
| `xhigh` | first | pauses everything below it until it is done |

A paused request is not cancelled: it keeps its connection, still moves on
every 2 seconds, and continues at full speed afterwards. Leaving a slot free
and pausing need two or more slots; with one slot, requests simply queue in
priority order.

Set it per agent, e.g. in Hermes with `extra_body: {priority: xhigh}` in the
provider entry of the agent you talk to. [Details](docs/slots.md#request-priority)

## Decision classifier

`POST /v1/classifier` answers typed `choice`, `noul` (yes/no) and `score`
questions about a text with calibrated probabilities instead of generated
text, from an open decision model such as Saif 2B r3. Start a server
with that model and `--classifier-config`, or run it as a child of a router
(`--models-preset`) next to the big model: one port, one API key, both models.
On the CPU (`-dev none -ngl 0`) Saif 2B r3 BF16 answers a yes/no question in
0.3 s and a 21-option choice in 0.8 s. Details:
[docs/classifier.md](docs/classifier.md).

## Several slots on one GPU

Two agents can work at the same time: each gets a slot, and the slots share
one memory pool for their conversations. A quick chat turn then does not wait
behind a worker's long run.

Set these per model (with a router, in each model's section):

| setting | default | what it does |
|---|---|---|
| `-np 2 --kv-unified` | 4 slots, shared pool | two slots sharing one pool. `-np 2` alone gives each slot a fixed half of the context |
| `--kv-unified-reserve 12288` | 4096 | room each running request keeps for its answer |
| `--cache-disk PATH` | off | a conversation is saved to SSD before its slot is reused, instead of being dropped |

The rest works on its own:

- **No overflow.** A request that does not fit beside the running ones waits
  for one to finish. In stock llama.cpp both would fail and lose their
  conversations.
- **An idle conversation costs nothing.** The active slot keeps 49 t/s beside
  an idle 41k-token conversation, where stock llama.cpp drops to 31.
- **Busy slots share the work.** Two slots answering at once go through the
  model together: 67 t/s in total instead of 46.
- **A long prompt slows the other slot.** While one slot reads a long prompt,
  the other answers at a fraction of its speed. Give the agent you talk to
  `xhigh` and the long prompt waits instead.

The first and last hold for every model, the middle two for most: not yet for
Qwen4, whose sparse attention keeps its memory in a different layout.
[Details and measurements](docs/slots.md#several-slots-on-one-gpu)

## Rollback by replay

Qwen3.8's 48 delta-net layers carry a recurrent state of 150 MiB per slot. When
a draft is partly rejected, the state has to go back to the last accepted token.
Stock llama.cpp keeps a copy of the state after each drafted token for that, so
with 4 drafted tokens every slot holds 5 copies (1.5 GB for two slots) and every
verify pass writes up to 5 of them.

Here each slot keeps two rows: the current state and a replay base a few tokens
back, plus the inputs of the tokens after the base (k, v, gate and beta, 48 KB
per token and layer). After a rejection, the next pass first replays the
accepted tokens from the base, inside the same kernel and with the same
arithmetic as the token loop, so the state is the one a copy would have held,
bit for bit. A conversation saved with a rollback still pending carries its
base and token inputs and replays them after the restore.

Swift 1.5 IQ4_XS, `-c 98304`, two slots, MTP and n-gram drafting:

| | a state copy per drafted token | replay |
|---|---:|---:|
| VRAM after the test (dedicated + shared) | 18.77 + 0.75 GB | 18.68 + 0.03 GB |
| decode at 17k, t/s | 66.8 | 67.2 |
| copy decode at 17k, t/s | 171.6, 171.8 | 176.3, 174.9 |
| copy decode at 41k, t/s | 113.6, 110.6 | 115.5, 112.0 |

Temperature-0 output is identical to the copy path (four turns of a 17k-token
conversation, generated text and drafted and accepted counts). The freed memory
is what lets prompts run in batches of 2048 tokens (`-ub 2048`, 3-4% faster).
An SSD cache entry saved with a pending rollback has a new tag that older builds
refuse; they process that prompt again. All other entries keep the old format.

---

# ROCmFPX llama.cpp

This public downstream tracks current upstream `llama.cpp` while
developing the ROCmFPX weight-format family for AMD GPUs. Normal Vulkan support
remains enabled; HIP and CPU are also supported build targets. Existing NVFP4
GGUF tensors can be loaded natively and remain bit-exact when an NVFP4 model is
completed with the `NVFP4` quantization preset.

Carlo Pasquale (Charlie12345) is the creator and founder of the ROCmFPX format
family and of ROCmFP3, ROCmFP4, ROCmFP6, and ROCmFP8. See
[ROCmFPX documentation](docs/rocmfpx/README.md), [NOTICE](NOTICE), and the
same upstream [MIT license terms](LICENSE) with the ROCmFPX copyright line.

## Contributors and history

ROCmFPX preserves the upstream `llama.cpp` lineage and the public legacy
ROCmFPX lineage. Original commit authors and commit IDs remain reachable. The
legacy lineage is connected by an ancestry-only merge whose source tree is
identical to the current ROCmFPX tree, so legacy code does not replace the
current implementation.

- [Current ROCmFPX contributors](https://github.com/ROCmFPX/ROCmFPX/graphs/contributors)
- [Legacy ROCmFPX contributors](https://github.com/charlie12345/ROCmFPX/graphs/contributors)
- [Upstream llama.cpp contributors](https://github.com/ggml-org/llama.cpp/graphs/contributors)

GitHub contributor displays can lag behind repository history. The complete
commit-level author record is also available with `git shortlog -sne main`.

The currently qualified formats are experimental. The on-disk layouts of
ROCmFP2/3/4/6/8 are frozen for compatibility; new kernel and quantizer work
must preserve their encoded sizes and semantics.

### ROCmFP2 tensor type identity

Canonical dual-scale S40 ROCmFP2 uses GGUF tensor type **111**. Its payload is
still exactly 10 bytes per 32 weights (2.5 bpw); only the tensor type tag moved.
Legacy type 107 is reserved as ambiguous because both dual-scale S40 and an
affine `code * scale - offset` layout were emitted with that same ID and block
size. ROCmFPX refuses type 107 instead of guessing and silently corrupting a
model.

New quantizations write type 111 automatically. To audit an older file, run:

```bash
scripts/rocmfpx/retag-legacy-rocmfp2.py MODEL.gguf
```

Only when the file's provenance confirms that it uses dual-scale S40, make a
backup and retag its tensor headers in place:

```bash
scripts/rocmfpx/retag-legacy-rocmfp2.py MODEL.gguf \
  --layout s40-dual-scale-v1 --apply
```

The tool does not inspect or infer the layout because the two interpretations
cannot be distinguished from the bytes. Do not use it on affine ROCmFP2 files.

## Plugin system

ROCmFPX plugin ABI v1 lets trusted native shared libraries register a standard
ggml backend or receive model-open and model-close notifications for PLE, KV
checkpoint, repack-cache, and expert-streaming sidecars. Set
`ROCMFPX_PLUGIN_PATH` to a plugin file or directory before starting a ROCmFPX
tool. Use `:` between entries on Linux and macOS and `;` on Windows. Directories
are scanned once, non-recursively, in sorted order; the working directory is
never searched automatically.

A minimal C plugin looks like this:

```c
#define ROCMFPX_PLUGIN_BUILD
#include "rocmfpx-plugin.h"

static int on_load(void) {
    return 0;
}

static const struct rocmfpx_plugin_v1 plugin = {
    ROCMFPX_PLUGIN_ABI_VERSION,
    sizeof(struct rocmfpx_plugin_v1),
    "example-sidecar",
    "0.1.0",
    ROCMFPX_PLUGIN_CAP_SIDECAR,
    on_load,
    0,
    0,
    0,
};

ROCMFPX_PLUGIN_EXPORT const struct rocmfpx_plugin_v1 * rocmfpx_plugin_query(
        uint32_t host_abi_version,
        const struct rocmfpx_plugin_host_v1 * host) {
    if (host_abi_version != ROCMFPX_PLUGIN_ABI_VERSION || !host ||
        host->abi_version != ROCMFPX_PLUGIN_ABI_VERSION) {
        return 0;
    }
    return &plugin;
}
```

Build and load it on Linux:

```bash
cc -shared -fPIC -I/path/to/ROCmFPX/include \
  example-sidecar.c -o example-sidecar.so
ROCMFPX_PLUGIN_PATH="$PWD/example-sidecar.so" \
  /path/to/ROCmFPX/build/bin/llama-cli --list-devices
```

Every plugin must export `rocmfpx_plugin_query`, validate the ABI, return a
static size-versioned descriptor, and keep that descriptor and its strings
alive until unload. A backend plugin copies `backend_load` and `plugin_path`
during the query, then registers its matching ggml backend from `on_load`. A
sidecar uses `on_model_open` and `on_model_close` and keys its state by
`model_id`. ABI v1 provides discovery, backend registration, and lifecycle
notifications; capability flags alone do not intercept tensors or token
generation. Plugins run as native code with the same permissions as ROCmFPX,
so load only libraries you trust. See the complete [plugin and sidecar ABI
guide](docs/rocmfpx/PLUGINS.md) and the tested
[`rocmfpx-test-plugin`](tests/rocmfpx-test-plugin.c) example.

## Windows AMD multi-GPU bridge

Windows users with two AMD GPUs can evaluate Charlie12345's external
[Windows AMD Multi-GPU Bridge](https://github.com/charlie12345/windows-amd-vllm-multigpu).
For ROCmFPX and llama.cpp, use its dedicated
[Windows installation guide](https://github.com/charlie12345/windows-amd-vllm-multigpu/blob/main/docs/install-llama-rocmfpx.md),
not the separate vLLM adapter instructions.

The bridge keeps the ROCmFPX source tree unchanged. It supplies an external
`roc::rccl` CMake package to the existing HIP collective interface, so build
ROCmFPX with `GGML_HIP_RCCL=ON`, point `rccl_DIR` at the installed bridge, and
use the bridge's `run-with-llama-plugin.ps1` launcher. The tested Windows path
also requires `GGML_CUDA_NO_PEER_COPY=ON`; follow the external guide for the
matching ROCm version, GPU target, DLL layout, health probes, and model-specific
launch flags.

Despite the launcher's name, this transport is **not** loaded through
`ROCMFPX_PLUGIN_PATH` and is not a ROCmFPX ABI v1 plugin. ABI v1 can register a
ggml backend or receive model lifecycle notifications, but it cannot inject a
link-time RCCL provider or intercept collectives. Pointing
`ROCMFPX_PLUGIN_PATH` at `rccl.dll` will therefore do nothing. The current
external-package design is the upstream-safe integration: update ROCmFPX
normally, then configure a fresh HIP build against the bridge package.

The bridge is experimental, source-only, and currently qualified only on the
hardware and revisions listed by its maintainers. Validate its small parity
and transport probes before loading a large model; a selectable GPU target is
not the same as a runtime-qualified configuration.

---

# llama.cpp

![llama](https://raw.githubusercontent.com/ggml-org/llama.brand/refs/heads/master/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?filter=v*&color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Description

The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on
a wide range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is build on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Supported backends

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Huawei Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
- [adelj88/rocm_wmma_gemm](https://github.com/adelj88/rocm_wmma_gemm) - WMMA GEMM for RDNA3/RDNA3.5, used for prompt-sized matrix products of the ROCmFPX and stock quantized weights on RDNA3 and RDNA3.5 - MIT license
