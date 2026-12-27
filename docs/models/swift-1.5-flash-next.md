# Swift 1.5 Flash-Next

UkisAI's Swift 1.5 fine-tune of Qwen3.8-Flash-Next: a 125B mixture-of-experts model (512 experts, 10 used per token,
about 6B active) with an MTP draft head. It knows far more than the 27B and runs at about half its speed. On a 20 GB
card it runs through [expert handoff](../expert-handoff.md): the most used experts in VRAM, the next ones in RAM, the
rest read from the SSD.

**Needs:** RDNA-FAST [v1.2.8](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.8) or later, a 20 GB card,
32 GB of RAM (40 GB or more is faster) and the model on an NVMe SSD without NTFS compression.

## Files

- Swift 1.5 Flash-Next GSQ-RCO Q2_0, 66.5 GB:
  [part 1](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/blob/main/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf)
  and
  [part 2](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/blob/main/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf)
  in one folder.
- [`mtp-Qwen3.8-Flash-Next-Q4_0.gguf`](https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF/blob/main/mtp-Qwen3.8-Flash-Next-Q4_0.gguf)
  (2.2 GB), the MTP draft.
- Our expert profile,
  [`models/expert-profiles/Swift-1.5-Flash-Next.txt`](../../models/expert-profiles/Swift-1.5-Flash-Next.txt): the cache
  starts with the experts everyday agent work uses most.

## Run

```
set "PATH=C:\TheRock\rocm-10.2\bin;%PATH%"
set GGML_CUDA_NO_PINNED=1
set LLAMA_MAX_QUEUED=3

llama-server -m Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf ^
  -md mtp-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.5 ^
  -dev ROCm0 -ngl 999 -fa on --jinja --gpu-keepalive-ms 2000 ^
  --expert-cache auto --vram-reserve-mib 2048 -ot per_layer_token_embd=CPU ^
  --expert-profile models\expert-profiles\Swift-1.5-Flash-Next.txt ^
  -c 65536 -np 1 -b 2048 -ub 2048 --ctx-checkpoints 8 --checkpoint-min-step 2048 ^
  --cache-ram 0 --cache-disk D:\llama-cache --cache-disk-limit 65536 --cache-disk-checkpoints 4 ^
  --chat-template-kwargs "{\"reasoning_effort\":\"low\"}" ^
  --reasoning-budget 4096 --reasoning-budget-message "I have thought enough, so I will act on my plan now." ^
  --reasoning-preserve --temp 1 ^
  --alias qwen/qwen3.8-flash-next --host 0.0.0.0 --port 1234 --api-key-file api-keys.txt
```

A load takes about two minutes. The expert-handoff flags are explained in
[expert-handoff.md](../expert-handoff.md#settings-for-the-best-speed).

## Speed

RX 7900 XT 20 GB, Ryzen 9 7900, 32 GB DDR5, ROCm 10.2, the command above, 3 December 2026 (v1.1.0); the last four rows
13 December (v1.2.5), without the SSD cache.

| | |
| --- | ---: |
| 700-token prompt | 3.8 s |
| 3.8k / 15k-token prompt | 385 / 410 t/s |
| Answers, short | 38.4-49.9 t/s |
| Answers, copying a 1,200-token text | 83.2 t/s |
| Answers after a 4k-token prompt | 45.9 t/s |
| Answers at temperature 1, prose / code | 47.0 / 63.2 t/s |
| Two-agent session (14 requests) | 163 s |
| Two-agent session: prompts at 4k / 17k / 41k depth | 954 / 913 / 962 t/s |
| Two-agent session: answers at 4k / 17k / 41k depth | 49.9 / 53.1 / 50.9 t/s |

## Radeon AI PRO R9700

Not measured: we have no R9700, so please report what you see. Use the `gfx120X` package of a
[release](https://github.com/serrynaimo/RDNA-FAST/releases).

**Same files, same command.** `--expert-cache auto` fills the additional 12 GB with experts. The rest should then fit
into 32 GB of RAM, so none of them is read from the SSD.

- **Use v1.2.15 or later.** It runs our sparse attention on RDNA4's matrix cores, which keeps long prompts fast. We could
  test it only on the RX 7900 XT: if answers look wrong, `set ROCMFPX_RDNA4_KERNELS=0` and please tell us.

## What we learned

- **RAM decides the speed.** Close other programs. On a machine that runs nothing else, `--ram-keep-gib 2` makes short
  answers about 15% faster. With 40 GB of RAM or more, all experts fit.
- **Start from a profile.** Without one, the first answers find only a third of their experts in VRAM. You can
  [make your own](../expert-handoff.md#profiles).
- **MTP yes, n-gram no.** The MTP draft makes copied text about 40% faster and short answers up to 14%. N-gram drafting
  halves the speed of copied text here.
- **One slot, f16 cache, 64k.** The sparse attention wants the f16 cache, a second slot aborts, and 64k leaves the VRAM
  to the experts.
- **Keep the model memory-mapped.** `--load-mode dio` would copy all experts into RAM.
- **Keep `-ub 2048`.** Bigger batches leave less VRAM for the experts.
- **Not tested:** vision.
