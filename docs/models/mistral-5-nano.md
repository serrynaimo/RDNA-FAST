# Mistral 5 Nano

Mistral's Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B): a 95B mixture-of-experts model with 6.7B active parameters.
Its attention layers read only the 2,048 most relevant earlier tokens, so long prompts stay fast. On a 20 GB card it
runs through [expert handoff](../expert-handoff.md): the most used experts in VRAM, the next ones in RAM, the rest read
from the SSD.

**Needs:** RDNA-FAST [v1.2.8](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.2.8) or later, a 20 GB card,
32 GB of RAM and the model on an NVMe SSD without NTFS compression. Close other programs: the experts take all the RAM
there is.

## Files

- [`NemoChonk-Nano-95B-A7B-Preview-IQ3_XXS.gguf`](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-IQ3_XXS.gguf)
  (41.4 GB), Xylolabs' 3-bit quant. It picks the same top token as Mistral's own weights 94.2% of the time (Xylolabs'
  figure).
- The chat template in this repository,
  [`models/templates/mistralai-NemoChonk.jinja`](../../models/templates/mistralai-NemoChonk.jinja), as the GGUF has
  none.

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

The sampling is Mistral's recommendation. Set `reasoning_effort` per request to `low`, `high` (the default) or `max`,
for example `"chat_template_kwargs": {"reasoning_effort": "low"}`. A load takes about 90 seconds. The expert-handoff
flags are explained in [expert-handoff.md](../expert-handoff.md#settings-for-the-best-speed).

## Speed

RX 7900 XT 20 GB, Ryzen 9 7900, 32 GB DDR5, ROCm 10.2, v1.2.8, 18 December 2026, one run of each request at reasoning
effort low, with Xylolabs' upload before the current one (40.6 GB). The first five rows with one slot and 64k of
context.

| | |
| --- | ---: |
| 6k / 24k / 48k-token prompt | 514 / 620 / 594 t/s |
| Answers, 700 tokens at temperature 1 | 48.2-54.9 t/s |
| Answers, short, with a tool call | 44.7-47.5 t/s |
| Answers after a 24k / 48k-token prompt | 49.6 / 54.7 t/s |
| Reasoning at effort high | 46.5 t/s |
| 13k / 26k-token prompt, one per slot | 579 / 582 t/s |
| Answers continuing a conversation, the other slot holding its own | 49.7-58.6 t/s |
| Two answers at once | 57 t/s together |
| A 17k-token conversation back from the SSD | 4 s instead of 33 s |

## Radeon AI PRO R9700

Not measured: we have no R9700, so please report what you see. Use the `gfx120X` package of a
[release](https://github.com/serrynaimo/RDNA-FAST/releases).

**Same command, smaller file:**
[`IQ2_S`](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-IQ2_S.gguf)
(34.0 GB, the same top token 91.1% of the time). All but a few GB of its experts should fit into VRAM, the rest into
RAM.

- **Fastest, less accurate:** the
  [`IQ2_XXS`](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf)
  (28.2 GB, 85.6%) should leave next to nothing for the CPU.
- **More accurate:** the IQ3_XXS above, with about 12 GB more of its experts in VRAM than on a 20 GB card.
- **Use v1.2.15 or later.** It picks the 2,048 tokens on RDNA4's matrix cores, with a kernel we could test only on the
  RX 7900 XT. If answers look wrong, `set ROCMFPX_RDNA4_KERNELS=0` and please tell us.

## What we learned

- **Long context holds up.** A fact hidden at 21-63% of a 6k, 24k or 48k-token prompt came back every time, and prompts
  stay near 600 t/s.
- **The expert cache learns fast.** The first answer found 34% of its experts in VRAM, the requests after it 65-80%.
- **RAM is the limit.** With 32 GB, a quarter of the experts outside VRAM come from the SSD. With 40 GB or more, all of
  them fit into RAM.
- **Context is cheap.** A token takes 8 KB of cache, so 128k take about 1 GB.
- **Not tested yet:** MTP drafting (this GGUF has no draft head) and vision.
