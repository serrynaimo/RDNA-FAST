# Jev-style decision classifier in llama-server

llama-server can answer typed questions about a text with calibrated probabilities instead of generated text:
the TypeSafe *System One* API made popular by Jev, served by an open decision model such as
[Saif](https://huggingface.co/GyrTech/saif-2b-r3), [PKU-KCL-Meteor](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-2B),
[StartLux-Decision](https://huggingface.co/startlux-models), Wald or [TinyJev](https://github.com/ankit-aglawe/tinyjev).

```
POST /v1/classifier            (alias: /v1/systemone)
{"state": "Arr, me parrot ate the treasure map again.",
 "questions": {
   "author": {"type": "choice", "instructions": "Who most likely wrote this?",
              "criteria": {"pirate": "A pirate", "grandma": "A grandmother", "robot": "A robot"}},
   "sea":    {"type": "noul",   "instructions": "Does the text mention the sea, ships or water?"},
   "chaos":  {"type": "score",  "instructions": "How chaotic is this?", "criteria": ["calm", "mild", "wild"]}}}

-> {"model": "tinyjev-4b", "latency_ms": 974,
    "answers": {"author": {"type": "choice", "choice": "pirate", "confidence": 0.6,
                           "probabilities": {"pirate": 0.735, "grandma": 0.118, "robot": 0.147}},
                "sea":    {"type": "noul", "noul": 0.0374},
                "chaos":  {"type": "score", "score": 1.9, "legend": {"0": "calm", "1": "mild", "2": "wild"},
                           "probabilities": {...}, "confidence": 0.95}}}
```

The answer shown is TinyJev-4B v1's; Saif and the other models answer in the same shape.

The routes sit behind the normal API key check. State, instructions and option descriptions may be strings, numbers,
lists or objects. The classifier is the model loaded with `-m`, on any backend; for pure CPU use `-dev none -ngl 0`
(without `-dev none` llama.cpp may still offload large matmuls to a GPU). Two model families are served, chosen by
`"family"` in `--classifier-config FILE`.

## Letter family (no head)

Most current decision models (Saif, Meteor, StartLux-Decision, Wald, decider, TinyJev v2): the options are lettered in a
text prompt and the answer is the model's next-token logits of those letters. Models that read their answer codes with
a separate readout matrix (the Decision 3.0 format of vllm-sr d3 and Meteor) get it as their output head from the
converter, zero for every token but the codes, so the letter logits are the readout's scores.

```
llama-server -m saif-2b-r3-BF16.gguf --classifier-config classifier.json -dev none -ngl 0 -c 4096 -b 4096 -ub 4096
```

```json
{"name": "saif-2b-r3", "family": "letter",
 "layout": {"option_format": "{desc}", "boolean_labels": {"false": "No / false", "true": "Yes / true"}},
 "letter": {
   "prompt": "<|im_start|>system\nYou are a decision engine. Read the state, then answer the question by replying with exactly one option key from the list. Do not explain.<|im_end|>\n<|im_start|>user\nState:\n{state}\n\nQuestion:\n{instructions}\n\nOptions:{options}\n\nReply with exactly one option key.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
   "empty_state": "(empty)", "option_line": "\n{letter}: {text}", "variants": ["{letter}"],
   "state_format": "json", "value_format": "json", "score_format": "{desc}", "noul_format": "{desc}",
   "share_prefix": false,
   "temperature": {"noul": 0.9, "choice": 1.0, "score": 1.0}}}
```

| Key | Meaning |
|---|---|
| `prompt` | the whole prompt of one question; `{state}` may appear twice. Special tokens written here (a chat template) are parsed, user text is escaped |
| `prompt_no_state`, `empty_state` | for a blank state: another prompt, or the text that stands in for the state |
| `option_line` | one option, `{letter}` is A, B, .. |
| `variants` | token spellings of a letter whose probabilities are added |
| `state_format` | `text` (labelled lines) or `json` (compact JSON; `json_index_min` adds `_index` to the items of long arrays) |
| `score_format`, `true_first`, `noul_instructions`, `same_as_name`, `strip` | how levels and yes/no are written |
| `default_instructions` | the instructions of any question that has none (`noul_instructions` wins for a yes/no question) |
| `noul_format` | a yes/no option with a description: `{name}` is its label from `layout.boolean_labels`, `{desc}` the description; default `layout.option_format` |
| `value_format` | instructions and descriptions that are not strings: `text` (labelled lines) or `json` (as Python's `json.dumps` writes them) |
| `bare_keys` | choice keys that only number the options: `positional` drops a leading `a: `, `bare` shows the description alone |
| `temperature` | a number, or a map looked up as `<type>\|<bucket>` (option count 2, 3-4, 5-8, 9+), `<type>`, `default` |
| `share_prefix` | `false` reads every question whole. Required for a GGUF with `attention.causal = false`, which also needs `-b` and `-ub` equal to `-c` |
| `style` | `ollama` (TinyJev v2): the options become the user message of Ollama's decision API, which `prompt` wraps as `{user}` |

Unless `share_prefix` is false, the questions of a request share their common token prefix (the state): it is decoded
once and each question continues from a restored copy. More than 26 options are read in chunks whose winners meet in a
final read.

## Pointer family (with a head)

TinyJev v1, Kev: add `--classifier-head FILE`, a safetensors file with `q.weight`, `q.bias`, `k.weight`, `k.bias`.
A `tinyjev.json` manifest works as the config; every key is optional:

```json
{"name": "tinyjev-4b", "family": "pointer",
 "head": {"head_dim": 256, "temperature": 1.0},
 "max_state": 8192, "max_branch": 8192, "max_options": 255,
 "layout": {
   "tokens": {"state": "<|fim_prefix|>", "question": "<|fim_middle|>", "option": "<|box_start|>",
              "close": "<|box_end|>", "decide": "<|fim_suffix|>"},
   "escape_special": true, "option_format": "{name}: {desc}",
   "boolean_labels": {"false": "no", "true": "yes"}}}
```

The prompt is `<state> text <question> instructions (<option> option <close>)* <decide>`, and the head scores the
hidden state at `<decide>` against the one at each `<close>`. With `escape_special`, `<|name|>` in user text becomes
`<¦name¦>` so it cannot forge a delimiter.

## Answer cache

`--classifier-cache DIR` keeps answers on disk: an answer depends only on the model, head and config files and on
the tokens of the state and the question, so a repeated question about the same state is answered without a decode.
Caching is per question; the response carries `"cached": true` when nothing had to be decoded. Changing the model,
head or config starts a new file; a file over 64 MiB loses its older half at the next start.

## Recommended model

For a classifier that runs on the CPU next to a chat model: [Saif 2B r3](https://huggingface.co/GyrTech/saif-2b-r3),
and on AMD Ryzen CPUs in **BF16** rather than Q8_0. It needs RDNA-FAST [v1.1.0](https://github.com/serrynaimo/RDNA-FAST/releases/tag/v1.1.0) or later. On the
[Jev Decision Index](https://huggingface.co/datasets/multimodalart/decision-index-leaderboard) it ties with PKU-KCL-Meteor
v1.5 2B at the top of the 2B models (Full 47.69 and 47.21), and it takes 3.9 GB of RAM instead of 4.8 GB.
Ryzen 9 7900, 12 threads, OpenDecision 500 and 115 requests of our own, latency weighted like our traffic (37% 21-option
choices, 63% yes/no):

| Model | Family | OpenDecision 500 | Calibration error | Own requests | Latency |
|---|---|---|---|---|---|
| TinyJev-4B v1 | pointer | 476 | | 105 | 0.86 - 0.89 s |
| StartLux-Decision v1.1 2B Instant | letter | 484 | 0.061 | 112 | 0.45 s |
| **Saif 2B r3** | letter | 488 | 0.029 | 113 | 0.48 s |
| PKU-KCL-Meteor v1.5 2B | letter | 491 | 0.030 | 111 | 0.49 s |
| Wald-4B v1.2 | letter | 488 | | 111 | 1.1 - 1.25 s |
| TinyJev-4B v2 | letter, `ollama` | 490 | | 110 | 1.9 s |

Saif 2B r3 BF16 answers a yes/no question in 0.23 - 0.33 s and a 21-option choice in 0.84 s. It was measured on
24 December 2026, Meteor and StartLux on 1 December, the other rows on the 2026-10-06 runtime. Meteor took 0.55 s in
Saif's session, so read the two as equally fast.

Saif's own engine answers `choice` and `noul` questions only. llama-server reads the levels of a `score` question like
options: on ten questions with an obvious level, 9 answers were within half a level (Meteor: 10).

BF16 against Q8_0 on the 2B size (StartLux v1, 2026-10-06 runtime): a yes/no question 0.39 s against 0.75 s, a
21-option choice 1.05 s against 2.0 s, at 3.8 GB against 2.0 GB.

**License:** Saif's model card and NOTICE say Apache-2.0. Comments in its engine code also mention a Meteor member, and
Meteor's weights are CC BY-NC 4.0, so ask the authors before commercial use. Wald-4B is another Apache-2.0 model.

No GGUF of our conversion is published. Saif reads the whole prompt in its full-attention layers, which its `config.json`
does not say, so add the key our converter looks for (it then writes `attention.causal = false`):

```
hf download GyrTech/saif-2b-r3 --local-dir saif-2b-r3
python -c "import json; p='saif-2b-r3/config.json'; c=json.load(open(p)); c['jev_prompt_attention']='bidirectional'; json.dump(c, open(p,'w'), indent=1)"
python convert_hf_to_gguf.py saif-2b-r3 --outtype bf16 --no-mtp --outfile saif-2b-r3-BF16.gguf
```

Against the model's PyTorch weights on our 115 requests the top answer is always the same and the probabilities differ by
at most 0.02. PKU-KCL-Meteor and the vllm-sr d3 models (Decision 3.0 format) convert without the extra key.

## Router mode

One public port for chat and classifier models: the router starts each model as a child from a `--models-preset`
INI and routes by the request's `"model"` (name or alias). Classifier routes whose `"model"` is missing or unknown go
to the first model with `classifier-head` or `classifier-config` in its preset; `--models-default NAME` sends other
requests without a known `"model"` to NAME, like a single-model server.

```ini
version = 1

[qwen/qwen3.8-27b]
model = Swift-1.5-Qwen3.8-27B-IQ4_XS.gguf
load-on-startup = true
gpu-keepalive-ms = 2000

[saif-2b-r3]
model = saif-2b-r3-BF16.gguf
classifier-config = classifier.json
load-on-startup = true
dev = none
ngl = 0
c = 4096
b = 4096
ub = 4096
```

```
llama-server --models-preset models.ini --models-max 0 --models-default qwen/qwen3.8-27b --port 1234
```

`--models-api-loopback-only` keeps model management (load, unload, download, delete) to loopback clients, so the API
key can be shared with outside callers. `--gpu-keepalive-ms N` touches a small buffer on each used GPU every N ms:
some Windows drivers evict an idle GPU's VRAM to system RAM once it has no display work.
