# The routing trace: data card

"Real" routing in every result of this repository is a replay of one file of expert ids, recorded from
Qwen3-30B-A3B (48 layers, 128 experts, 8 per token). It is not DeepSeek-V3's own routing.

## What the file holds

The file holds the top-8 expert ids of every token at layers 0, 24 and 47, for the first 16,384 non-system tokens of
each of ten coding-assistant sessions. It holds expert ids only: no text and no token ids.

| Array | Shape | Content |
|---|---|---|
| `ids` | [163840, 3, 8] uint8 | the experts of each token, most probable first |
| `role` | [163840] uint8 | 1 user text (160,321 tokens), 2 tool result (2,449), 3 assistant (1,070, in six sessions) |
| `sess` | [163840] uint16 | the session, 0 to 9 |
| `cold_ids` | [32768, 3, 8] uint8 | the start of session 0, system prompt included |
| `gen_ids`, `gen_sess` | [2560, 3, 8] uint8, [2560] uint16 | 256 generated tokens per session |
| `layers` | [3] int64 | 0, 24, 47 |
| `meta` | JSON string | model, shape, layers, subset rule, source dataset |

A session opens with 15,498 or more tokens of user text, so the cut keeps few assistant tokens.

## How we recorded it

`capture_routing.py` loads the model with plain `transformers` and puts a forward hook on every router. The text is
the public Hugging Face dataset `semianalysisai/swebench-cc-traces-raw`: of each session the request with the longest
input, rendered as ChatML and run in chunks of 4,096 tokens. Assistant positions give decode routing under teacher
forcing, and the model generated 256 more tokens per session. `routing_stats.py subset` cut the file from the
capture (678,293 tokens, 48 layers). The model is Apache-2.0. The dataset has no dataset card and so no stated
license.

## How the package replays it

`zmoe.workloads` reads the file named by `trace=` or `ZMOE_ROUTING_TRACE`. Prefill takes consecutive tokens of user
text and tool results; decode draws assistant positions at random. For the 256 experts of DeepSeek-V3's shape each
source expert stands for two: expert e becomes 2e or 2e + 1, drawn uniformly per routed token.

## How skewed it is

`routing_stats.txt` is the output of `routing_stats.py stats` on the whole capture. Over its prefill tokens (measured,
medians over 48 layers) the fullest expert takes 6.83 times a uniform share, the 8 fullest take 27.1 % of the rows
(uniform: 6.25 %), and the Gini coefficient is 0.554.

## Where the file is

The trace file is in this directory: `qwen3_30b_a3b_swebench_cc.npz` (3.4 MB). Point `ZMOE_ROUTING_TRACE` at it, or pass its path as `trace=` to `zmoe.workloads`. To record another, run `capture_routing.py`.
