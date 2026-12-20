# Routing Trace

In every result of this repository, "real" routing is a replay of one file of expert ids that we recorded from
Qwen3-30B-A3B (48 layers, 128 experts, 8 per token). It is not the routing of DeepSeek-V3 itself.

## Contents

The file holds the top-8 expert ids of every token at layers 0, 24 and 47. It covers the first 16,384 non-system
tokens of each of ten coding-assistant sessions and contains expert ids only, with neither text nor token ids.

| Array | Shape | Content |
|---|---|---|
| `ids` | [163840, 3, 8] uint8 | the experts of each token, most probable first |
| `role` | [163840] uint8 | 1 user text (160,321 tokens), 2 tool result (2,449), 3 assistant (1,070, in six sessions) |
| `sess` | [163840] uint16 | the session, 0 to 9 |
| `cold_ids` | [32768, 3, 8] uint8 | the start of session 0, system prompt included |
| `gen_ids`, `gen_sess` | [2560, 3, 8] uint8, [2560] uint16 | 256 generated tokens per session |
| `layers` | [3] int64 | 0, 24, 47 |
| `meta` | JSON string | model, shape, layers, subset rule, source dataset |

Every session opens with 15,498 or more tokens of user text, so the cut keeps few assistant tokens.

## Recording

`capture_routing.py` loads the model with plain `transformers` and puts a forward hook on every router. The text comes
from the public Hugging Face dataset `semianalysisai/swebench-cc-traces-raw`. From each session we took the request
with the longest input, rendered it as ChatML and ran it in chunks of 4,096 tokens. Assistant positions give decode
routing under teacher forcing, and the model generated 256 more tokens per session. We cut the file from the capture
(678,293 tokens, 48 layers) with `routing_stats.py subset`. The model is licensed under Apache-2.0. The dataset has
no dataset card and therefore no stated license.

## Replay

`zmoe.workloads` reads the file named by `trace=` or `ZMOE_ROUTING_TRACE`. A prefill workload takes consecutive
tokens of user text and tool results, whereas a decode workload draws assistant positions at random.
DeepSeek-V3's shape has 256 experts, so each source expert stands for two of them. Expert e becomes 2e or 2e + 1,
and the choice is drawn uniformly for every routed token.

## Skew

`routing_stats.txt` is the output of `routing_stats.py stats` on the whole capture. We measured the following numbers
over its prefill tokens, as medians over 48 layers. The fullest expert takes 6.83 times a uniform share, and the 8
fullest experts take 27.1 % of the rows, against 6.25 % under uniform routing. The Gini coefficient is 0.554.

## Location

The trace file `qwen3_30b_a3b_swebench_cc.npz` (3.4 MB) is in this directory. Point `ZMOE_ROUTING_TRACE` at it, or
pass its path as `trace=` to `zmoe.workloads`. To record another trace, run `capture_routing.py`.
