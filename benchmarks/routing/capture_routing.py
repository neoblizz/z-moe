"""This script records the routing of an MoE model, that is, the top-k expert ids of every token at every layer of
Qwen3-30B-A3B while it reads long sessions of a coding assistant.

For each of the first --sessions sessions of the dataset, the script takes the request with the longest input and
renders it as ChatML with Qwen's tool-call convention (system prompt and tool definitions, the assistant's text,
thinking and tool calls, and the tool results). It tokenizes the result with the model's tokenizer, cuts it to
--max-tokens and runs it through the model in chunks of --chunk tokens with the key-value cache. That is a chunked
prefill, and a token's routing does not depend on the chunking. A forward hook on every router module
(Qwen3MoeTopKRouter, one per layer) stores the top-k expert ids of every token, most probable first. Every token
has a role: 0 system prompt and tool definitions, 1 user text, 2 tool result, 3 assistant. The routing at an
assistant position is what a decode step sees for that token under teacher forcing with the output the dataset
recorded, which another model wrote. After each session the model itself generates --gen tokens greedily, and
their routing is stored apart as a free-running check.

The output is an .npz file with the arrays ids [T, L, K] uint8, role [T] uint8, sess [T] uint16, gen_ids [G, L, K]
uint8 and gen_sess [G] uint16, and with meta, a JSON string. The string holds the model, E, K, H, I, L, the
dataset's name and one record per session (the session id the dataset gives, token counts, the throughput of this
run). The file holds expert ids and contains no text of the sessions and no token ids. routing_stats.py computes
the statistics of this file and cuts the small trace that zmoe.workloads replays.

The script needs the model Qwen/Qwen3-30B-A3B (Apache-2.0, 61 GB) from Hugging Face in a local directory and the
file data/train.jsonl (189 MB) of the Hugging Face dataset semianalysisai/swebench-cc-traces-raw, which has no
dataset card and so no stated license. It also needs torch, numpy and transformers, and one GPU that holds the
model in bf16 and the cache of one session. We used one MI355X and transformers 5.27.1, and the hook reads the
third output of that version's router module. transformers imports a top-level package named kernels and a FlyDSL
source checkout has one too, so run this script without FlyDSL on PYTHONPATH.
With the model on disk, the script takes 4 minutes to load it the first time. It then takes about 5 minutes for
10 sessions of 54,000 to 87,000 tokens each. Prefill runs at 4,900 to 7,800 tokens a second, and generation at
6.5 to 10.

    python benchmarks/routing/capture_routing.py --model models/qwen3-30b-a3b \
        --traces swebench_cc/data/train.jsonl --out routing_full.npz --sessions 10 --max-tokens 100000 --gen 256

This file is the script that recorded our trace, with its comments and one label of the meta record reworded. We
have not run the reworded copy.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch


def _blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return content or []


def _text_of(c):
    if isinstance(c, str):
        return c
    out = []
    for b in c or []:
        if isinstance(b, dict):
            out.append(b.get("text") or json.dumps(b))
        else:
            out.append(str(b))
    return "\n".join(out)


def render(req):
    """-> list of (role_code, text) segments in ChatML with the Qwen/Hermes tool-call convention.
    The tool prompt below is the wording of the model's own chat template (Qwen, Apache-2.0)."""
    segs = []
    sys_txt = "\n".join(b.get("text", "") for b in _blocks(req.get("system")))
    tools = req.get("tools") or []
    tool_txt = ""
    if tools:
        tool_txt = (
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            + "\n".join(
                json.dumps(
                    {
                        "type": "function",
                        "function": {
                            "name": t.get("name"),
                            "description": t.get("description", ""),
                            "parameters": t.get("input_schema", {}),
                        },
                    }
                )
                for t in tools
            )
            + "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
            '<tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
        )
    segs.append((0, "<|im_start|>system\n" + sys_txt + tool_txt + "<|im_end|>\n"))
    for m in req.get("messages") or []:
        role = m.get("role")
        if role == "assistant":
            parts = []
            for b in _blocks(m.get("content")):
                ty = b.get("type")
                if ty == "text":
                    parts.append(b.get("text", ""))
                elif ty == "thinking":
                    parts.append("<think>\n" + (b.get("thinking") or "") + "\n</think>\n")
                elif ty == "tool_use":
                    parts.append(
                        "<tool_call>\n" + json.dumps({"name": b.get("name"), "arguments": b.get("input")}) + "\n</tool_call>"
                    )
            segs.append((3, "<|im_start|>assistant\n" + "\n".join(parts) + "<|im_end|>\n"))
        else:
            for b in _blocks(m.get("content")):
                ty = b.get("type")
                if ty == "tool_result":
                    segs.append(
                        (2, "<|im_start|>user\n<tool_response>\n" + _text_of(b.get("content")) + "\n</tool_response><|im_end|>\n")
                    )
                else:
                    segs.append((1, "<|im_start|>user\n" + (b.get("text") or "") + "<|im_end|>\n"))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sessions", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=100000)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=128)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    cfg = model.config
    print(f"model loaded in {time.time()-t0:.0f}s: E={cfg.num_experts} k={cfg.num_experts_per_tok} H={cfg.hidden_size} "
          f"I={cfg.moe_intermediate_size} L={cfg.num_hidden_layers}", flush=True)

    routers = [m for _, m in model.named_modules() if type(m).__name__ == "Qwen3MoeTopKRouter"]
    assert len(routers) == cfg.num_hidden_layers, len(routers)
    cur = [None] * len(routers)

    def mk(i):
        def hook(_m, _inp, out):
            cur[i] = out[2].to(torch.uint8)  # [tokens, K] expert ids, sorted by descending router probability
        return hook

    for i, r in enumerate(routers):
        r.register_forward_hook(mk(i))

    ids_all, role_all, sess_all, gen_all, gen_sess, meta = [], [], [], [], [], []
    with open(a.traces) as f:
        for si, line in enumerate(f):
            if si >= a.sessions:
                break
            d = json.loads(line)
            reqs = [r for r in d["requests"] if r.get("messages")]
            req = max(reqs, key=lambda r: r.get("in", 0))
            toks, roles = [], []
            for code, text in render(req):
                t = tok(text, add_special_tokens=False)["input_ids"]
                toks += t
                roles += [code] * len(t)
            toks, roles = toks[: a.max_tokens], roles[: a.max_tokens]
            T = len(toks)
            x = torch.tensor(toks, device="cuda")[None]
            past = None
            sess_ids = []
            t1 = time.time()
            with torch.no_grad():
                for s in range(0, T, a.chunk):
                    o = model(input_ids=x[:, s : s + a.chunk], past_key_values=past, use_cache=True)
                    past = o.past_key_values
                    sess_ids.append(torch.stack(cur, dim=1).cpu())  # [chunk, L, K]
                t_pf = time.time() - t1
                # free-running greedy decode from the end of the session
                g = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
                o = model(input_ids=torch.tensor(g, device="cuda")[None], past_key_values=past, use_cache=True)
                past = o.past_key_values
                nxt = o.logits[:, -1].argmax(-1, keepdim=True)
                gtxt = []
                t2 = time.time()
                for _ in range(a.gen):
                    o = model(input_ids=nxt, past_key_values=past, use_cache=True)
                    past = o.past_key_values
                    gen_all.append(torch.stack(cur, dim=1).cpu())  # [1, L, K]
                    gen_sess.append(si)
                    gtxt.append(int(nxt))
                    nxt = o.logits[:, -1].argmax(-1, keepdim=True)
                t_dec = time.time() - t2
            del past, o
            torch.cuda.empty_cache()
            ids_all.append(torch.cat(sess_ids))
            role_all += roles
            sess_all += [si] * T
            rc = np.bincount(np.array(roles), minlength=4).tolist()
            meta.append({"session": d["id"], "source_in": req.get("in"), "qwen_tokens": T, "role_counts": rc,
                         "prefill_tok_per_s": T / t_pf, "decode_tok_per_s": a.gen / max(t_dec, 1e-9)})
            print(si, meta[-1], "| generated:", repr(tok.decode(gtxt)[:160]), flush=True)

    ids = torch.cat(ids_all).numpy()
    gen = torch.cat(gen_all).numpy() if gen_all else np.zeros((0,) + ids.shape[1:], np.uint8)
    np.savez_compressed(
        a.out, ids=ids, role=np.array(role_all, np.uint8), sess=np.array(sess_all, np.uint16), gen_ids=gen,
        gen_sess=np.array(gen_sess, np.uint16),
        meta=json.dumps({"model": "Qwen/Qwen3-30B-A3B", "E": cfg.num_experts, "K": cfg.num_experts_per_tok,
                         "H": cfg.hidden_size, "I": cfg.moe_intermediate_size, "L": cfg.num_hidden_layers,
                         "text": "semianalysisai/swebench-cc-traces-raw data/train.jsonl", "sessions": meta}),
    )
    print("saved", a.out, ids.shape, gen.shape)


if __name__ == "__main__":
    main()
