"""This script computes statistics of a routing capture and cuts the small trace file that zmoe.workloads replays.

    python benchmarks/routing/routing_stats.py stats routing_full.npz --json routing_stats.json > routing_stats.txt
    python benchmarks/routing/routing_stats.py subset routing_full.npz routing_trace.npz \
        --layers 0,24,47 --per-session 16384 --cold 32768

Both commands read the .npz that capture_routing.py writes. They need numpy and no GPU.

`stats` prints, per pool of tokens and per layer, how unevenly the experts are loaded over the whole capture (the
fullest expert against a uniform share, the share of the 8 fullest, the Gini coefficient, experts never used), and
then statistics per call. A call is one invocation of an MoE layer with M tokens:
    prefill   M consecutive new tokens (user text and tool results, in session order, sessions concatenated)
    cold      M consecutive tokens from the start of a session (system prompt and tool definitions first)
    decode    M tokens drawn at random from the assistant positions of all sessions (decode under teacher forcing)
    gen       M tokens drawn at random from the free-running greedy generations
    uniform / zipf   synthetic references with the same E and K, defined as in zmoe/workloads.py
The statistics per call are the number of active experts, the rows of the fullest expert over the mean (k M / E),
the coefficient of variation of the rows per expert, the share of the rows on the 8 fullest experts, and three
numbers for tiles of 64 rows. These three are the number of tiles sum_e ceil(c_e / 64), fill = k M / (64 tiles),
and the share of rows in tiles that are not full. Every number is the median over the layers and --nsamp
samples. We measured a run time of 2 s on one CPU core for a file of 3 layers, and we did not time the 48
layers of a whole capture.

`subset` keeps the layers of --layers and, of every session, the first --per-session tokens that are not system
prompt or tool definitions. It stores the first --cold tokens of the first session as cold_ids, keeps the generated
tokens, and adds two fields to the meta string (the layers, and the rule in words). The trace of our experiments
was cut with the second command above.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

MS = (1, 4, 16, 64, 256, 1024, 4096, 8192)
BM = 64


def call_stats(ids, E):
    """ids [M, K] -> tuple of the statistics, in the order of COLS."""
    M, K = ids.shape
    c = np.bincount(ids.reshape(-1), minlength=E).astype(np.float64)
    mean = K * M / E
    tiles = np.ceil(c / BM).sum()
    partial_rows = (c % BM).sum()
    cs = np.sort(c)[::-1]
    return (
        (c > 0).sum(),  # active
        c.max() / mean,  # max over mean
        c.std() / mean,  # cv
        cs[:8].sum() / c.sum(),  # top-8 share
        tiles,
        K * M / (BM * tiles),  # fill
        partial_rows / c.sum(),
        c.max(),
    )


COLS = ["active", "max_over_mean", "cv", "top8_share", "tiles64", "fill64", "rows_in_partial_tiles", "max_rows"]


def synth(M, E, K, kind, rng):
    if kind == "uniform":
        return np.argsort(rng.random((M, E)), axis=1)[:, :K]
    logp = -np.log(np.arange(1, E + 1))
    g = logp[None, :] - np.log(-np.log(np.clip(rng.random((M, E)), 1e-300, None)))
    return np.argsort(-g, axis=1)[:, :K]


def pools(z):
    ids, role, sess = z["ids"], z["role"], z["sess"]
    new = np.flatnonzero((role == 1) | (role == 2))
    dec = np.flatnonzero(role == 3)
    return ids, new, dec


def sample_call(kind, M, layer, z, P, rng, E, K):
    ids, new, dec = P
    if kind == "prefill":
        s = int(rng.integers(0, len(new)))
        idx = new[(s + np.arange(M)) % len(new)]
        return ids[idx, layer]
    if kind == "cold":
        sess = z["sess"]
        starts = np.flatnonzero(np.r_[True, sess[1:] != sess[:-1]])
        s = int(starts[rng.integers(0, len(starts))])
        return ids[(s + np.arange(M)) % len(ids), layer]
    if kind == "decode":
        return ids[rng.choice(dec, M, replace=M > len(dec)), layer]
    if kind == "gen":
        g = z["gen_ids"]
        return g[rng.choice(len(g), M, replace=M > len(g)), layer]
    return synth(M, E, K, kind, rng)


def cmd_stats(path, js, nsamp):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    E, K, L = meta["E"], meta["K"], z["ids"].shape[1]
    P = pools(z)
    ids, new, dec = P
    rng = np.random.default_rng(0)
    print(f"tokens {len(ids)}  new(user+tool) {len(new)}  assistant {len(dec)}  generated {len(z['gen_ids'])}  layers {L}  E {E} K {K}")
    out = {"meta": meta, "tokens": int(len(ids)), "new_tokens": int(len(new)), "assistant_tokens": int(len(dec)),
           "generated_tokens": int(len(z["gen_ids"])), "calls": [], "global": {}}
    # long-run load per expert (all tokens of a pool), per layer
    for name, sel in (("prefill", new), ("decode", dec), ("all", np.arange(len(ids)))):
        hot, gini, dead, top8 = [], [], [], []
        for l in range(L):
            c = np.bincount(ids[sel, l].reshape(-1), minlength=E).astype(np.float64)
            p = np.sort(c / c.sum())
            hot.append(p[-1] * E)
            top8.append(p[-8:].sum())
            gini.append(1 - 2 * np.sum(np.cumsum(p)) / E + 1 / E)
            dead.append(int((c == 0).sum()))
        out["global"][name] = {"hottest_over_uniform": hot, "gini": gini, "dead_experts": dead, "top8_share": top8}
        print(f"long-run load [{name}]: hottest expert / uniform: median over layers {np.median(hot):.2f} (min {min(hot):.2f} max {max(hot):.2f} at layer {int(np.argmax(hot))}); "
              f"top-8 share median {np.median(top8):.3f} (uniform {8/E:.3f}); Gini median {np.median(gini):.3f} max {max(gini):.3f}; never-used experts max {max(dead)}")
    kinds = ["prefill", "cold", "decode", "gen", "uniform", "zipf"]
    print("\nper-call medians over (layer, sample); [p10, p90] in brackets for active and fill64")
    print(f"{'kind':8s} {'M':>5s} | {'active':>18s} | max/mean | cv    | top8  | {'tiles64':>7s} | {'fill64':>18s} | partial-row share | max rows")
    for M in MS:
        for kind in kinds:
            rows = []
            layers = range(L) if kind not in ("uniform", "zipf") else range(4)
            for l in layers:
                for _ in range(nsamp):
                    rows.append(call_stats(sample_call(kind, M, l, z, P, rng, E, K), E))
            r = np.array(rows)
            med, p10, p90 = np.median(r, 0), np.percentile(r, 10, 0), np.percentile(r, 90, 0)
            out["calls"].append({"kind": kind, "M": M, "median": dict(zip(COLS, med.tolist())),
                                 "p10": dict(zip(COLS, p10.tolist())), "p90": dict(zip(COLS, p90.tolist()))})
            print(f"{kind:8s} {M:5d} | {med[0]:5.0f} [{p10[0]:4.0f},{p90[0]:4.0f}] | {med[1]:8.2f} | {med[2]:5.2f} | {med[3]:5.3f} | {med[4]:7.0f} | "
                  f"{med[5]:5.3f} [{p10[5]:.3f},{p90[5]:.3f}] | {med[6]:17.3f} | {med[7]:6.0f}")
        print()
    if js:
        json.dump(out, open(js, "w"), indent=1)


def cmd_subset(path, small, layers, per_session, cold):
    z = np.load(path)
    ids, role, sess = z["ids"], z["role"], z["sess"]
    keep = []
    for s in np.unique(sess):
        i = np.flatnonzero((sess == s) & (role != 0))[:per_session]
        keep.append(i)
    keep = np.concatenate(keep)
    c0 = np.flatnonzero(sess == sess[0])[:cold]
    meta = json.loads(str(z["meta"]))
    meta["layers"] = layers
    meta["subset"] = f"non-system tokens, first {per_session} per session; cold = first {cold} tokens of session 0"
    np.savez_compressed(
        small, ids=ids[keep][:, layers], role=role[keep], sess=sess[keep], cold_ids=ids[c0][:, layers],
        gen_ids=z["gen_ids"][:, layers], gen_sess=z["gen_sess"], layers=np.array(layers), meta=json.dumps(meta),
    )
    print("subset", small, ids[keep][:, layers].shape, "cold", ids[c0][:, layers].shape, "gen", z["gen_ids"][:, layers].shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stats", "subset"])
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--json")
    ap.add_argument("--nsamp", type=int, default=6)
    ap.add_argument("--layers", default="0,24,47")
    ap.add_argument("--per-session", type=int, default=24576)
    ap.add_argument("--cold", type=int, default=32768)
    x = ap.parse_args()
    if x.cmd == "stats":
        cmd_stats(x.a, x.json, x.nsamp)
    else:
        cmd_subset(x.a, x.b, [int(v) for v in x.layers.split(",")], x.per_session, x.cold)
