#!/usr/bin/env python3
"""This script runs the correctness matrix, in which 350 rows of shape, routing and grid size are compared with the
fp64 reference.

The script shows that the kernel's output is inside the tolerance of `zmoe.tolerance`, apart from elements that
are explained as rounding ties of the intermediate h, for grid sizes 1, 2, 7, 64, 255, 256 and 257, on every
routing we could think of, and that it repeats bit for bit. A row is one (shape, weights, routing, grid) and
consists of 20 full calls, each into an output filled with NaN.

The small shape (E 128, K 8, H 256, I 512) is run with MXFP4 and with bf16 weights. The dsv3 shape is the
DeepSeek-V3 layer (E 256, K 8, H 7168, I 2048) with MXFP4 weights, and the tp8 shape is one of eight
tensor-parallel shards of it (I 256) with MXFP4 weights.
The routings are uniform, Zipf, replayed prefill and decode, all tokens on one set of experts, one token, fewer
routes than workgroups, 40 experts used and the rest empty, and ragged row counts (1 to M rows an expert, none a
multiple of the tile height). On the two large shapes the balanced 4,096-token point is run as well. A second block
repeats some of these routings on other weights and seeds.

The err/tol column is the largest |y - bf16(ref)| / (2 ulp + 1e-3 rms(ref)) over the elements, so a value up to 1
means every element is inside. The outside column counts the elements above 1, and the ties column says whether
those are rounding ties of the intermediate h. The kernel rounds h to bf16 from fp32 accumulators and the reference
rounds it from fp64, so an h that lies within 0.001 ulp of a tie can go the other way (see `explain_ties`). The rep
column counts the launches whose bits equal the first one's, and the st column is the status word, the retries and
the fallbacks of the op.

The status of a row is PASS (no NaN, nothing outside, all launches bit-equal, status 0, no retry), PASS(ties) (the
same, with elements outside that are all explained as ties of h), and FAIL otherwise. A FAIL row is printed with
its numbers.

The script needs one MI355X with about 40 GB free, FlyDSL, and the routing trace
(--trace FILE or ZMOE_ROUTING_TRACE).
A run takes 7 minutes when the kernels are in FlyDSL's cache. A first run also compiles about 20 builds.

    python benchmarks/correctness_matrix.py --trace routing_trace.npz
    python benchmarks/correctness_matrix.py --shapes small --launches 5 --trace routing_trace.npz

The exit status is 1 when a row fails.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # the checkout, so that `import zmoe` works without an install

import torch  # noqa: E402

from zmoe import backend, workloads  # noqa: E402

GRIDS = [1, 2, 7, 64, 255, 256, 257]
MIN_EFFECT = 1e-4  # a tie flip is a candidate when it moves some element by this much of rms(ref): a tenth of the smallest tolerance
FAR = 1e-3  # a flip counts as a tie only when the exact h is within this many bf16 ulp of the tie (we saw at most 6e-5)
SHAPE_NAMES = {"small": "small", "dsv3": "dsv3", "tp8": "dsv3_tp8"}
TP8_DRAWS = [(257, 711), (300, 709), (1500, 702), (1500, 708), (1500, 709)]  # (tokens, seed): uniform routing, weights of seed 9
DEV = "cuda"
TRACE = [None]  # the routing trace file of this run


def explain_ties(inp, y, ref, window=0.03, max_flips=4, min_effect=MIN_EFFECT):
    """Check, token by token, whether the elements outside the tolerance are rounding ties of the intermediate h.

    A neuron whose exact h lies within `window` ulp of a bf16 rounding tie may be rounded to the other neighbor.
    That moves the token's output row by w * ulp(h_j) * down[:, j]. For every token with an element outside the
    tolerance, choose at most `max_flips` such neurons. Choose them greedily among the 64 candidates nearest their
    tie, each time the one that removes the most elements outside. If that does not clear the token, use a
    least-squares fit over all candidates, rounded to 0 or 1. Then require that with exactly those neurons rounded
    the other way EVERY element of the token is inside the unchanged tolerance.

    A candidate is a near-tie neuron whose flip can move some element of the row by `min_effect` * rms(ref). The
    distance from the tie and the size of the flip are taken in the binade of the exact h.

    Returns (adjusted reference, flips, tokens, largest distance from its tie of a flipped neuron in ulp, tokens
    not cleared). The caller also requires every flipped neuron within FAR of its tie. An error of the kernel is
    not a sum of at most four whole flips of neurons that sit on a tie.
    """
    W, x, ids, tw = inp.W, inp.x.double(), inp.topk_ids, inp.topk_weights
    rb = ref.float().to(torch.bfloat16).double()
    rms = ref.pow(2).mean().sqrt()

    def outside(yt, rt):
        r = rt.float().to(torch.bfloat16).double()
        ulp = torch.pow(2.0, torch.floor(torch.log2(r.abs().clamp_min(1e-30))) - 7)
        return int(((yt - r).abs() > 2 * ulp + 1e-3 * rms).sum())

    ulp_y = torch.pow(2.0, torch.floor(torch.log2(rb.abs().clamp_min(1e-30))) - 7)
    bad_tokens = torch.unique(((y.double() - rb).abs() > 2 * ulp_y + 1e-3 * rms).nonzero()[:, 0]).tolist()
    adj, n_flips, far, failed = ref.clone(), 0, 0.0, 0
    for t in bad_tokens:
        cols, dist = [], []
        for s in range(ids.shape[1]):
            e = int(ids[t, s])
            if e < 0:
                continue
            h = torch.nn.functional.silu(W.gate[e].double() @ x[t]) * (W.up[e].double() @ x[t])
            hb = h.float().to(torch.bfloat16).double()
            # The ulp of the binade of the exact h is the distance between its two bf16 neighbors, and the tie is
            # their midpoint. (The ulp of the rounded h is twice that when h rounds up to a power of two.)
            m, ex = torch.frexp(h.abs().clamp_min(1e-300))
            ulp = torch.ldexp(torch.ones_like(m), ex - 8)
            q = m * 256.0
            d = ((q - torch.floor(q)) - 0.5).abs()
            # A flip that moves no element of the row by min_effect * rms cannot be what pushes one out.
            near = (d < window) & (h != hb) & (float(tw[t, s]) * ulp * W.down[e].abs().amax(dim=0).double() >= min_effect * rms)
            j = near.nonzero()[:, 0]
            cols.append(W.down[e][:, j].double() * (float(tw[t, s]) * torch.sign(h - hb)[j] * ulp[j])[None, :])
            dist.append(d[j])
        A, dist = torch.cat(cols, dim=1), torch.cat(dist)
        yt = y[t].double()
        pick = None
        if A.shape[1]:
            f = torch.zeros(A.shape[1], dtype=A.dtype, device=A.device)
            order = torch.argsort(dist).tolist()[:64]
            for _ in range(max_flips):
                cur = outside(yt, ref[t] + A @ f)
                if cur == 0:
                    break
                best, bi = cur, None
                for i in order:  # nearest the tie first: among equals the nearest wins
                    if f[i]:
                        continue
                    f[i] = 1
                    n = outside(yt, ref[t] + A @ f)
                    f[i] = 0
                    if n < best:
                        best, bi = n, i
                if bi is None:
                    break
                f[bi] = 1
            if outside(yt, ref[t] + A @ f) == 0:
                pick = f
            else:
                c = torch.linalg.lstsq(A, (yt - ref[t])[:, None]).solution[:, 0]
                f = torch.round(c).clamp(0, 1)
                if int(f.sum()) <= max_flips and outside(yt, ref[t] + A @ f) == 0:
                    pick = f
        if pick is None:
            failed += 1
            continue
        adj[t] = ref[t] + A @ pick
        n_flips += int(pick.sum())
        if int(pick.sum()):
            far = max(far, float(dist[pick.bool()].max()))
    return adj, n_flips, len(bad_tokens), far, failed


def draw(M, routing, W, seed):
    return workloads.make_inputs(M, routing, W, seed, trace=TRACE[0])


def custom(W, M, ids, name, seed=0):
    """A call with hand-made expert ids. Its x and token weights are those of the uniform draw of `seed`."""
    base = workloads.make_inputs(M, weights=W, seed=seed)
    ids = torch.as_tensor(ids, dtype=torch.int32, device=DEV).contiguous()
    assert ids.shape == (M, W.K) and all(len(set(r)) == W.K for r in ids.tolist())
    return workloads.MoEInputs(W, M, name, seed, base.x, ids, base.topk_weights)


def subset_ids(M, K, n, step, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(M, n, generator=g).topk(K, dim=1).indices * step + 5).tolist()


def ragged_ids(M, K):
    out = []
    for t in range(M):
        c = [j for j in range(24) if t % (j + 1) == 0][: K - 1]  # expert j takes every (j + 1)-th token
        c += [100 + (t * 7 + i) % 23 for i in range(K - len(c))]
        out.append(c)
    return out


def cases(shape, W):
    K, E = W.K, W.E
    big = shape in ("dsv3", "dsv3_tp8")
    one = [[7, 0, 1, 2, 3, 4, 5, E - 1]] * (200 if big else 100)
    cs = [
        ("uniform", draw(1024 if big else 300, "uniform", W, 11)),
        ("zipf(1)", draw(512 if big else 300, "zipf", W, 12)),
        ("real replay (prefill)", draw(2048 if big else 300, "replay:prefill", W, 13)),
        ("real replay (decode)", draw(64, "replay:decode", W, 14)),
        ("all tokens on one expert set", custom(W, len(one), one, "one-expert")),
        ("M = 1", draw(1, "uniform", W, 15)),
        ("M*K < g (M = 4)", draw(4, "uniform", W, 16)),
        ("empty experts (40 used)", custom(W, 64, subset_ids(64, K, 40, 3, 17), "empty")),
        ("ragged row blocks", custom(W, 333 if big else 77, ragged_ids(333 if big else 77, K), "ragged")),
    ]
    if big:
        cs.append(("showcase: balanced", draw(4096, "balanced", W, 0)))
    return cs


def other_draws(shape, W):
    """The second block, with other weights (seed 7, and seed 9 for the shard) and other routing seeds. It holds
    the draws on which elements outside the tolerance were first found."""
    if shape == "dsv3_tp8":
        return [(f"tp8 draw: uniform, seed {sd}", draw(M, "uniform", W, sd)) for M, sd in TP8_DRAWS]
    if shape == "dsv3":
        return [("other draw: real prefill, seed 7", draw(2048, "replay:prefill", W, 7)),
                ("other draw: showcase, seed 5", draw(4096, "balanced", W, 5)),
                ("other draw: uniform, seed 23", draw(1024, "uniform", W, 23)),
                ("other draw: zipf(1), seed 29", draw(2048, "zipf", W, 29))]  # fmt: skip
    return [("other draw: uniform, seed 41", draw(300, "uniform", W, 41)),
            ("other draw: zipf(1), seed 42", draw(300, "zipf", W, 42)),
            ("other draw: real prefill, seed 43", draw(300, "replay:prefill", W, 43))]  # fmt: skip


def measure(y, ref):
    """(largest err/tol, elements outside, any NaN, rms error over rms(ref)) of y against the fp64 reference."""
    yk = y.double()
    rb = ref.float().to(torch.bfloat16).double()
    d = (yk - rb).abs()
    rms = ref.pow(2).mean().sqrt()
    ulp = torch.pow(2.0, torch.floor(torch.log2(rb.abs().clamp_min(1e-30))) - 7)
    q = d / (2 * ulp + 1e-3 * rms)
    return float(q.max()), int((q > 1).sum()), bool(torch.isnan(yk).any()), float((yk - ref).pow(2).mean().sqrt() / rms)


def run(shape, wfmt, launches, rows, wseed=3, fast=False):
    """Append the rows of one (shape, weight format, weights seed) to `rows` and print them."""
    W = workloads.make_weights(shape, wfmt, seed=wseed)
    if wfmt == "mxfp4":
        op = backend.kernel_op(W.H, W.I, W.E, W.K, packed=W.packed(), fast=fast)
    else:
        op = backend.kernel_op(W.H, W.I, W.E, W.K, weights=(W.gate, W.up, W.down), fast=fast)
    for name, inp in cases(shape, W) if wseed == 3 else other_draws(shape, W):
        M = inp.M
        ref = inp.reference()
        c = inp.counts
        seen, bits_g = {}, set()
        for g in GRIDS:
            t0 = time.time()
            ys = []
            for _ in range(launches):
                y = torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV)
                op(inp.x, inp.topk_ids, inp.topk_weights, g=g, y=y)
                ys.append(y.view(torch.int16).clone())
            rep = sum(int(torch.equal(ys[0], v)) for v in ys)
            y = ys[0].view(torch.bfloat16)
            q, nbad, nan, rel = measure(y, ref)
            st = (op.status(), op.retries, op.fallbacks)
            key = hash(ys[0].cpu().numpy().tobytes())
            bits_g.add(key)
            ties, ok_ties = "-", True
            if nbad and not nan:
                if key not in seen:
                    adj, nfl, ntok, far, failed = explain_ties(inp, y, ref)
                    _, nb2, _, _ = measure(y, adj)
                    if nb2 == 0 and not failed and far <= FAR:
                        seen[key] = (f"all ({nfl} flips, {ntok} tok, {far:.0e} ulp)", True)
                    else:
                        seen[key] = (f"NOT explained ({nb2} left, {far:.0e} ulp)", False)
                ties, ok_ties = seen[key]
            good = (not nan) and rep == launches and st[0] == 0 and st[1] == 0
            status = "FAIL" if not good or not ok_ties else "PASS" if nbad == 0 else "PASS(ties)"
            r = dict(shape=shape, weights=wfmt, routing=name, M=M, tile_rows=op.tile_height(M), active=inp.active,
                     rows_min=int(c[c > 0].min()), rows_max=int(c.max()), grid=g, err_over_tol=q, outside=nbad,
                     elements=M * W.H, ties=ties, rel_rms=rel, rep=rep, launches=launches, st=st, status=status,
                     seconds=time.time() - t0)  # fmt: skip
            rows.append(r)
            print(f"{shape:8s} {wfmt:5s} {name:34s} {M:5d} {r['tile_rows']:4d} {inp.active:4d} {r['rows_min']:4d}..{r['rows_max']:<5d} {g:4d} "
                  f"{q:8.3f} {nbad:6d} {ties:34s} {rel:9.2e} {rep:3d}/{launches:<3d} {str(st):12s} {status}", flush=True)  # fmt: skip
        rows[-1]["bit_equal_over_grids"] = len(bits_g) == 1
        print(f"#        {name}: outputs bit-equal over the 7 grids: {len(bits_g) == 1} ({len(bits_g)} distinct)", flush=True)
        q0, nb0, _, _ = measure(y, inp.reference(round_h=False))
        rows[-1]["unrounded_ref"] = (q0, nb0)
        print(f"#        {name}: against the reference WITHOUT bf16 rounding of h (grid {GRIDS[-1]}): err/tol {q0:.3f}, "
              f"outside {nb0} of {M * W.H} ({100.0 * nb0 / (M * W.H):.2f} %)", flush=True)  # fmt: skip
        inp._ref.clear()
    del op, W
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="example:  python benchmarks/correctness_matrix.py --trace routing_trace.npz")
    ap.add_argument("--shapes", default="small,dsv3,tp8", help="a subset of small,dsv3,tp8 (default: all three, 350 rows)")
    ap.add_argument("--launches", type=int, default=20, help="calls per row")
    ap.add_argument("--fast", action="store_true", help="the fast variant (fast=True)")
    ap.add_argument("--trace", default=None, metavar="FILE", help="the routing trace (default: the environment variable ZMOE_ROUTING_TRACE)")
    ap.add_argument("--json", default="", metavar="FILE", help="also write the rows to FILE")
    a = ap.parse_args()
    ok, why = backend.kernel_available()
    if not ok:
        sys.exit(f"correctness_matrix: the kernel cannot run here: {why}")
    TRACE[0] = a.trace
    workloads.SHAPES.setdefault("small", (128, 8, 256, 512))
    print(f"# Z-MoE correctness matrix: {'fast variant' if a.fast else 'default'}, {a.launches} launches per row; "
          f"torch {torch.__version__}; {torch.cuda.get_device_name(0)}")  # fmt: skip
    print(f"# {'shape':6s} {'wts':5s} {'routing':34s} {'M':>5s} {'rows':>4s} {'act':>4s} {'rows/expert':11s} {'g':>4s} {'err/tol':>8s} "
          f"{'outside':>6s} {'ties':34s} {'rel_rms':>9s} {'rep':7s} {'st,retry,fb':12s} status")  # fmt: skip
    t0, rows, shapes = time.time(), [], a.shapes.split(",")
    for shape in shapes:
        if shape == "small":
            run("small", "mxfp4", a.launches, rows, fast=a.fast)
            run("small", "bf16", a.launches, rows, fast=a.fast)
        else:
            run(SHAPE_NAMES[shape], "mxfp4", a.launches, rows, fast=a.fast)
    for shape in shapes:  # the second block: weights of seed 7 (the shard: seed 9)
        run(SHAPE_NAMES[shape], "mxfp4", a.launches, rows, wseed=9 if shape == "tp8" else 7, fast=a.fast)
    tie = [r for r in rows if r["status"] == "PASS(ties)"]
    if tie:
        worst = max(float(r["ties"].split(", ")[-1].split(" ")[0]) for r in tie)
        print(f"# rows with elements outside the tolerance: {len(tie)}; elements outside per row {min(r['outside'] for r in tie)}.."
              f"{max(r['outside'] for r in tie)}; all cleared by flipping at most 4 neurons per token, each within {worst:.0e} ulp "
              f"of a bf16 rounding tie of h (limit {FAR:.0e})")  # fmt: skip
    n = {k: sum(r["status"] == k for r in rows) for k in ("PASS", "PASS(ties)", "FAIL")}
    print(f"# TOTAL rows {len(rows)}: PASS {n['PASS']}, PASS(ties) {n['PASS(ties)']}, FAIL {n['FAIL']}; launches {sum(r['launches'] for r in rows)}; "
          f"rows that do not repeat bit for bit {sum(r['rep'] != r['launches'] for r in rows)}; rows with a status word or a retry "
          f"{sum(r['st'][0] != 0 or r['st'][1] != 0 for r in rows)}; largest err/tol {max(r['err_over_tol'] for r in rows):.3f}; "
          f"largest outside {max(r['outside'] for r in rows)}; {time.time() - t0:.0f} s")  # fmt: skip
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh)
    return 1 if n["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
