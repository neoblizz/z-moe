"""This script runs the correctness matrix of grids x routing x shape x weight format
against the fp64 reference.

    python tests/kernel/goal_matrix.py [--shapes small,dsv3,tp8] [--launches 20] [--json out.json]

The exit status is 1 when a row fails.  A row passes when no element is NaN, all launches of the row return
the same bits, the status is 0 without a retry, and either no element is outside the tolerance or every
element outside it is explained by rounding ties of h (explain_ties).  The tests import its helpers.
"""

import argparse
import json
import sys
import time

import torch

from support import inputs
from zmoe.kernel import cut as ZC
from zmoe.kernel import op as ZO

MIN_EFFECT = 1e-4  # explain_ties: a tie flip is a candidate if it moves some element by >= this * rms(ref) (a tenth of the smallest tolerance)


def explain_ties(inp, y, ref, window=0.03, max_flips=4, min_effect=MIN_EFFECT):
    """Rounding ties of the intermediate h, checked directly (replaces tests/kernel/test_bf16_basics.py
    explain_h_flips here, whose least-squares coefficient test (every coefficient within 0.35 of 0 or 1) rejects
    genuine ties when several near-tie candidates are correlated: DeepSeek-V3 real prefill M 2048 seed 7).

    The kernel rounds h to bf16 from fp32 accumulators, the reference from fp64.  A neuron whose exact h is within
    `window` ulp of a bf16 rounding tie may be rounded to the other neighbor; that moves the token's output row by
    w * ulp(h_j) * W2[:, j].  For every token with an element outside tolerance: choose at most `max_flips` such
    neurons (greedily among the 64 candidates nearest their tie: the one that removes most out-of-tolerance
    elements; if that does not clear the token, a least-squares fit over all candidates rounded to 0 / 1) and REQUIRE that with exactly those neurons
    rounded the other way EVERY element of the token is inside the unchanged tolerance.  Returns (adjusted
    reference, flips, tokens, largest distance from the tie of a flipped neuron in ulp, tokens not cleared).
    A defect of the kernel is not a sum of at most four whole near-tie flips.

    Candidates: a near-tie neuron j of expert e is a candidate if its flip can move some element of the
    row by at least `min_effect` * rms(ref), i.e. w * ulp(h_j) * max_i |W2_e[i, j]| >= min_effect * rms (the smallest
    tolerance of an element is 1e-3 rms).  An earlier filter was w * ulp(h_j) >= 2e-3 rms / 0.3 (min_effect =
    None gives it back): it assumed |W2| <= 0.3 AND that only a flip worth two tolerances matters.  On a shape with a
    short intermediate (TP8 shard, I = 256: |W2| up to 0.375, a tie of an h near 1 is worth 1.0 - 1.7 tolerances) it
    dropped the very neuron that had flipped (exact h 6e-6 ulp from its tie) and reported the token as not cleared.
    In the same change the distance from the tie and the size of the flip are taken in the binade of the exact h (they
    were taken in the binade of the rounded h, wrong by a factor 2 when h rounds up to a power of two).
    What is ACCEPTED did not change: at most `max_flips` neurons per token, all inside `window`, every element of the
    token inside the unchanged tolerance; the callers additionally require every flipped neuron within FAR of its tie."""
    W, x, ids, tw = inp.W, inp.x.double(), inp.topk_ids, inp.topk_w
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
            h = torch.nn.functional.silu(W.Wg[e].double() @ x[t]) * (W.Wu[e].double() @ x[t])
            hb = h.float().to(torch.bfloat16).double()
            if min_effect is None:  # the candidates of the earlier filter (kept for the regression tests): ulp of the ROUNDED h, constant filter
                ulp = torch.pow(2.0, torch.floor(torch.log2(hb.abs().clamp_min(1e-30))) - 7)
                d = (((h - hb).abs() / ulp) - 0.5).abs()
                near = (d < window) & (float(tw[t, s]) * ulp >= 2e-3 * rms / 0.3)
            else:
                # ulp of the binade of the EXACT h = the distance between its two bf16 neighbors; the tie is their
                # midpoint.  (The ulp of the rounded h is twice that when h rounds UP to a power of two: such a tie
                # measured as 0.25 ulp away and its flip as twice its size, so it could never be cleared.)
                m, ex = torch.frexp(h.abs().clamp_min(1e-300))
                ulp = torch.ldexp(torch.ones_like(m), ex - 8)
                q = m * 256.0
                d = ((q - torch.floor(q)) - 0.5).abs()
                # a flip that moves no element of the row by min_effect * rms cannot be what pushes one out
                near = (d < window) & (h != hb) & (float(tw[t, s]) * ulp * W.W2[e].abs().amax(dim=0).double() >= min_effect * rms)
            j = near.nonzero()[:, 0]
            cols.append(W.W2[e][:, j].double() * (float(tw[t, s]) * torch.sign(h - hb)[j] * ulp[j])[None, :])
            dist.append(d[j])
        A, dist = torch.cat(cols, dim=1), torch.cat(dist)
        yt = y[t].double()
        pick = None
        if A.shape[1]:
            # (a) greedy, the candidates nearest their tie only: add the flip that removes most out-of-tolerance elements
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
            else:  # (b) least squares over all candidates, coefficients rounded to 0 / 1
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

GS = [1, 2, 7, 64, 255, 256, 257]
FAR = 1e-3  # a flip is accepted as a rounding tie only if the neuron's exact h is within 1e-3 bf16 ulp of the tie (fp32 accumulation error is orders below; observed: at most 6e-5)
inputs.SHAPES.setdefault("gm_small", (128, 8, 256, 512))
SHAPE_NAMES = {"small": "gm_small", "tp8": "dsv3_tp8"}
TP8_DRAWS = [(257, 711), (300, 709), (1500, 702), (1500, 708), (1500, 709)]  # (M, seed), uniform routing, TP8 weights seed 9
DEV = "cuda"


def custom(W, M, ids, name, seed=0):
    base = inputs.make_inputs(M, weights=W, seed=seed)
    ids = torch.as_tensor(ids, dtype=torch.int32, device=DEV).contiguous()
    assert ids.shape == (M, W.K) and all(len(set(r)) == W.K for r in ids.tolist())
    return inputs.MoEInputs(W, M, name, seed, base.x, ids, base.topk_w)


def subset_ids(M, K, n, step, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(M, n, generator=g).topk(K, dim=1).indices * step + 5).tolist()


def ragged_ids(M, K):
    out = []
    for t in range(M):
        c = [j for j in range(24) if t % (j + 1) == 0][: K - 1]  # expert j: every (j + 1)-th token
        c += [100 + (t * 7 + i) % 23 for i in range(K - len(c))]
        out.append(c)
    return out


def cases(shape, W):
    K, E = W.K, W.E
    big = shape in ("dsv3", "dsv3_tp8")
    one = [[7, 0, 1, 2, 3, 4, 5, E - 1]] * (200 if big else 100)
    cs = [
        ("uniform", inputs.make_inputs(1024 if big else 300, "uniform", W, 11)),
        ("zipf(1)", inputs.make_inputs(512 if big else 300, "zipf", W, 12)),
        ("real replay (prefill)", inputs.make_inputs(2048 if big else 300, "replay:prefill", W, 13)),
        ("real replay (decode)", inputs.make_inputs(64, "replay:decode", W, 14)),
        ("all tokens on one expert set", custom(W, len(one), one, "one-expert")),
        ("M = 1", inputs.make_inputs(1, "uniform", W, 15)),
        ("M*K < g (M = 4)", inputs.make_inputs(4, "uniform", W, 16)),
        ("empty experts (40 used)", custom(W, 64, subset_ids(64, K, 40, 3, 17), "empty")),
        ("ragged row blocks", custom(W, 333 if big else 77, ragged_ids(333 if big else 77, K), "ragged")),
    ]
    if big:
        cs.append(("showcase: balanced", inputs.make_inputs(4096, "balanced", W, 0)))
    return cs


def measure(y, ref):
    yk = y.double()
    rb = ref.float().to(torch.bfloat16).double()
    d = (yk - rb).abs()
    rms = ref.pow(2).mean().sqrt()
    ulp = torch.pow(2.0, torch.floor(torch.log2(rb.abs().clamp_min(1e-30))) - 7)
    q = d / (2 * ulp + 1e-3 * rms)
    return float(q.max()), int((q > 1).sum()), bool(torch.isnan(yk).any()), float((yk - ref).pow(2).mean().sqrt() / rms)


def other_draws(shape, W):
    """Draws outside the first matrix (other weights: seed 7; other routing / x seeds), including three
    that have elements outside the tolerance."""
    if shape == "dsv3_tp8":  # the five draws the earlier tie check did not clear (weights seed 9)
        return [(f"tp8 draw: uniform, seed {sd}", inputs.make_inputs(M, "uniform", W, sd)) for M, sd in TP8_DRAWS]
    if shape == "dsv3":
        return [("other draw: real prefill, seed 7", inputs.make_inputs(2048, "replay:prefill", W, 7)),
                ("other draw: showcase, seed 5", inputs.make_inputs(4096, "balanced", W, 5)),
                ("other draw: uniform, seed 23", inputs.make_inputs(1024, "uniform", W, 23)),
                ("other draw: zipf(1), seed 29", inputs.make_inputs(2048, "zipf", W, 29))]
    return [("other draw: uniform, seed 41", inputs.make_inputs(300, "uniform", W, 41)),
            ("other draw: zipf(1), seed 42", inputs.make_inputs(300, "zipf", W, 42)),
            ("other draw: real prefill, seed 43", inputs.make_inputs(300, "replay:prefill", W, 43))]


def run(shape, wfmt, launches, rows, wseed=3, only=None, **op_kw):
    """The rows of one (shape, weight format, weights seed) appended to `rows`.  only: just the routing rows whose name
    contains it; op_kw: ZMoeConfig fields of the op (none: the default).  A row of a lock_on build also has
    `locked`: Kh of the last plan (kernel/cut.py LOCK_W; 0 = the rule returned the production plan)."""
    W = inputs.make_weights(shape, wfmt, seed=wseed)
    if wfmt == "mxfp4":
        op = ZO.ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=inputs.preshuffle_mxfp4(W), **op_kw)
    else:
        op = ZO.ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, Wg=W.Wg, Wu=W.Wu, W2=W.W2, **op_kw)
    for name, inp in (cases(shape, W) if wseed == 3 else other_draws(shape, W)):
        if only and only not in name:
            continue
        M = inp.M
        ref = inp.reference()
        c = inp.counts
        seen = {}
        bits_g = set()
        for g in GS:
            t0 = time.time()
            ys = []
            for _ in range(launches):
                y = torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV)
                op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y)
                ys.append(y.view(torch.int16).clone())
            rep = sum(int(torch.equal(ys[0], v)) for v in ys)
            y = ys[0].view(torch.bfloat16)
            q, nbad, nan, rel = measure(y, ref)
            st = (op.status(), op.retries, op.fallbacks)
            key = hash(ys[0].cpu().numpy().tobytes())
            bits_g.add(key)
            ties = "-"
            ok_ties = True
            if nbad and not nan:
                if key not in seen:
                    adj, nfl, ntok, far, failed = explain_ties(inp, y, ref)
                    q2, nb2, _, _ = measure(y, adj)
                    seen[key] = (f"all ({nfl} flips, {ntok} tok, {far:.0e} ulp)", True) if nb2 == 0 and not failed and far <= FAR else (f"NOT explained ({nb2} left, {far:.0e} ulp)", False)
                ties, ok_ties = seen[key]
            good = (not nan) and rep == launches and st[0] == 0 and st[1] == 0
            status = "FAIL" if not good or not ok_ties else "PASS" if nbad == 0 else "PASS(ties)"
            r = dict(shape=shape, weights=wfmt, routing=name, M=M, bm=op.tile_height(M), active=inp.active, rows_min=int(c[c > 0].min()), rows_max=int(c.max()),
                     g=g, err_over_tol=q, outside=nbad, elements=M * W.H, ties=ties, rel_rms=rel, rep=rep, launches=launches, st=st, status=status, s=time.time() - t0)
            b = op.build_for(M)
            if b.cfg.LOCK:  # (a sorter plan: M above 256; a direct plan leaves the words of an earlier plan)
                r["locked"] = int((b.num_valid if b.num_valid._base is None else b.num_valid._base)[ZC.LOCK_W].item())
            rows.append(r)
            print(f"{shape:8s} {wfmt:5s} {name:34s} {M:5d} {r['bm']:4d} {inp.active:4d} {r['rows_min']:4d}..{r['rows_max']:<5d} {g:4d} {q:8.3f} {nbad:6d} {ties:34s} {rel:9.2e} {rep:3d}/{launches:<3d} {str(st):12s} {status}", flush=True)
        rows[-1]["bit_equal_over_g"] = len(bits_g) == 1
        print(f"#        {name}: outputs bit-equal over the 7 grids: {len(bits_g) == 1} ({len(bits_g)} distinct)", flush=True)
        q0, nb0, _, _ = measure(y, inp.reference(round_h=False))  # the last grid's output against the fp64 reference WITHOUT bf16 rounding of h
        rows[-1]["unrounded_ref"] = (q0, nb0)
        print(f"#        {name}: against the reference WITHOUT bf16 rounding of h (g {GS[-1]}): err/tol {q0:.3f}, outside {nb0} of {M * W.H} ({100.0 * nb0 / (M * W.H):.2f} %)", flush=True)
        inp._ref.clear()
    del op, W
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="small,dsv3,tp8")
    ap.add_argument("--launches", type=int, default=20)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    print(f"# Z-MoE goal matrix: ZMoeOp default (every optional field off), {a.launches} launches per (case, g); torch {torch.__version__}; {torch.cuda.get_device_name(0)}")
    print(f"# {'shape':6s} {'wts':5s} {'routing':34s} {'M':>5s} {'BM':>4s} {'act':>4s} {'rows/expert':11s} {'g':>4s} {'err/tol':>8s} {'outside':>6s} {'ties':34s} {'rel_rms':>9s} {'rep':7s} {'st,retry,fb':12s} status")
    rows = []
    for shape in a.shapes.split(","):
        if shape == "small":
            run("gm_small", "mxfp4", a.launches, rows)
            run("gm_small", "bf16", a.launches, rows)
        else:
            run(SHAPE_NAMES.get(shape, shape), "mxfp4", a.launches, rows)
    for shape in a.shapes.split(","):  # other draws, weights seed 7 (TP8 shard: seed 9, the draws the earlier tie check did not clear)
        run(SHAPE_NAMES.get(shape, shape), "mxfp4", a.launches, rows, wseed=9 if shape == "tp8" else 7)
    tie = [r for r in rows if r["status"] == "PASS(ties)"]
    if tie:
        print(f"# rows with elements outside tolerance: {len(tie)}; elements outside per row {min(r['outside'] for r in tie)}..{max(r['outside'] for r in tie)}; all cleared by flipping at most 4 neurons per token, each within {max(float(r['ties'].split(', ')[-1].split(' ')[0]) for r in tie):.0e} ulp of a bf16 rounding tie of h (limit {FAR:.0e})")
    n = {k: sum(r["status"] == k for r in rows) for k in ("PASS", "PASS(ties)", "FAIL")}
    print(f"# TOTAL rows {len(rows)}: PASS {n['PASS']}, PASS(ties) {n['PASS(ties)']}, FAIL {n['FAIL']}; launches {sum(r['launches'] for r in rows)}; "
          f"not bit-repeatable rows {sum(r['rep'] != r['launches'] for r in rows)}; rows with a non-zero status / retry {sum(r['st'][0] != 0 or r['st'][1] != 0 for r in rows)}; "
          f"largest err/tol {max(r['err_over_tol'] for r in rows):.3f}; largest outside {max(r['outside'] for r in rows)}")
    if a.json:
        json.dump(rows, open(a.json, "w"))
    return 1 if n["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
