"""A second check of the kernel that shares no code with the tests and has its own inputs and its own reference.

Only the op under test is imported (zmoe.kernel.zmoe.ZMoe and ZMoeConfig).  The reference is written from

    y_t = sum_e g_te * sum_{j<I} W2_e[:, j] * act(gate_e[j] . x_t) * (up_e[j] . x_t)

    python tests/kernel/second_reference.py --suite small
    python tests/kernel/second_reference.py --suite small-int
    python tests/kernel/second_reference.py --suite dsv3 --bm 16
    python tests/kernel/second_reference.py --suite dsv3-int --bm 16

For every configuration (shape, BM, routing case, g) the script makes the following checks:
  1. REPS (>= 30) launches of the same input.  The slab plane is filled with NaN and y is prefilled with NaN
     before every launch (a slab row read before / without being written this launch, or a y element not
     written, becomes NaN).  All repeats must have identical bit patterns.
  2. float suites (silu): first output against the fp64 reference (h rounded to bf16 as the kernel stores h
     in bf16; the un-rounded formula is reported too).  Criterion: |y - ref| <= 1 ulp_bf16(ref) + 3e-3 rms(row).
     If violated, the token must be explained by <= 8 flips of h values that sit within 0.02 spacing of a bf16
     rounding tie in the reference (own greedy explanation).  Outputs of every g are also compared with g = 1 of
     the same input: |diff| <= 1 bf16 ulp + 2e-5 rms(row) (only the fp32 summation order may differ).
  3. int suites (act = "mul", integer data, every intermediate exact in fp32 and bf16): BITWISE equal to the
     reference for every g.
  4. back-to-back: all (case, g) of one op launched in a shuffled order, twice, with no poison and no sync in
     between (different M and different g follow each other); every output must equal the bits of the soak.

The exit status is 1 when a check fails.  The rows are also written as JSON into the directory --out.
"""

import argparse
import json
import math
import os
import sys
import tempfile
import time
import traceback

import torch

from zmoe.kernel.zmoe import ZMoe, ZMoeConfig

DEV = "cuda"
GS = [1, 2, 7, 64, 255, 256, 257]
FAILS = []
ROWS = []


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------------------------- reference
def reference(x, ids, w, Wg, Wu, W2, act, round_h):
    """fp64, straight from the formula, token-major over the K route slots (ids < 0 or >= E never used here)."""
    M, K = ids.shape
    H = W2.shape[1]
    y = torch.zeros((M, H), dtype=torch.float64, device=x.device)
    xd = x.to(torch.float64)
    used = sorted(set(ids.flatten().tolist()))
    for e in used:
        sel = ids == e  # [M, K]
        rows = sel.any(1).nonzero().flatten()
        g = (w.to(torch.float64) * sel).sum(1)[rows]  # routing weight of expert e for those tokens
        xe = xd[rows]
        gate = xe @ Wg[e].to(torch.float64).T
        up = xe @ Wu[e].to(torch.float64).T
        a = gate * torch.sigmoid(gate) if act == "silu" else gate
        h = a * up
        if round_h:
            h = h.to(torch.float32).to(torch.bfloat16).to(torch.float64)
        y[rows] += g[:, None] * (h @ W2[e].to(torch.float64).T)
    return y


def bf16_ulp(v):
    m, e = torch.frexp(v.abs().clamp_min(1e-30))
    return torch.ldexp(torch.ones_like(v), e - 8)


def bits(y):
    return y.view(torch.int16)


# ----------------------------------------------------------------------------------------------- inputs
def distinct_ids(M, K, E, gen):
    return torch.rand((M, E), generator=gen, device=DEV).argsort(1)[:, :K].to(torch.int32).contiguous()


def ids_from_counts(counts, M, K):
    """Token t gets K distinct experts such that expert e has exactly counts[e] rows (counts[e] <= M, sum = M*K)."""
    assert sum(counts) == M * K and max(counts) <= M, (counts, M, K)
    flat = [e for e, c in enumerate(counts) for _ in range(c)]
    ids = torch.empty((M, K), dtype=torch.int32)
    for p, e in enumerate(flat):
        ids[p % M, p // M] = e
    for t in range(M):
        assert len(set(ids[t].tolist())) == K
    return ids.to(DEV).contiguous()


def rowcount_counts(E, K, BM):
    """Experts with 1 row, exactly one full row block (BM), one more than a row block (BM + 1), ..."""
    M = 2 * BM + 8
    base = [1, BM, BM + 1, 1] + ([2 * BM, 2 * BM + 1, 0, BM - 1] if E >= 16 else [])
    counts = base + [0] * (E - len(base))
    rem = M * K - sum(counts)
    assert rem >= 0
    for i in range(len(base), E):
        c = min(rem, M if E < 16 else (i % (BM + 2)) + 1)
        counts[i] = c
        rem -= c
    assert rem == 0, rem
    return counts, M


def make_cases(E, K, H, BM, seed, integer, big_M):
    gen = torch.Generator(device=DEV).manual_seed(seed)

    def xs(M):
        if integer:
            return (torch.randint(0, 2, (M, H), generator=gen, device=DEV) * 2 - 1).to(torch.bfloat16)
        return torch.randn((M, H), generator=gen, device=DEV).to(torch.bfloat16)

    def ws(M):
        if integer:
            tab = torch.tensor([1.0, 0.5, 0.25, 0.0, 1.0, 0.5], device=DEV)
            return tab[torch.randint(0, 6, (M, K), generator=gen, device=DEV)].to(torch.float32).contiguous()
        return (torch.rand((M, K), generator=gen, device=DEV) * 0.9 + 0.05).to(torch.float32).contiguous()

    cases = []

    def add(name, ids, w=None, x=None):
        M = ids.shape[0]
        cases.append(dict(name=name, M=M, ids=ids, w=ws(M) if w is None else w, x=xs(M) if x is None else x))

    add("rand37", distinct_ids(37, K, E, gen))
    add("M1", distinct_ids(1, K, E, gen))
    add("few-routes(M=2)", distinct_ids(2, K, E, gen))  # M * K < g for g >= 64 (and < 7 when K = 2 or 3)
    one = distinct_ids(1, K, E, gen)
    add("all-on-one-expert-set(M=45)", one.repeat(45, 1).contiguous())
    w1 = ws(1)
    w1[w1 == 0] = 0.5  # exactly one zero routing weight
    w1[0, K // 2] = 0.0
    add("M1-one-weight-zero", distinct_ids(1, K, E, gen), w=w1)
    wz = ws(19)
    wz[torch.rand((19, K), generator=gen, device=DEV) < 0.3] = 0.0
    wz[7] = 0.0  # one token with all routing weights zero
    add("zero-weights(M=19)", distinct_ids(19, K, E, gen), w=wz)
    counts, Mr = rowcount_counts(E, K, BM)
    add(f"rowcounts(1,BM,BM+1;M={Mr})", ids_from_counts(counts, Mr, K))
    if big_M:
        add(f"rand{big_M}", distinct_ids(big_M, K, E, gen))
    return cases


def make_weights(E, K, H, I, seed, integer):  # noqa: E741
    gen = torch.Generator(device=DEV).manual_seed(seed)
    Wg = torch.empty((E, I, H), dtype=torch.bfloat16, device=DEV)
    Wu = torch.empty((E, I, H), dtype=torch.bfloat16, device=DEV)
    W2 = torch.empty((E, H, I), dtype=torch.bfloat16, device=DEV)
    if not integer:
        for e in range(E):
            Wg[e] = (torch.randn((I, H), generator=gen, device=DEV) / math.sqrt(H)).to(torch.bfloat16)
            Wu[e] = (torch.randn((I, H), generator=gen, device=DEV) / math.sqrt(H)).to(torch.bfloat16)
            W2[e] = (torch.randn((H, I), generator=gen, device=DEV) / math.sqrt(I)).to(torch.bfloat16)
        return Wg, Wu, W2
    # integer data: gate, up in {+-1, +-2} (one nonzero per neuron row, x in {+-1}); h = gate * up in +-{1, 2, 4};
    # W2 has r = 16 // K entries of +-1 per output row -> |y| <= K * r * 4 * 1.0 <= 64 in steps of 0.25: exact bf16
    r = max(1, 16 // K)
    vals = torch.tensor([1.0, -1.0, 2.0, -2.0], device=DEV)
    for e in range(E):
        for Wt in (Wg, Wu):
            m = torch.zeros((I, H), device=DEV)
            col = torch.randint(0, H, (I, 1), generator=gen, device=DEV)
            m.scatter_(1, col, vals[torch.randint(0, 4, (I, 1), generator=gen, device=DEV)])
            Wt[e] = m.to(torch.bfloat16)
        m = torch.zeros((H, I), device=DEV)
        # column of entry i of row c: stride pattern covering all neurons when H * r >= I, plus a random offset
        c = torch.arange(H, device=DEV)[:, None]
        i = torch.arange(r, device=DEV)[None, :]
        off = int(torch.randint(0, I, (1,), generator=gen, device=DEV).item())
        colj = (c * r + i + off) % I if r <= I else None
        sg = vals[torch.randint(0, 2, (H, r), generator=gen, device=DEV)]
        m.scatter_(1, colj, sg)
        W2[e] = m.to(torch.bfloat16)
    return Wg, Wu, W2


# ----------------------------------------------------------------------------------------------- driver
def launch(op, c, g, poison):
    M = c["M"]
    op._buffers(M, g)
    if poison:
        op.ws.fill_(float("nan"))
    y = torch.full((M, op.cfg.H), float("nan"), dtype=torch.bfloat16, device=DEV)
    op(c["x"], c["ids"], c["w"], g=g, y=y)
    return y


def fail(tag, msg):
    FAILS.append((tag, msg))
    log(f"  FAIL {tag}: {msg}")


def explain_token(c, t, y_t, W, tol_abs, tau=0.02, max_flips=8):
    """Kernel keeps h in bf16.  A reference h that sits within tau of a bf16 rounding tie may legitimately round
    the other way in the kernel (fp32 gate/up, approximate silu).  Greedy: flip the near-tie h that reduces
    ||y_t - ref_t||^2 most, at most max_flips times.  Returns (new ref row, flips used, candidates)."""
    Wg, Wu, W2 = W
    x = c["x"][t].to(torch.float64)
    ref = c["ref_h"][t].clone()
    vecs = []
    for s in range(c["ids"].shape[1]):
        e = int(c["ids"][t, s].item())
        g = float(c["w"][t, s].item())
        if g == 0.0:
            continue
        gate = Wg[e].to(torch.float64) @ x
        up = Wu[e].to(torch.float64) @ x
        h = gate * torch.sigmoid(gate) * up
        hb16 = h.to(torch.float32).to(torch.bfloat16)
        hb = hb16.to(torch.float64)
        step = torch.where(h.abs() > hb.abs(), 1, -1).to(torch.int16)  # sign-magnitude: +1 = away from zero
        alt = (hb16.view(torch.int16) + step).view(torch.bfloat16).to(torch.float64)
        sp = (alt - hb).abs()
        d = ((h - hb).abs() - sp / 2).abs() / sp
        cand = ((d < tau) & (hb != 0)).nonzero().flatten()
        if cand.numel():
            vecs.append(g * (alt - hb)[cand][None, :] * W2[e].to(torch.float64)[:, cand])
    if not vecs:
        return ref, 0, 0
    V = torch.cat(vecs, 1)  # [H, candidates]
    used = torch.zeros(V.shape[1], dtype=torch.bool, device=V.device)
    n = 0
    while n < max_flips:
        res = y_t - ref
        if bool((res.abs() <= bf16_ulp(ref) + tol_abs).all()):
            break  # explained: stop at the first flip count that brings the token inside the tolerance
        gain = 2 * (V * res[:, None]).sum(0) - (V * V).sum(0)
        gain[used] = -1.0
        k = int(gain.argmax().item())
        if gain[k] <= 0:
            break
        ref = ref + V[:, k]
        used[k] = True
        n += 1
    return ref, n, V.shape[1]


def check_float(tag, y, c, W):
    yd = y.to(torch.float64)
    ref, refp = c["ref_h"], c["ref_pure"]
    nan = int((~torch.isfinite(yd)).sum().item())
    if nan:
        fail(tag, f"{nan} non-finite output elements of {yd.numel()}")
        return dict(nan=nan)
    rms = ref.pow(2).mean(1, keepdim=True).sqrt()
    err = (yd - ref).abs()
    tol = bf16_ulp(ref) + 3e-3 * rms
    bad = err > tol
    nraw = int(bad.sum().item())
    m = dict(
        nan=0,
        nbad_raw=nraw,
        max_err_over_tol=float((err / tol).max().item()),
        frac_gt_half_ulp=float((err > 0.5 * torch.maximum(bf16_ulp(ref), bf16_ulp(yd)) + 2e-5 * rms).double().mean().item()),
        rel_fro_h=float(((yd - ref).norm() / ref.norm().clamp_min(1e-30)).item()),
        rel_fro_pure=float(((yd - refp).norm() / refp.norm().clamp_min(1e-30)).item()),
    )
    nbad = flips = 0
    toks = bad.any(1).nonzero().flatten().tolist()
    m["tokens_explained"] = 0
    if len(toks) > 32:
        nbad = nraw
        fail(tag, f"{nraw} elements in {len(toks)} tokens out of tolerance (too many to be near-tie flips); "
                  f"worst err/tol={m['max_err_over_tol']:.3g}")  # fmt: skip
    else:
        for t in toks:
            r2, nf, nc = explain_token(c, t, yd[t], W, 3e-3 * rms[t])
            e2 = (yd[t] - r2).abs()
            b2 = int((e2 > bf16_ulp(r2) + 3e-3 * rms[t]).sum().item())
            if b2:
                nbad += b2
                col = int((err[t] / tol[t]).argmax().item())
                fail(tag, f"token {t}: {int(bad[t].sum())} elements out of tolerance, {b2} remain after {nf} near-tie h flips "
                          f"({nc} candidates); worst col {col}: y={yd[t, col].item():.6g} ref={ref[t, col].item():.6g} "
                          f"err/tol={float(err[t, col] / tol[t, col]):.3g}")  # fmt: skip
            else:
                flips += nf
                m["tokens_explained"] += 1
    m["nbad"] = nbad
    m["h_flips"] = flips
    return m


def check_int(tag, y, c):
    refb = c["ref_bf16"]
    neq = y.to(torch.float64) != refb.to(torch.float64)
    neq |= ~torch.isfinite(y.to(torch.float64))
    n = int(neq.sum().item())
    signz = int((bits(y) != bits(refb)).sum().item()) - n
    if n:
        idx = neq.flatten().nonzero()[0].item()
        t, col = divmod(idx, y.shape[1])
        toks = int(neq.any(1).sum().item())
        fail(tag, f"{n} elements differ from the exact reference ({toks} tokens); first token {t} col {col}: "
                  f"y={y[t, col].item()} ref={refb[t, col].item()}")  # fmt: skip
    return dict(n_neq=n, sign_of_zero_only=signz)


def run_op(shape_name, E, K, H, I, BM, seed, integer, reps, gs, big_M, W=None, seq_rounds=2):  # noqa: E741
    tag0 = f"{shape_name} E={E} K={K} H={H} I={I} BM={BM} {'int' if integer else 'silu'}"
    log(f"\n=== {tag0}")
    try:
        cfg = ZMoeConfig(H=H, I=I, E=E, K=K, BM=BM, act="mul" if integer else "silu")
    except AssertionError as ex:
        log(f"  CONFIG REJECTED by ZMoeConfig assert: {ex!r}")
        ROWS.append(dict(shape=shape_name, BM=BM, rejected=True))
        return W
    if W is None:
        W = make_weights(E, K, H, I, seed, integer)
    Wg, Wu, W2 = W
    t0 = time.time()
    op = ZMoe(cfg, Wg, Wu, W2)
    cases = make_cases(E, K, H, BM, seed + 100 + BM, integer, big_M)
    for c in cases:
        if integer:
            ref = reference(c["x"], c["ids"], c["w"], Wg, Wu, W2, "mul", False)
            rb = ref.to(torch.float32).to(torch.bfloat16)
            assert torch.equal(rb.to(torch.float64), ref), "integer reference is not exactly bf16-representable"
            c["ref_bf16"] = rb
            c["ref_nonzero"] = float((ref != 0).double().mean().item())
        else:
            c["ref_h"] = reference(c["x"], c["ids"], c["w"], Wg, Wu, W2, "silu", True)
            c["ref_pure"] = reference(c["x"], c["ids"], c["w"], Wg, Wu, W2, "silu", False)
    canon = {}
    for ci, c in enumerate(cases):
        y1 = None
        crow = []
        for g in gs:
            tag = f"[{tag0} | {c['name']} | g={g}]"
            ys = [launch(op, c, g, poison=True) for _ in range(reps)]
            torch.cuda.synchronize()
            st = op.status()
            nv0 = int(op.num_valid[0].item())
            tiles = nv0 // BM
            T_ = tiles * cfg.U
            row = dict(shape=shape_name, E=E, K=K, H=H, I=I, BM=BM, integer=integer, case=c["name"], M=c["M"], g=g,
                       tiles=tiles, T=T_, ge=max(1, min(g, T_)), reps=reps, status=st)  # fmt: skip
            if st != 0:
                fail(tag, f"status word = {st} (flag-wait deadline)")
            nd = sum(int(not torch.equal(bits(y), bits(ys[0]))) for y in ys[1:])
            row["nondet_repeats"] = nd
            if nd:
                k = next(i for i, y in enumerate(ys) if not torch.equal(bits(y), bits(ys[0])))
                d = int((bits(ys[k]) != bits(ys[0])).sum().item())
                fail(tag, f"NONDETERMINISM: {nd} of {reps - 1} repeats differ from repeat 0 (repeat {k}: {d} elements)")
            row.update(check_int(tag, ys[0], c) if integer else check_float(tag, ys[0], c, W))
            if g == gs[0]:
                y1 = ys[0]
            elif not integer and row.get("nan", 0) == 0:
                ya, yb = ys[0].to(torch.float64), y1.to(torch.float64)
                d = (ya - yb).abs()
                rr = c["ref_h"].pow(2).mean(1, keepdim=True).sqrt()
                lim = torch.maximum(bf16_ulp(ya), bf16_ulp(yb)) + 2e-5 * rr  # one rounding step, or fp32 noise near zero
                ndiff = int((d > 0).sum().item())
                nover = int((d > lim).sum().item())
                row["vs_g1_ndiff"] = ndiff
                row["vs_g1_over"] = nover
                row["vs_g1_max_over_lim"] = float((d / lim).max().item())
                if nover or ndiff > 0.02 * d.numel():
                    i = int((d / lim).argmax().item())
                    t, col = divmod(i, d.shape[1])
                    fail(tag, f"differs from g={gs[0]} beyond rounding: {ndiff} of {d.numel()} elements differ, {nover} beyond "
                              f"1 ulp + 2e-5 rms; worst token {t} col {col}: {ya[t, col].item():.6g} vs {yb[t, col].item():.6g} "
                              f"(row rms {rr[t].item():.3g})")  # fmt: skip
            canon[(ci, g)] = ys[0]
            ROWS.append(row)
            crow.append(row)
        keys = ("nondet_repeats", "nbad", "nbad_raw", "tokens_explained", "h_flips", "nan", "n_neq", "vs_g1_ndiff", "vs_g1_over", "status")
        agg = {k: sum(r[k] for r in crow if k in r) for k in keys if any(k in r for r in crow)}
        for k in ("max_err_over_tol", "frac_gt_half_ulp", "rel_fro_h", "rel_fro_pure", "vs_g1_max_over_lim"):
            if any(k in r for r in crow):
                agg["max_" + k] = f"{max(r[k] for r in crow if k in r):.3g}"
        if integer:
            agg["ref_nonzero_frac"] = f"{c['ref_nonzero']:.2f}"
        log(f"  {c['name']:30s} M={c['M']:<5d} tiles={crow[0]['tiles']:<4d} T={crow[0]['T']:<5d} "
            f"ge={[r['ge'] for r in crow]} {agg}")  # fmt: skip
    # negative control: change ONE weight element of one used expert in the op's copy; the checks must notice
    c = cases[0]
    e = int(c["ids"][0, 0].item())
    keep = op.w2[e, 0, 0, 0, 0].item()
    op.w2[e, 0, 0, 0, 0] = keep + (1.0 if integer else 0.5)
    yc = launch(op, c, gs[2], poison=True)
    torch.cuda.synchronize()
    op.w2[e, 0, 0, 0, 0] = keep
    if integer:
        det = int((yc.to(torch.float64) != c["ref_bf16"].to(torch.float64)).sum().item())
    else:
        r_ = c["ref_h"]
        det = int(((yc.to(torch.float64) - r_).abs() > bf16_ulp(r_) + 3e-3 * r_.pow(2).mean(1, keepdim=True).sqrt()).sum().item())
    log(f"  negative control (one W2 element of expert {e} changed in the op's copy, g={gs[2]}): {det} elements flagged "
        f"-> {'detected' if det else 'NOT DETECTED (the check is insensitive)'}")  # fmt: skip
    if not det:
        fail(f"[{tag0} | negative control]", "a single changed weight element was not detected")
    # sensitivity control (informational): pre-set every done flag to the NEXT epoch, so reducers do not wait.
    # With the NaN-poisoned slab plane an early reduction must show up as NaN / wrong bits in y.
    cb = cases[-1]
    gb = gs[-2]
    op._buffers(cb["M"], gb)
    torch.cuda.synchronize()
    nearly = 0
    for _ in range(5):
        op.flags[32:] = op.epoch + 1  # all rank lines (line 0 = status word untouched)
        yb_ = launch(op, cb, gb, poison=True)
        torch.cuda.synchronize()
        nearly += int(not torch.equal(bits(yb_), bits(canon[(len(cases) - 1, gb)])))
    log(f"  sensitivity control (flags pre-set to the next epoch, {cb['name']} g={gb}): {nearly} of 5 launches gave a wrong y "
        f"-> the poison + bit-compare check {'DOES' if nearly else 'does NOT (workers too fast here)'} expose a reducer that does not wait")  # fmt: skip
    ROWS.append(dict(shape=shape_name, BM=BM, integer=integer, control_preset_flags_wrong=nearly))
    yb_ = launch(op, cb, gb, poison=True)
    torch.cuda.synchronize()
    if not torch.equal(bits(yb_), bits(canon[(len(cases) - 1, gb)])) or op.status() != 0:
        fail(f"[{tag0} | sensitivity control]", "output wrong on the launch after the flag-preset control")
    yc = launch(op, c, gs[2], poison=True)
    torch.cuda.synchronize()
    if not torch.equal(bits(yc), bits(canon[(0, gs[2])])):
        fail(f"[{tag0} | negative control]", "output not restored after the weight was restored")
    # back-to-back: shuffled (case, g) sequence, no poison, no sync between launches
    order = [(ci, g) for ci in range(len(cases)) for g in gs]
    gen = torch.Generator().manual_seed(seed + 7)
    nseq = nbadseq = 0
    for rnd in range(seq_rounds):
        perm = [order[i] for i in torch.randperm(len(order), generator=gen).tolist()]
        outs = [(ci, g, launch(op, cases[ci], g, poison=False)) for ci, g in perm]
        torch.cuda.synchronize()
        prev = None
        for ci, g, y in outs:
            nseq += 1
            if not torch.equal(bits(y), bits(canon[(ci, g)])):
                nbadseq += 1
                d = int((bits(y) != bits(canon[(ci, g)])).sum().item())
                fail(f"[{tag0} | back-to-back round {rnd}]",
                     f"{cases[ci]['name']} g={g} after {prev}: {d} elements differ from the soak output")  # fmt: skip
            prev = (cases[ci]["name"], g)
        if op.status() != 0:
            fail(f"[{tag0} | back-to-back round {rnd}]", f"status {op.status()}")
    log(f"  back-to-back: {nseq} launches in shuffled (case, g) order, {nbadseq} mismatches; "
        f"op time {time.time() - t0:.1f}s; epoch={op.epoch}")  # fmt: skip
    ROWS.append(dict(shape=shape_name, BM=BM, integer=integer, back_to_back=nseq, back_to_back_bad=nbadseq))
    del op
    return W


SMALL = [  # name, E, K, H, I, big_M
    ("s1-H192-I64", 8, 2, 192, 64, 5200),  # I small (1 unit per tile), H = 3 * 64; big M: T > 257 units
    ("s2-H320-I192", 12, 3, 320, 192, 700),  # H = 5 * 64, 3 units per tile
    ("s3-H64-I128", 8, 2, 64, 128, 1500),  # H = one 64-column block
    ("s4-H1024-I256", 16, 4, 1024, 256, 300),  # NCW = 128, 2 column passes
    ("s5-H448-I64", 9, 2, 448, 64, 0),  # H = 7 * 64, E not a multiple of 8
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["small", "small-int", "dsv3", "dsv3-int"])
    ap.add_argument("--bm", default="16,32")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--gs", default=",".join(map(str, GS)))
    ap.add_argument("--shapes", default="")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--bigM", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "zmoe-second-reference"))
    a = ap.parse_args()
    gs = [int(v) for v in a.gs.split(",")]
    bms = [int(v) for v in a.bm.split(",")]
    integer = a.suite.endswith("int")
    log(f"suite={a.suite} bm={bms} reps={a.reps} gs={gs} seed={a.seed} device={torch.cuda.get_device_name(0)} "
        f"HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES')}")  # fmt: skip
    try:
        if a.suite.startswith("small"):
            for name, E, K, H, I, big in SMALL:  # noqa: E741
                if a.shapes and name not in a.shapes.split(","):
                    continue
                W = None
                for BM in bms:
                    W = run_op(name, E, K, H, I, BM, a.seed, integer, a.reps, gs, big, W)
                del W
                torch.cuda.empty_cache()
        else:
            W = None
            for BM in bms:
                W = run_op("dsv3", 256, 8, 7168, 2048, BM, a.seed + 1, integer, a.reps, gs, a.bigM, W)
    except Exception:
        traceback.print_exc()
        FAILS.append(("driver", "exception: " + traceback.format_exc().splitlines()[-1]))
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, f"{a.suite}-bm{'_'.join(map(str, bms))}.json")
    with open(fn, "w") as f:
        json.dump(dict(args=vars(a), rows=ROWS, fails=FAILS), f, indent=1)
    ncfg = sum(1 for r in ROWS if "g" in r)
    log(f"\nSUMMARY suite={a.suite}: {ncfg} configurations x {a.reps} launches, {len(FAILS)} failures -> {fn}")
    for tag, msg in FAILS[:200]:
        log(f"  FAIL {tag}: {msg}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
