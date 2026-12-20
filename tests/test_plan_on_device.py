"""These tests belong to the device tier and compare zmoe/plan.py with the kernel's own host functions.

zmoe/plan.py repeats a few closed forms of the kernel (zmoe/kernel/zmoe.py, config.py and op.py) so that it runs without FlyDSL.  The first
test imports the kernel modules and checks on 10,000 random calls that the two agree.  It compares the tile
height, the choice between the direct plan and the sorter plan, and the real row blocks of every tile with and
without the even layout.  It then compares the grid rule, the rank of every launch id, the pieces of every
rank and the writers of every tile.  It needs FlyDSL to import the kernel and launches nothing.

The second test runs four small calls and reads the plan back from the device.
"""

import random
import types

import pytest

from zmoe import plan as P

pytestmark = pytest.mark.gpu

# H, I, E, K of the layers the random calls are drawn for
SHAPES = [(7168, 2048, 256, 8), (4096, 1536, 128, 8), (2048, 768, 128, 8)]
SHAPES += [(5120, 1536, 384, 6), (2048, 1024, 64, 4), (1024, 512, 32, 2)]
TOKENS = (1, 2, 3, 4, 13, 16, 17, 32, 48, 64, 100, 200, 256, 257, 300, 400, 512)
TOKENS += (513, 576, 640, 768, 1024, 1025, 1536, 2048, 4096)
GRIDS = (1, 2, 3, 4, 6, 7, 8, 12, 64, 100, 255, 256, 257, 300, 512, 1000)


def routing(rng, M, K, E):
    """Rows per expert of a random call, M K in total before rounding and at most M per expert."""
    kind = rng.choice(("uniform", "skewed", "balanced", "hot", "few"))
    if kind == "balanced":
        return [M * K // E] * E
    if kind == "few":  # a few experts take every token, the others nothing
        live = set(rng.sample(range(E), min(E, K)))
        return [M if e in live else 0 for e in range(E)]
    power = 1 if kind == "uniform" else 4
    w = [rng.random() ** power + (5.0 if kind == "hot" and rng.random() < 0.05 else 0.0) for _ in range(E)]
    s = sum(w)
    return [min(M, int(M * K * x / s + rng.random())) for x in w]


def kernel_view(ZK, OP, cfgs, rows, M, K, H, I, g, wd):  # noqa: E741
    """What the kernel does with the call, from its own host functions only: (tile height, direct plan or not,
    real row blocks of every tile, per launch id (rank, pieces), the configuration of the build)."""
    ZC, E = ZK.ZC, len(rows)
    bm = OP.tile_height(M, K, E, 128 if wd == "fp4" else 64)
    key = (H, I, E, K, bm, wd)
    if key not in cfgs:
        cfgs[key] = ZK.ZMoeConfig(H=H, I=I, E=E, K=K, BM=bm, w_dtype=wd)
    cfg = cfgs[key]
    cost = ZC.model(cfg.H, cfg.bpe, cfg.nm)
    grid = cfg.CUS if g is None else g
    n = sum(-(-r // bm) for r in rows)
    if cfg.direct_ok(M):
        blocks = [(r + 15) // 16 for c in rows for r in ZC.hot_rows(c, bm, False)]
        return bm, True, blocks, ZK.schedule(n, cfg.U, grid, cfg.XCDS, g is None, cfg.CUS, cfg.SEAM), cfg
    one_launch = cfg.P1 and M <= ZK.P1_MMAX and M * K // bm + min(E, M * K) <= ZK.P1_TMAX
    can_lay = bool(cfg.HOT and ZC.hot_ok(cfg.nm, cfg.U, cost)) and one_launch
    even = can_lay and g is None and bool(ZC.hot_aligned(n, grid, 1, cfg.U, cfg.CUS, cfg.SEAM))
    blocks = [(r + 15) // 16 for c in rows for r in ZC.hot_rows(c, bm, even)]
    op = types.SimpleNamespace(cfg=cfg, cost=cost, tile_blocks=lambda: blocks)
    return bm, False, blocks, ZK.ZMoe.schedule(op, g), cfg


def compare(ZK, OP, cases=10000, seed=0, red_span=None, tail_rule=None):
    """Compare zmoe/plan.py with the kernel modules ZK (zmoe.kernel.zmoe) and OP (zmoe.kernel.op) on random
    calls.  red_span and tail_rule are the kernel's reducer rules where the caller can evaluate them on
    integers.  Returns the number of cases by cut, and an assertion fails on the first difference."""
    rng, ZC, cfgs = random.Random(seed), ZK.ZC, {}
    seen = {"cases": 0, "aligned": 0, "equal-unit": 0, "by work": 0, "direct": 0, "even": 0, "reducer shares": 0}
    for _ in range(cases):
        H, I, E, K = rng.choice(SHAPES)  # noqa: E741
        wd = rng.choice(("fp4", "fp4", "bf16"))
        M = rng.choice(TOKENS) if rng.random() < 0.7 else rng.randint(1, 4096)
        g = None if rng.random() < 0.4 else rng.choice(GRIDS) if rng.random() < 0.7 else rng.randint(1, 600)
        rows = routing(rng, M, K, E)
        top = 128 if wd == "fp4" else 64
        what = dict(H=H, I=I, E=E, K=K, M=M, g=g, weights=wd, rows=rows)

        assert P.tile_height(M, K, E, top) == OP.tile_height(M, K, E, top), what
        bm, direct, blocks, sched, cfg = kernel_view(ZK, OP, cfgs, rows, M, K, H, I, g, wd)
        p = P.plan(rows, M, K, g, I=I, H=H, top=top)
        U, n, grid = cfg.U, len(blocks), cfg.CUS if g is None else g
        assert (p.bm, p.direct, p.U, p.g) == (bm, direct, U, grid), what
        assert list(p.blocks) == blocks, what
        assert p.schedule() == [(w, [tuple(x) for x in ps]) for w, ps in sched], what
        some = rng.sample(range(p.workers), min(p.workers, 8))
        assert all(ZK.xcd_rank(i, p.workers, cfg.XCDS) == P.xcd_rank(i, p.workers) for i in some), what
        assert P.grid_slices(n, U, grid) == ZK.grid_slices(n, U, grid, cfg.CUS, cfg.SEAM), what

        # every unit once, every slab index once, and the writers of every tile as the kernel computes them
        owned = [x for w in range(p.workers) for t, a, b in p.pieces(w) for x in range(t * U + a, t * U + b)]
        assert owned == list(range(p.T)), what
        slabs = [p.slab(t, w) for w in range(p.workers) for t, _, _ in p.pieces(w)]
        assert len(set(slabs)) == len(slabs) == p.slabs and max(slabs, default=0) < max(n + p.workers - 1, 1), what
        assert p.seams == len({c for c in p.cut[1:-1] if c % U}), what
        if p.kind == "aligned":
            assert p.workers == ZK.grid_rule(n, U, grid, cfg.CUS, cfg.SEAM) == n * p.slices, what
            assert all(p.writers(t) == (t * p.slices, p.slices) for t in range(n)), what
        elif direct:
            rule = ZK.grid_rule(n, U, grid, cfg.CUS, cfg.SEAM)
            assert p.workers == (rule if g is None else max(1, min(grid, p.T))), what
            for t in range(n):
                first, last = ZK.writers(t, U, p.T, p.workers)
                assert p.writers(t) == (first, last - first + 1), what
        else:
            ge, cut, tw = ZC.cut_table(blocks, U, grid, ZC.model(cfg.H, cfg.bpe, cfg.nm))
            assert (p.workers, list(p.cut)) == (ge, cut) and [p.writers(t) for t in range(n)] == tw, what
            assert n == 0 or ZC.check_table(blocks, U, ge, cut, tw), what

        if tail_rule is not None:  # the reducers and their shares of the output lines
            table = not direct and p.kind != "aligned"
            R, ra = tail_rule(grid, M, p.T, p.slices, p.workers, table, H, U, cfg)
            assert (p.reducers, bool(p.row_shares)) == (R, bool(ra)), what
            span = red_span(H)
            for rho in {0, R - 1, *rng.sample(range(R), min(R, 6))}:
                first, end = p.share(rho)
                assert (8 * first, 8 * end) == span(rho, R, M, ra), (what, rho)
            seen["reducer shares"] += 1
        seen["cases"] += 1
        seen[p.kind] += 1
        seen["direct"] += direct
        seen["even"] += p.even
    return seen


def test_plan_matches_the_kernel():
    pytest.importorskip("flydsl")
    from zmoe.kernel import op as OP
    from zmoe.kernel import zmoe as ZK

    seen = compare(ZK, OP, cases=10000, seed=0)
    assert seen["cases"] == 10000 and min(seen["aligned"], seen["equal-unit"], seen["by work"], seen["even"]) > 0, seen


def test_plan_matches_the_plan_kernel():
    """For calls above 256 tokens on the device, the real row blocks that the plan kernel wrote and the schedule
    the op derives from them are those of zmoe/plan.py.  On the kernel's own grid the 32-row build lays an
    expert with several tiles evenly, and on a grid given by the caller it keeps the sorter's layout."""
    pytest.importorskip("flydsl")
    import torch

    from zmoe.kernel.checks import guard

    guard.install()  # ZMoeOp does not install it: no build of this test is launched before its listing was read
    from zmoe.kernel.op import ZMoeOp

    E, K, H, I = 16, 4, 256, 256  # noqa: E741
    rng = torch.Generator().manual_seed(0)
    gate, up = ((torch.randn(E, I, H, generator=rng) / H**0.5).to(torch.bfloat16).cuda() for _ in range(2))
    down = (torch.randn(E, H, I, generator=rng) / I**0.5).to(torch.bfloat16).cuda()
    op = ZMoeOp(H, I, E, K, w_dtype="bf16", Wg=gate, Wu=up, W2=down)
    for M in (600, 1100):  # tiles of 32 and of 64 rows
        ids, x, weights = skewed_call(torch, rng, M, E, K, H)
        for g in (None, 64):
            op(x.cuda(), ids.cuda(), weights.cuda(), g=g)
            build = op.build_for(M)
            p = P.plan_topk(ids, E, g, I=I, H=H, top=64)
            assert p.even == (g is None and M == 600), (M, g)
            assert build.sorter_blocks() == list(p.blocks), (M, g)
            assert [(w, [tuple(piece) for piece in ps]) for w, ps in build.schedule(g)] == p.schedule(), (M, g)


def skewed_call(torch, rng, M, E, K, H):
    """Top-k ids (expert e drawn with a probability proportional to 1 / (e + 1)), x and routing weights."""
    p = 1.0 / torch.arange(1, E + 1)
    ids = torch.stack([torch.multinomial(p, K, generator=rng) for _ in range(M)]).to(torch.int32)
    x = torch.randn(M, H, generator=rng).to(torch.bfloat16)
    return ids, x, torch.softmax(torch.randn(M, K, generator=rng), dim=1)
