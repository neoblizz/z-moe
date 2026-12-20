"""These tests check that the algorithm in plain torch (zmoe.sketch) gives the same y as the fp64 reference
within the tolerance for every grid, on uniform, skewed and adversarial routing, with bf16 weights."""

import contextlib
import doctest
import io
import pathlib
import re
import runpy

import pytest
import torch

import zmoe
import zmoe.plan
import zmoe.sketch
from zmoe.reference import moe_ffn_reference, tolerance
from zmoe.sketch import moe_ffn_sketch

EXAMPLES = pathlib.Path(__file__).resolve().parent.parent / "examples"
GRIDS = (1, 2, 7, 64, 255, 256, 257)

# name -> (E, K, H, I, M): a call the kernel plans by itself (16-row tiles, the equal-unit cut) and a call above
# 256 tokens (32-row tiles, the cut by work; on the kernel's own grid the aligned cut with the even layout)
CALLS = {"direct": (16, 4, 64, 256, 40), "sorter": (16, 8, 64, 128, 300)}


def routing(kind, E, K, M, rng):
    if kind == "uniform":  # every token draws K distinct experts
        return torch.stack([torch.randperm(E, generator=rng)[:K] for _ in range(M)])
    if kind == "skewed":  # expert e is drawn with a probability proportional to 1 / (e + 1)
        p = 1.0 / torch.arange(1, E + 1)
        return torch.stack([torch.multinomial(p, K, generator=rng) for _ in range(M)])
    assert kind == "adversarial"  # every token names the same K experts: K experts hold M rows each, the others none
    return torch.arange(K).repeat(M, 1)


def call(E, K, H, I, M, kind, seed=0):  # noqa: E741
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(M, H, generator=rng).to(torch.bfloat16)
    gate = (torch.randn(E, I, H, generator=rng) / H**0.5).to(torch.bfloat16)
    up = (torch.randn(E, I, H, generator=rng) / H**0.5).to(torch.bfloat16)
    down = (torch.randn(E, H, I, generator=rng) / I**0.5).to(torch.bfloat16)
    ids = routing(kind, E, K, M, rng)
    weights = torch.softmax(torch.randn(M, K, generator=rng), dim=1)
    return x, ids, weights, gate, up, down


@pytest.mark.parametrize("kind", ["uniform", "skewed", "adversarial"])
@pytest.mark.parametrize("name", list(CALLS))
def test_every_grid_gives_y_within_the_tolerance(name, kind):
    E, K, H, I, M = CALLS[name]  # noqa: E741
    args = call(E, K, H, I, M, kind)
    y_ref = moe_ffn_reference(*args)
    kinds = set()
    for g in GRIDS + (None,):
        y, rec = moe_ffn_sketch(*args, g)
        t = tolerance(y, y_ref)
        assert y.dtype == torch.bfloat16 and y.shape == (M, H)
        assert t["n_bad"] == 0 and not t["nan"], (name, kind, g, t)
        p = rec.plan
        kinds.add(p.kind)
        assert p.direct == (name == "direct") and p.workers <= (256 if g is None else g)
        assert rec.slabs == p.slabs == len(p.tiles) + p.seams
        assert rec.slab_bytes == 4 * H * sum(p.tiles[t][1] for w in range(p.workers) for t, _, _ in p.pieces(w))
        if g == 1:  # one workgroup: one slab per tile, every route stored once
            assert rec.slabs == len(p.tiles) and rec.slab_bytes == 4 * H * M * K
        if g is None and name == "sorter":  # the kernel's own grid: whole slices of a tile, hot experts laid evenly
            assert p.kind == "aligned" and p.even
    assert "equal-unit" in kinds and (name == "direct" or {"by work", "aligned"} <= kinds)


def test_all_tokens_on_one_expert():
    E, K, H, I, M = 16, 1, 64, 256, 40  # noqa: E741
    x, _, weights, gate, up, down = call(E, K, H, I, M, "uniform")
    ids = torch.full((M, 1), 3)
    y_ref = moe_ffn_reference(x, ids, weights, gate, up, down)
    for g in GRIDS + (None,):
        y, rec = moe_ffn_sketch(x, ids, weights, gate, up, down, g)
        assert tolerance(y, y_ref)["n_bad"] == 0, g
        assert [e for e, _ in rec.plan.tiles] == [3, 3, 3] and [r for _, r in rec.plan.tiles] == [16, 16, 8]


def test_the_even_layout_changes_where_a_row_sits_and_nothing_else():
    E, K, H, I, M = CALLS["sorter"]  # noqa: E741
    args = call(E, K, H, I, M, "skewed")
    y_ref = moe_ffn_reference(*args)
    y, rec = moe_ffn_sketch(*args)  # the kernel's own grid: aligned, hot experts laid evenly
    p = rec.plan
    assert p.even and p.kind == "aligned" and tolerance(y, y_ref)["n_bad"] == 0
    rows = {}
    for e, r in p.tiles:
        rows.setdefault(e, []).append(r)
    assert any(len(v) > 1 for v in rows.values()) and all(max(v) - min(v) <= 1 for v in rows.values())
    y2, rec2 = moe_ffn_sketch(*args, g=256)  # a grid given by the caller: the sorter's layout, full tiles and a rest
    assert not rec2.plan.even and len(rec2.plan.tiles) == len(p.tiles) and tolerance(y2, y_ref)["n_bad"] == 0


def test_a_route_to_no_expert_adds_nothing():
    E, K, H, I, M = CALLS["direct"]  # noqa: E741
    x, ids, weights, gate, up, down = call(E, K, H, I, M, "uniform")
    ids[::3, 1] = -1
    y_ref = moe_ffn_reference(x, ids, weights, gate, up, down)
    y, rec = moe_ffn_sketch(x, ids, weights, gate, up, down, g=7)
    assert tolerance(y, y_ref)["n_bad"] == 0 and sum(r for _, r in rec.plan.tiles) == int((ids >= 0).sum())


def test_a_token_that_names_an_expert_twice_is_refused():
    E, K, H, I, M = CALLS["direct"]  # noqa: E741
    x, ids, weights, gate, up, down = call(E, K, H, I, M, "uniform")
    ids[5, 1] = ids[5, 0]
    with pytest.raises(ValueError, match="twice"):
        moe_ffn_sketch(x, ids, weights, gate, up, down)


def test_two_runs_give_the_same_bits():
    args = call(*CALLS["direct"], "skewed")
    a, _ = moe_ffn_sketch(*args, g=7)
    b, _ = moe_ffn_sketch(*args, g=7)
    assert torch.equal(a, b)


@pytest.mark.parametrize("module", [zmoe.plan, zmoe.sketch])
def test_docstring_examples(module):
    result = doctest.testmod(module)
    assert result.attempted > 0 and result.failed == 0


def test_example_03_prints_its_docstring():
    path = EXAMPLES / "03_grid_size.py"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        doc = runpy.run_path(str(path), run_name="__main__")["__doc__"]
    # the two outputs in the docstring: the paragraphs that start with "backend:", of the sketch and of the kernel
    blocks = [[line[4:] for line in part.rstrip().split("\n")] for part in doc.split("\n\n") if part.startswith("    backend:")]
    sketch, kernel = blocks
    got = out.getvalue().rstrip().split("\n")
    on_kernel = zmoe.kernel_available()[0]
    expected = kernel if on_kernel else sketch
    assert len(got) == len(sketch) == len(kernel) == 11 and got[1:3] == expected[1:3] == sketch[1:3]
    columns = [[line.split()[:5] for line in lines[3:]] for lines in (got, sketch, kernel)]  # grid, ranks, cut, seams, slabs
    assert columns[0] == columns[1] == columns[2]
    error = re.compile(r"\d\.\d\de[-+]\d\d")  # the largest error depends on the machine; the plan columns are exact
    assert all(float(error.search(line).group()) < 0.02 for line in got[3:])
    if on_kernel:  # the errors are the kernel's own; a rounding tie of h can put a few elements outside
        assert got[0].startswith("backend: the kernel") and kernel[0].startswith("backend: the kernel")
        assert all(int(line.split()[-3]) < 123 and line.endswith(" of 12288") for line in got[3:])
        return
    assert [error.sub("ERROR", line) for line in got] == [error.sub("ERROR", line) for line in sketch]
    assert all(line.endswith("0 of 12288") for line in got[3:])
