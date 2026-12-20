"""This module provides the baseline, which is FlyDSL's two-stage MoE kernel `moe_2stage_a16wmix` at its best
configuration for a token count.

A call of the baseline is three launches or more. These are FlyDSL's sorter, gemm1 (gate and up projection with
the activation) and gemm2 (down projection, combined into y with atomic adds). The speed of the baseline depends on
compile-time choices, so a fair comparison tries several and takes the fastest. `CANDIDATES` holds, per token
count, the configurations that a search over those choices found fastest on the DeepSeek-V3 layer with MXFP4
weights. A timing run with benchmarks/held.py --baseline holds every candidate of the point and names the fastest
one as the baseline.

A configuration is a string:

    b<BM>               tile height BM; everything else as FlyDSL's host wrapper chooses it
    B<BM>[/key=value]   tile height BM with these choices; what is not named is as the host wrapper chooses it
        gemm1:  tn (tile along I: 64, 128, 256, 512), tk (step along H: 64, 128, 256), kw (1, 2, 4),
                bnt1 (weight loads cached 0 or non-temporal 2), xcd1, wpe1
        gemm2:  tn2 (tile along H), tk2 (step along I), bnt2, xcd2, wpe2, persist

The two spellings of one configuration build the same kernels. For example, `b32` and `B32` are the same baseline.

The module needs FlyDSL as a source checkout, because the host wrapper is tests/kernels/moe_a16wmix_host.py of that
checkout and is loaded by its path.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import torch

_NT, _R, _N4 = "bnt1=2/bnt2=2", "B32/tn=256/bnt1=0/tk2=128/xcd2=4/bnt2=0", "B32/tn=256/tk2=128/xcd2=4"
CANDIDATES = {  # tokens (this many or more) -> the configurations to hold
    1: f"b16,b32,B16/tn2=128,B16/tn2=128/{_NT}",
    4: f"b16,b32,B16/{_NT}/tk2=128",
    16: "b16,b32,B16/tn=64/kw=4/bnt2=2/tk2=128",
    64: "b16,b32,B16/tn=64/kw=4/tk2=128",
    256: "b16,b32,B32/tn=256/tk2=128,B16/tk2=128",
    512: f"b32,{_R},{_N4}",
    1024: f"b32,{_R},{_N4}",
    2048: f"b32,{_N4}",
    4096: f"b32,{_N4}",
}
OPTIONS = {"tn", "tk", "kw", "bnt1", "xcd1", "wpe1", "tn2", "tk2", "bnt2", "xcd2", "wpe2", "persist"}
_host = []


def host():
    """FlyDSL's host wrapper of the kernel, loaded by path from the checkout that holds the `kernels` package."""
    if not _host:
        import kernels

        root = os.path.dirname(os.path.dirname(os.path.abspath(kernels.__file__)))
        spec = importlib.util.spec_from_file_location("_flydsl_moe_a16wmix_host", os.path.join(root, "tests", "kernels", "moe_a16wmix_host.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _host.append(mod)
    return _host[0]


def candidates(M: int) -> list[str]:
    """The configurations to hold for a call of M tokens."""
    return CANDIDATES[max(k for k in CANDIDATES if k <= M)].split(",")


def resolve(M, H, I, o):  # noqa: E741
    """The explicit options `o` (strings) of a B configuration -> (gemm1 choices, gemm2 choices), with the host
    wrapper's own choice for everything that is not named."""

    def g(k):
        return int(o[k]) if k in o else None

    tn, tk, kw = g("tn"), g("tk"), g("kw")
    if M >= 16:
        d = dict(tn=128, tk=128, kw=1, xcd=1)
    elif M <= 2 and tn is None and tk is None and kw is None:
        d = dict(tn=64, tk=128, kw=4, xcd=0)
    else:
        d = dict(tn=128, tk=256, kw=1, xcd=0)
    if kw is not None and kw > 1 and tk is None:
        tk = 128
    c1 = dict(tn=tn or d["tn"], tk=tk or d["tk"], kw=kw or d["kw"], xcd=d["xcd"] if g("xcd1") is None else g("xcd1"),
              bcm=(2 if 16 <= M <= 1024 else 0) if g("bnt1") is None else g("bnt1"), wpe=g("wpe1"))  # fmt: skip
    c2 = dict(tn=g("tn2") or 256, tk=g("tk2") or 256, xcd=1 if g("xcd2") is None else g("xcd2"),
              bcm=(0 if (M <= 16 or M >= 2048) else 2) if g("bnt2") is None else g("bnt2"), wpe=g("wpe2"),
              persist="persist" in o)  # fmt: skip
    assert H % (c1["kw"] * c1["tk"]) == 0 and I % c1["tn"] == 0 and H % c2["tn"] == 0 and I % c2["tk"] == 0, (c1, c2)
    return c1, c2


def sort_buffers(M, K, E, BM, H):
    """The output buffers of FlyDSL's sorter and y, sized as its contract asks."""
    max_padded = M * K + E * BM - K
    return dict(
        sorted_ids=torch.empty(max_padded, dtype=torch.int32, device="cuda"),
        sorted_w=torch.empty(max_padded, dtype=torch.float32, device="cuda"),
        sorted_eids=torch.empty((max_padded + BM - 1) // BM, dtype=torch.int32, device="cuda"),
        num_valid=torch.empty(2, dtype=torch.int32, device="cuda"),
        out=torch.empty((M, H), dtype=torch.bfloat16, device="cuda"),
    )


class Baseline:
    """One configuration of the baseline on rotating weight sets.

    sets: [(weights, (w1, s1, w2, s2)), ...] as benchmarks/held.py makes them. arena: the `Arena` of held.py. With
    it the work buffers and y are views of that arena, where the timing keeps those of every kernel.
    Call prep(M) once per point. call(inp, ws) is one full call on weight set ws and does not wait for the device.
    """

    side = "b"

    def __init__(self, spec, sets, arena=None):
        self.name = self.spec = spec
        p = spec.split("/")
        self.direct = spec[0] == "B"
        self.bm = int(p[0][1:])
        self.o = dict((q.split("=") + ["1"])[:2] for q in p[1:])
        assert set(self.o) <= OPTIONS and (self.direct or not self.o), f"unknown options in {spec!r}"
        W = sets[0][0]
        self.E, self.K, self.H, self.I, self.arena = W.E, W.K, W.H, W.I, arena
        self.packs = [p for _, p in sets]
        self.out = self.b = self.inter = None

    def prep(self, M):
        E, K, H, I, bm, h = self.E, self.K, self.H, self.I, self.bm, host()  # noqa: E741
        self.M = M
        self.b = sort_buffers(M, K, E, bm, H)
        self.inter = torch.zeros(self.b["sorted_ids"].numel(), I, dtype=torch.bfloat16, device="cuda")
        if self.arena is not None:
            self.b = {k: self.arena.like(t, copy=False) for k, t in self.b.items()}
            self.inter = self.arena.like(self.inter, copy=False).zero_()
        self.out = self.b["out"]
        if not self.direct:
            return
        c1, c2 = self.c1, self.c2 = resolve(M, H, I, self.o)
        self.g1 = h._get_compiled_gemm1_a16w4(bm, H, I, E, K, c1["tn"], c1["tk"], "silu", c1["bcm"], c1["xcd"], c1["wpe"], "mxfp4", "standard", c1["kw"])
        self.g2 = h._get_compiled_gemm2_a16w4(bm, E, H, I, c2["tn"], c2["tk"], c2["bcm"], c2["xcd"], c2["wpe"], "mxfp4", c2["persist"])
        self.mb = int(self.b["sorted_eids"].numel())
        self.grid1 = h.gemm1_a16w4_grid(bm, INTER=I, TILE_N=c1["tn"], max_m_blocks=self.mb)
        self.grid2 = h.gemm2_a16w4_grid(bm, N_OUT=H, TILE_N=c2["tn"], max_m_blocks=self.mb, persist=c2["persist"])

    def call(self, inp, ws):
        from kernels.common.tensor_shim import _run_compiled
        from kernels.moe.moe_sorting_kernel import moe_sorting_flydsl

        b, M, E, K, H, I, bm, h = self.b, self.M, self.E, self.K, self.H, self.I, self.bm, host()  # noqa: E741
        w1, s1, w2, s2 = self.packs[ws]
        moe_sorting_flydsl(inp.topk_ids, inp.topk_weights, b["sorted_ids"], b["sorted_w"], b["sorted_eids"], b["num_valid"], b["out"], E, bm)
        if self.direct:
            st = torch.cuda.current_stream()
            _run_compiled(self.g1, inp.x.data_ptr(), w1.data_ptr(), s1.data_ptr(), b["sorted_eids"].data_ptr(), b["num_valid"].data_ptr(),
                          b["sorted_ids"].data_ptr(), int(M), int(self.grid1), 1.0, 1.0, 1.0, 1.0, float("inf"), self.inter.data_ptr(), st)  # fmt: skip
            _run_compiled(self.g2, self.inter.data_ptr(), w2.data_ptr(), s2.data_ptr(), b["sorted_eids"].data_ptr(), b["num_valid"].data_ptr(),
                          b["sorted_ids"].data_ptr(), b["sorted_w"].data_ptr(), int(M), self.mb, int(self.grid2), b["out"].data_ptr(), st)  # fmt: skip
            return
        h.flydsl_a16w4_gemm1(a_bf16=inp.x, w1_u8=w1, w1_scale_u8=s1, sorted_expert_ids=b["sorted_eids"], cumsum_tensor=b["num_valid"],
                             m_indices=b["sorted_ids"], inter_sorted_bf16=self.inter, n_tokens=M, NE=E, D_HIDDEN=H, D_INTER=I, topk=K,
                             tile_m=bm, w_dtype="mxfp4", tile_n=None, b_nt=None)  # fmt: skip
        h.flydsl_a16w4_gemm2(inter_sorted_bf16=self.inter, w2_u8=w2, w2_scale_u8=s2, sorted_expert_ids=b["sorted_eids"],
                             cumsum_tensor=b["num_valid"], sorted_token_ids=b["sorted_ids"], sorted_weights=b["sorted_w"], flat_out=b["out"],
                             M_logical=M, max_sorted=b["sorted_ids"].numel(), NE=E, D_HIDDEN=H, D_INTER=I, topk=K, tile_m=bm,
                             tile_n=256, w_dtype="mxfp4", b_nt=None, persist=False)  # fmt: skip

    launch = call  # the baseline has no status check: a launch in a burst is a call

    def finish(self):
        torch.cuda.synchronize()

    def take(self, draw):
        """The baseline keeps buffers of its own, so there is nothing to take over (see `held.Arm.take`)."""

    def bad(self):
        return False

    def release(self):
        self.out = self.b = self.inter = None
