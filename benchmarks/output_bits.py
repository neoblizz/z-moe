#!/usr/bin/env python3
"""This script hashes the outputs of 94 calls and compares them, bit for bit, with the published hashes.

The script shows that the kernel in this tree computes the same output bits as the kernel the numbers of this
repository were measured with. The 94 calls are on the DeepSeek-V3 layer with MXFP4 weights. Of these, 40 are at
the 4,096-token balanced point (5 seeds, 8 grid sizes). Another 12 are at two points with replayed routing
(3 seeds, 2 grid sizes). The other 42 cover token counts from 1 to 4,096 with replayed, uniform and balanced
routing (2 seeds). Every call writes into an output filled with NaN. The script prints how many calls equal the
reference, the sha256 over all outputs in call order, and the first call that differs. The default hashes to
405685edc9372bf9 and the fast variant (--fast) to 84c25d0805248bac.

The reference holds for the torch build that made the inputs. The weights are drawn by a torch generator on the
GPU, and another torch build can draw other values. The reference file names its build. On another build, write a
reference from the default (--write-ref FILE) and compare a variant against it (--ref FILE).

The script needs one MI355X with about 35 GB free, FlyDSL, and the routing trace for the 30 calls with replayed
routing (--trace FILE or the environment variable ZMOE_ROUTING_TRACE, see docs/09-reproduce.md).
A run takes 2 minutes for the default and 4 for the fast variant when the kernels are in FlyDSL's cache.

    python benchmarks/output_bits.py --trace routing_trace.npz
    python benchmarks/output_bits.py --fast --trace routing_trace.npz

The exit status is 0 when every call equals the reference and 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # the checkout, so that `import zmoe` works without an install

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_bits_ref.json")
GRIDS = (None, 256, 1, 2, 7, 64, 255, 257)  # None: the kernel picks how many workgroups work
SIZES = (1, 4, 16, 64, 256, 512, 1024, 2048, 4096)


def calls():
    """The 94 calls as (kind, tokens, routing, seed, grid)."""
    pts = [("showcase", 4096, "balanced", (0, 1, 2, 100, 200), GRIDS),
           ("secondary", 2048, "replay:prefill", (13, 100, 101), (None, 256)),
           ("secondary", 64, "replay:decode", (14, 100, 101), (None, 256))]  # fmt: skip
    pts += [("table", M, "replay:decode" if M <= 256 else "replay:prefill", (0, 1), (None,)) for M in SIZES]
    pts += [("table", M, "uniform", (0, 1), (None,)) for M in SIZES]
    pts += [("table", M, "balanced", (0, 1), (None,)) for M in (256, 1024, 2048)]
    return [(kind, M, r, seed, g) for kind, M, r, seeds, gs in pts for seed in seeds for g in gs]


def ranges(ks):
    """[0, 1, 2, 5, 7, 8] -> '0-2,5,7-8'."""
    out = []
    for k in sorted(ks):
        if out and k == out[-1][1] + 1:
            out[-1][1] = k
        else:
            out.append([k, k])
    return ",".join(str(x) if x == y else f"{x}-{y}" for x, y in out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="example:  python benchmarks/output_bits.py --fast --trace routing_trace.npz")
    ap.add_argument("--fast", action="store_true", help="the fast variant (fast=True); its outputs differ from the default's in the last bits")
    ap.add_argument("--trace", default=None, metavar="FILE", help="the routing trace (default: the environment variable ZMOE_ROUTING_TRACE)")
    ap.add_argument("--ref", default=REF, metavar="FILE", help="the reference to compare with (default: output_bits_ref.json next to this script)")
    ap.add_argument("--write-ref", default=None, metavar="FILE", help="write this run's hashes to FILE as a reference of this torch build")
    a = ap.parse_args()
    t0 = time.time()
    import torch

    from zmoe import backend, workloads

    ok, why = backend.kernel_available()
    if not ok:
        sys.exit(f"output_bits: the kernel cannot run here: {why}")
    variant = "fast" if a.fast else "default"
    ref_all = json.load(open(a.ref))
    ref = ref_all[variant]
    W = workloads.make_weights("dsv3", "mxfp4", False, 0)
    op = backend.kernel_op(W.H, W.I, W.E, W.K, packed=W.packed(), fast=a.fast)
    print(f"weights ready after {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    todo, total, shas, differ, first, key, inp = calls(), hashlib.sha256(), [], [], None, None, None
    for k, (kind, M, routing, seed, g) in enumerate(todo):
        if key != (M, routing, seed):
            inp = None  # free the last call's x before the next one is made
            inp, key = workloads.make_inputs(M, routing, W, seed, trace=a.trace), (M, routing, seed)
        y = torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device="cuda")
        op(inp.x, inp.topk_ids, inp.topk_weights, g=g, y=y)
        torch.cuda.synchronize()
        b = y.view(torch.int16).cpu().numpy().tobytes()
        total.update(b)
        s = hashlib.sha256(b).hexdigest()[:16]
        shas.append(s)
        bad = op.status() != 0 or bool(torch.isnan(y.float()).any())
        same = not bad and (ref["calls"] is None or ref["calls"][k] == s)
        if not same:
            differ.append(k)
            if first is None:
                first = f"call {k}: {kind} M {M} {routing} seed {seed} grid {g}" + (
                    " (status word or NaN)" if bad else f" (sha {s}, reference {ref['calls'][k]})")  # fmt: skip
        if k % 10 == 0:
            print(f"call {k}: {kind} M {M} {routing} seed {seed} grid {g}, {op.tile_height(M)} rows a tile, sha {s} "
                  f"{'ok' if same else 'DIFFERENT'}", file=sys.stderr, flush=True)  # fmt: skip
    sha, n = total.hexdigest()[:16], len(todo)
    equal = not differ and sha == ref["sha"]
    per_call = "calls equal to the reference" if ref["calls"] is not None else "calls without a status word or NaN (this reference has no hash per call)"
    print(f"output_bits [{variant}]: {n - len(differ)} of {n} {per_call}; sha256 over all outputs {sha} "
          f"(reference {ref['sha']}): {'EQUAL' if equal else 'DIFFERENT'}")  # fmt: skip
    print(f"first differing call: {first or 'none'}")
    if differ:
        groups = {}
        for k, c in enumerate(todo):
            d = groups.setdefault(c[:3], [0, 0])
            d[0] += k in differ
            d[1] += 1
        print(f"differing calls ({len(differ)} of {n}): "
              + "; ".join(f"{kd} M {M} {rt.replace('replay:', '')} {d}/{t}" for (kd, M, rt), (d, t) in groups.items() if d)[:900]
              + " | call numbers " + ranges(differ))  # fmt: skip
    print(f"retries {op.retries}, fallbacks {op.fallbacks}; {time.time() - t0:.0f} s; torch {torch.__version__} on "
          f"{torch.cuda.get_device_name(0)}; the reference was written with torch {ref_all.get('torch')}")  # fmt: skip
    if torch.__version__ != ref_all.get("torch"):
        print("NOTE this torch build is not the reference's: its generators can draw other weights, and then every "
              "call differs. Write a reference from the default with --write-ref and compare a variant with --ref.")  # fmt: skip
    if a.write_ref:
        try:  # keep the other variant of an existing reference file
            out = json.load(open(a.write_ref))
        except (OSError, ValueError):
            out = {}
        out.update({"torch": torch.__version__, variant: dict(sha=sha, calls=shas)})
        with open(a.write_ref, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"wrote the hashes of this run to {a.write_ref}")
    return 0 if equal else 1


if __name__ == "__main__":
    sys.exit(main())
