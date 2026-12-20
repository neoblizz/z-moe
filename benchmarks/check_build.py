#!/usr/bin/env python3
"""This script compiles the kernels of every default build without launching one and runs the two static checks on
each listing.

The script prints one line per build. The line gives the verdict (clean or FLAGGED), what the miscompile detector
and the static LDS check found in the compute kernel, in the plan kernels and in the sorter's kernels, the register
spills, the scratch size, and the md5 of the final ISA listing of each kernel. The md5 names the instructions, so
two trees that print the same md5 for a build run the same machine code. A FLAGGED build must not be launched. The
file zmoe/kernel/checks/__init__.py says what the two checks look for.

The seven default builds are the DeepSeek-V3 layer (E 256, K 8, H 7168, I 2048) with MXFP4 weights at tile heights
of 16, 32, 64 and 128 rows and with bf16 weights at 16, 32 and 64 rows. With --fast the script checks the same seven
with fast=True, which changes the four MXFP4 builds and leaves the three bf16 builds as they are.

The script needs torch and FlyDSL (a source checkout on PYTHONPATH). It uses no GPU, because nothing is launched.
A run takes 1 to 2 minutes for seven builds on 16 cores, with every build compiling in a process of its own.

    python benchmarks/check_build.py
    python benchmarks/check_build.py --fast --builds fp4:16,fp4:64

The md5 values depend on the compiler. README.md in this directory lists the ones we got with the pinned FlyDSL
and LLVM. The exit status is 0 when all builds are clean, 1 when a build is flagged and 2 when one did not compile.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # the checkout, so that `import zmoe` works without an install

SHAPE = dict(H=7168, I=2048, E=256, K=8)  # DeepSeek-V3
BUILDS = [("fp4", 16), ("fp4", 32), ("fp4", 64), ("fp4", 128), ("bf16", 16), ("bf16", 32), ("bf16", 64)]


class _Stream:
    """Stands in for torch's stream object. A compile never launches, so no GPU is needed."""

    cuda_stream = 0
    _as_parameter_ = 0


def compile_sorter(kernel, kw):
    """Compile, without a launch, the sorter kernels that a call can launch. There are two of them for up to 2,048
    tokens and four above that.

    The sorter is FlyDSL's (zmoe/kernel/sorter.py adds one barrier to it) and `compile_only` does not build it. The
    arguments have the types and sizes of a call of 1,024 and of 4,096 tokens. The kernels do not depend on M.
    """
    import torch

    from zmoe.kernel import sorter

    E, K, BM = kw["E"], kw["K"], kw["BM"]
    if getattr(kernel.ZMoe, "sorter_fix", True):
        mod = sorter.module()
    else:
        mod = __import__("kernels.moe.moe_sorting_kernel", fromlist=["x"])
    launchers = mod._compile_moe_sorting_multiphase(num_experts=E, topk=K, unit_size=BM, has_mask=False)
    done = []
    for name, fn, M in (("two kernels", launchers[5], 1024), ("four kernels", launchers[6], 4096)):
        ms = -(-M // BM) * BM
        wsm = (E * ms + 3) // 4
        wst = wsm + E + 1
        n = M * K + E * BM

        def i32(size):
            return torch.zeros(size, dtype=torch.int32)

        args = (torch.zeros((M, K), dtype=torch.int32), i32(wst), torch.zeros((M, K), dtype=torch.float32), i32(n),
                torch.zeros(n, dtype=torch.float32), i32(n // BM + 1), i32(2), i32(64), torch.ones(1, dtype=torch.int32))  # fmt: skip
        tail = (M, ms, wsm, 64, E + 1)
        if M > 2048:
            tail = (M, ms, wsm, 64, wst, -(-M * K // (512 * 256)), (wst + 1023) // 1024, 512, E + 1)
        fn._compile_only(*args, *tail, stream=_Stream())
        done.append(name)
    return done


def build_one(kw, keep=None):
    """Compile one build in this process and read its listings. Returns the dict that `report` prints."""
    import torch

    torch.cuda.current_stream = lambda *a, **k: _Stream()
    d = tempfile.mkdtemp(prefix="zmoe-isa-")
    os.environ.update(FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=d)
    from zmoe.kernel import zmoe as kernel
    from zmoe.kernel.checks import halfcopy, ldschk

    kernel.compile_only(kernel.ZMoeConfig(**kw))
    try:
        sorter = dict(checked=True, launchers=compile_sorter(kernel, kw), confirmed=0, lds=0, kernels=[])
    except Exception as e:  # noqa: BLE001  (the build is still judged; the line says the sorter was not)
        sorter = dict(checked=False, why=f"{type(e).__name__}: {' '.join(str(e).split())[:140]}")
    info = dict(plan_confirmed=0, plan_lds=0, plan_rules=set(), plan=[], sorter=sorter)
    files = sorted(glob.glob(os.path.join(d, "**", "*final_isa.s"), recursive=True))
    assert len(files) >= 2, f"expected the compute kernel and at least one plan kernel, found {files}"
    for f in files:
        txt = open(f).read()
        _, _, stale, uses = halfcopy.analyse(f)
        conf = len(halfcopy.confirmed(uses))
        is_plan = re.search(r"^zmoe_plan", txt, re.M)
        if is_plan or not re.search(r"^zmoe", txt, re.M):  # a plan kernel, or (no zmoe label at all) a sorter kernel
            # Rules R1 and R3 of the LDS check hold for any kernel. R2 is about the compute kernel's own buffers.
            bad, _ = ldschk.check(f, False)
            k = dict(name=os.path.basename(os.path.dirname(f)), md5=hashlib.md5(txt.encode()).hexdigest()[:12],
                     confirmed=conf, lds=len(bad))  # fmt: skip
            if not is_plan:
                sorter["kernels"].append(k)
                sorter["confirmed"] += conf
                sorter["lds"] += len(bad)
                continue
            info["plan"].append(k)
            info["plan_confirmed"] += conf
            info["plan_lds"] += len(bad)
            info["plan_rules"] |= {b[0] for b in bad}
            continue
        assert "md5" not in info, f"two compute kernels in one build: {files}"
        bad, _ = ldschk.check(f, kw.get("w_dtype", "bf16") == "fp4")

        def field(name, txt=txt):
            return int((re.findall(rf"\.{name}:\s*(\d+)", txt) or ["-1"])[0])

        info.update(md5=hashlib.md5(txt.encode()).hexdigest()[:12], lines=len(txt.splitlines()), confirmed=conf,
                    stale=stale, lds=len(bad), rules="/".join(sorted({b[0] for b in bad})),
                    vspill=field("vgpr_spill_count"), sspill=field("sgpr_spill_count"),
                    scratch=field("private_segment_fixed_size"))  # fmt: skip
    if keep:
        shutil.copytree(d, os.path.join(keep, f"{kw['w_dtype']}_h{kw['BM']}"), dirs_exist_ok=True)
    shutil.rmtree(d, ignore_errors=True)
    assert "md5" in info, f"no compute kernel among {files}"
    info["plan_rules"] = "/".join(sorted(info["plan_rules"]))
    return info


def build_in_subprocess(kw, keep=None):
    """`build_one` in a process of its own, with FlyDSL's disk cache off so that every kernel writes a listing."""
    env = dict(os.environ, FLYDSL_RUNTIME_ENABLE_CACHE="0")
    env.setdefault("FLYDSL_GPU_ARCH", "gfx950")
    env.pop("LD_PRELOAD", None)
    cmd = [sys.executable, os.path.abspath(__file__), "--one", json.dumps(kw)] + (["--keep", keep] if keep else [])
    t = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    last = [ln for ln in r.stdout.splitlines() if ln.startswith("BUILD ")]
    if r.returncode or not last:
        err = [ln for ln in r.stderr.strip().splitlines() if ln.strip()][-1:] or ["no output"]
        return dict(error=err[0][:200], stderr=r.stderr[-4000:])
    return dict(json.loads(last[-1][6:]), seconds=round(time.time() - t, 1))


def flagged(i):
    """A build is flagged when any of its kernels has a confirmed finding of the detector or breaks an LDS rule."""
    so = i.get("sorter") or {}
    return i["confirmed"] + i["plan_confirmed"] + i["lds"] + i["plan_lds"] + so.get("confirmed", 0) + so.get("lds", 0) > 0


def report(name, i):
    so = i["sorter"]
    line = (
        f"{name:9s}: {'FLAGGED' if flagged(i) else 'clean  '} | detector {i['confirmed']} confirmed"
        f" (plan {i['plan_confirmed']}, stale lanes {i['stale']}) | LDS check {i['lds']} violations"
        + (f" {i['rules']}" if i["lds"] else "")
        + f", plan kernels ({len(i['plan'])}) {i['plan_lds']}"
        + (f" {i['plan_rules']}" if i["plan_lds"] else "")
        + (f", sorter ({len(so['kernels'])} kernels) detector {so['confirmed']} LDS {so['lds']}" if so.get("checked")
           else f", sorter NOT CHECKED ({so.get('why')})")  # fmt: skip
        + f" | spills v {i['vspill']} s {i['sspill']}, scratch {i['scratch']} B"
        + f" | ISA md5 {i['md5']} ({i['lines']} lines)"
        + " plan " + " ".join(k["md5"] for k in i["plan"])  # fmt: skip
        + (" sorter " + " ".join(k["md5"] for k in so["kernels"]) if so.get("checked") else "")
    )
    return line


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="example:  python benchmarks/check_build.py --fast")
    ap.add_argument("--fast", action="store_true", help="check the builds of the fast variant (fast=True)")
    ap.add_argument("--builds", default=None, help="a subset, e.g. fp4:128,bf16:16 (default: all seven)")
    ap.add_argument("--config", default="", help='other ZMoeConfig fields as keyword arguments, e.g. "share_n=2"')
    ap.add_argument("--keep", default=None, metavar="DIR", help="keep the listings in DIR, one directory per build")
    ap.add_argument("--json", default=None, metavar="FILE", help="also write the results to FILE")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)  # one build, in this process (the parent calls it)
    a = ap.parse_args()
    if a.one:
        print("BUILD " + json.dumps(build_one(json.loads(a.one), a.keep)), flush=True)
        os._exit(0)  # the tear-down of torch must not change the exit status
    t0 = time.time()
    extra = eval(f"dict({a.config})", {})  # noqa: S307  (the caller's own keyword arguments)
    if a.fast:
        extra["fast"] = True
    builds = [(b.split(":")[0], int(b.split(":")[1])) for b in a.builds.split(",")] if a.builds else BUILDS
    kws = [dict(SHAPE, **extra, w_dtype=dt, BM=bm) for dt, bm in builds]
    with ThreadPoolExecutor(len(kws)) as pool:
        res = list(pool.map(lambda kw: build_in_subprocess(kw, a.keep), kws))
    nflag = nerr = 0
    for (dt, bm), i in zip(builds, res):
        name = f"{dt} h{bm}"
        if "error" in i:
            nerr += 1
            print(f"{name:9s}: NO BUILD ({i['error']})")
            print(i["stderr"], file=sys.stderr)
            continue
        nflag += flagged(i)
        print(report(name, i))
    what = " ".join(f"{k}={v}" for k, v in extra.items()) or "default"
    print(f"check_build [{what}]: {len(builds)} builds, {len(builds) - nflag - nerr} clean, {nflag} flagged, "
          f"{nerr} not built; {time.time() - t0:.0f} s; nothing was launched")  # fmt: skip
    if a.json:
        with open(a.json, "w") as fh:
            json.dump([dict(build=f"{dt}:h{bm}", **i) for (dt, bm), i in zip(builds, res)], fh, indent=1)
    return 1 if nflag else 2 if nerr else 0


if __name__ == "__main__":
    sys.exit(main())
