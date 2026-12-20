"""This module is the static LDS check, which reads the final ISA of a kernel and finds an LDS read that an
asynchronous load into LDS can overtake.

    python -m zmoe.kernel.checks.ldschk FILE.s [FILE.s ...] [--fp4 | --bf16] [-v]      exit status 1 on a violation

--fp4 applies rule R2 (for the compute kernel of an MXFP4 build).  A file whose path contains "fp4" gets it too,
unless --bf16 is given.  -v prints every load into LDS that is issued with a read pending.

The hazard is that an LDS read (`ds_read*`) that has been issued but not waited for (`s_waitcnt lgkmcnt`) is NOT
ordered against a younger asynchronous load into LDS (`buffer_load ... lds`, "DMA" below) of the same wavefront.
When the CU holds wavefronts of another workgroup the read can return the bytes the load wrote.  That is how builds
with bf16 weights came out a few ulp off, with status 0, in 45 % of the launches next to a second process on the
same GPU (docs/08-lessons-learned.md).

At every instruction the check computes the SET OF POSSIBLE SEQUENCES of LDS reads that are issued and not yet waited
for.  The computation is a forward dataflow over the control-flow graph of the kernel (the labels and branches of the
final ISA), and no loop is special.  `s_waitcnt lgkmcnt(n)` leaves at most the n youngest reads pending (LDS data
returns in issue order).  LDS stores and scalar-memory loads are NOT counted against n.  That is the conservative
choice, because more reads stay pending.  `s_barrier` does not complete a read.

The classes are decided from the instruction text alone, without addresses:
  DMA     `nt`  : a weight / scale load into a ring slot (AUXW in kernel/config.py = non-temporal);
          else  : an operand load into a chunk buffer (stage).
  read    operand: (MXFP4) `ds_read_b128` at an offset that is not a multiple of 1024 (the operand of sub-steps 1 .. 3
                   of a chunk: mi * 4096 + j * 256; ring fragments are at f * 1024, scales are b32), or
                   a `ds_read_b128` whose result registers are the SECOND source of an MFMA (weights are the first;
                   MXFP4 weights go through an upconvert, never straight into an MFMA);
          other  : everything else (ring fragment, scale word, plan / reducer scratch, "dp" operand of sub-step 0).

The rules that `check` applies are:
  R1  at a DMA every pending read is of class operand (the operand chunk being read is another LDS region than the
      ring, and nothing else may be in flight when a load into LDS is issued);
  R2  (MXFP4) at a DMA that is not `nt` (a chunk buffer) NOTHING is pending (the buffer of the chunk being read is
      staged only behind an explicit wait and the barrier).  bf16 builds stage chunk xi + 1 while they read chunk
      xi (another buffer).  This tool cannot tell the two buffers apart, so R2 is not applied to them;
  R3  at an `s_barrier` nothing is pending (what another wavefront may overwrite behind the barrier has been read).
R1 and R3 are applied to every kernel (compute, plan and the sorter's), and R2 only to the compute kernel of an MXFP4
build.

The check is plain Python and runs without a GPU and without FlyDSL.  The input is the listing FlyDSL writes
as NN_final_isa.s (see halfcopy.py)."""
import re
import sys

RD = re.compile(r"^(ds_read\w*)\s+(v\[?\d+(?::\d+)?\]?),\s*(v\d+)(.*)$")
MF = re.compile(r"^v_mfma\w*\s+a\[\d+:\d+\],\s*(v\[\d+:\d+\]),\s*(v\[\d+:\d+\]),")
CAP = 40


def _regs(tok):
    m = re.match(r"v\[(\d+):(\d+)\]", tok) or re.match(r"v(\d+)$", tok)
    if not m:
        return set()
    a = int(m.group(1))
    b = int(m.group(2)) if m.lastindex == 2 else a
    return set(range(a, b + 1))


class Isa:
    def __init__(self, path):
        self.path = path
        self.L = [l.strip() for l in open(path).read().splitlines()]
        L = self.L
        self.lab = {l[:-1]: i for i, l in enumerate(L) if re.match(r"^\.LBB\d+_\d+:$", l)}
        self.reads = {}
        for i, l in enumerate(L):
            m = RD.match(l)
            if m:
                offs = [int(x) for x in re.findall(r"offset\d?:(\d+)", m.group(4))]
                if "st64" in m.group(1):
                    offs = [o * 256 for o in offs]
                elif m.group(1).startswith("ds_read2"):
                    offs = [o * 4 for o in offs]
                self.reads[i] = dict(op=m.group(1), dst=m.group(2), base=m.group(3), offs=offs or [0])
        self._cls = {}

    # ---- classes
    def mfma_b(self, i):
        """The result of the read at line i is the second source of an MFMA on some path and the first on none
        (None: not decided).  The paths follow fall-through and branch targets until the result registers are
        redefined."""
        dst = self.reads[i]["dst"]
        rs = _regs(dst)
        seen, work, found = set(), [i + 1], None
        while work:
            j, n = work.pop(), 0
            while j < len(self.L) and j not in seen and n < 3000:  # (a path: at most 3000 lines)
                seen.add(j)
                n += 1
                x = self.L[j]
                m = MF.match(x)
                if m:
                    if m.group(2) == dst:
                        found = True
                        break
                    if m.group(1) == dst:
                        return False
                if x.startswith("s_endpgm"):
                    break
                m = re.match(r"^s_c?branch\w*\s+(\.LBB\d+_\d+)", x)
                if m:
                    work.append(self.lab[m.group(1)])
                    if x.startswith("s_branch"):
                        break
                t = x.split(None, 1)
                if len(t) == 2 and not x.startswith(("buffer_store", "ds_write", "s_", ".")) and _regs(t[1].split(",")[0].strip()) & rs:
                    break  # redefined
                j += 1
        return found

    def rclass(self, i, fp4):
        if i not in self._cls:
            r = self.reads[i]
            c = "other"
            if r["op"] == "ds_read_b128":
                if fp4 and r["offs"][0] % 1024:
                    c = "operand"
                elif self.mfma_b(i):
                    c = "operand"
            self._cls[i] = c
        return self._cls[i]

    def m0(self, k):
        """Destination of the DMA at line k as written: (scalar register, constant) or None."""
        for j in range(k - 1, max(0, k - 80), -1):
            x = self.L[j]
            m = re.match(r"^s_mov_b32 m0, (s\d+)$", x)
            if m:
                return m.group(1), 0
            m = re.match(r"^s_add_i32 m0, (s\d+), (0x[0-9a-f]+|\d+)$", x)
            if m:
                return m.group(1), int(m.group(2), 0)
            if re.search(r"\bm0\b", x.split(None, 1)[1].split(",")[0] if " " in x else ""):
                return None
        return None

    # ---- dataflow
    def blocks(self):
        L = self.L
        starts = {0} | set(self.lab.values())
        for i, l in enumerate(L):
            if l.startswith(("s_cbranch", "s_branch", "s_endpgm")):
                starts.add(i + 1)
        starts = sorted(s for s in starts if s < len(L))
        nxt = {s: (starts[k + 1] if k + 1 < len(starts) else len(L)) for k, s in enumerate(starts)}
        succ = {}
        for s in starts:
            e = nxt[s]
            last = L[e - 1] if e > s else ""
            out = []
            m = re.match(r"^s_c?branch\w*\s+(\.LBB\d+_\d+)", last)
            if m:
                out.append(self.lab[m.group(1)])
            if not last.startswith(("s_branch", "s_endpgm")) and e < len(L):
                out.append(e)
            succ[s] = out
        return starts, nxt, succ

    def step(self, seqs, i, events=None):
        x = self.L[i]
        if i in self.reads:
            return frozenset((s + (i,))[-CAP:] for s in seqs)
        if x.startswith("s_waitcnt"):
            m = re.search(r"lgkmcnt\((\d+)\)", x)
            if m:
                n = int(m.group(1))
                return frozenset((s[len(s) - n :] if n else ()) for s in seqs)
            return seqs
        if events is not None and (x.startswith("s_barrier") or re.match(r"^buffer_load.*\blds$", x)):
            events[i] = sorted({r for s in seqs for r in s})
        return seqs

    def pending(self):
        """-> {line of a DMA or s_barrier: sorted lines of the reads that may be pending there}."""
        starts, nxt, succ = self.blocks()
        inn = {s: None for s in starts}
        inn[starts[0]] = frozenset([()])
        work = [starts[0]]
        while work:
            b = work.pop()
            seqs = inn[b]
            for i in range(b, nxt[b]):
                seqs = self.step(seqs, i)
            for t in succ[b]:
                new = seqs if inn[t] is None else inn[t] | seqs
                if new != inn[t]:
                    assert len(new) <= 4096, "too many pending-read sequences"
                    inn[t] = new
                    work.append(t)
        ev = {}
        for b in starts:
            if inn[b] is None:
                continue
            seqs = inn[b]
            for i in range(b, nxt[b]):
                seqs = self.step(seqs, i, ev)
        return ev


def check(path, fp4, verbose=False, out=print):
    """-> (violations, stats).  A violation: (rule, line of the DMA / barrier, text, [(line, text, class) of the reads])."""
    a = Isa(path)
    ev = a.pending()
    bad, st = [], dict(dma=0, dma_nt=0, barriers=0, dma_pending=0, pairs_operand=0, pairs_other=0, reads=len(a.reads))
    rows = []
    for k in sorted(ev):
        x, pend = a.L[k], ev[k]
        info = [(r, a.L[r], a.rclass(r, fp4)) for r in pend]
        if x.startswith("s_barrier"):
            st["barriers"] += 1
            if pend:
                bad.append(("R3", k + 1, x, info))
            continue
        nt = bool(re.search(r"\bnt\b", x))
        st["dma"] += 1
        st["dma_nt"] += nt
        if not pend:
            continue
        st["dma_pending"] += 1
        oth = [t for t in info if t[2] != "operand"]
        st["pairs_operand"] += len(info) - len(oth)
        st["pairs_other"] += len(oth)
        rows.append((k, x, nt, info))
        if oth:
            bad.append(("R1", k + 1, x, oth))
        elif fp4 and not nt:
            bad.append(("R2", k + 1, x, info))
    if verbose:
        for k, x, nt, info in rows:
            d = a.m0(k)
            out(f"   line {k + 1}: DMA {'ring' if nt else 'chunk'} -> m0 = {d[0] + ('+%d' % d[1] if d[1] else '') if d else '?'}; pending: "
                + ", ".join(f"{a.reads[r]['base']}+{'/'.join(map(str, a.reads[r]['offs']))}[{a.reads[r]['op'][8:]},{c}]@{r + 1}" for r, _, c in info))
    return bad, st


def report(path, fp4, verbose=False, out=print):
    bad, st = check(path, fp4, verbose, out)
    out(f"{path}: {st['dma']} asynchronous loads into LDS ({st['dma_nt']} ring, {st['dma'] - st['dma_nt']} chunk), {st['reads']} LDS reads, {st['barriers']} barriers; "
        f"{st['dma_pending']} loads issued with a read pending: {st['pairs_operand']} (read, load) pairs of class operand, {st['pairs_other']} other; VIOLATIONS {len(bad)}")
    for rule, ln, x, info in bad[: (200 if verbose else 12)]:
        out(f"   {rule} line {ln}: {x}   pending: " + "; ".join(f"{r + 1}: {t} [{c}]" for r, t, c in info[:6]))
    return bad, st


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("-")]
    nbad = 0
    for p in args:
        fp4 = "--fp4" in sys.argv or ("fp4" in p and "--bf16" not in sys.argv)
        nbad += len(report(p, fp4, "-v" in sys.argv)[0])
    sys.exit(1 if nbad else 0)
