"""This module is the lane check of machine IR, which finds the use of a lane of a partly defined register that some
path did not define.

    python -m zmoe.kernel.checks.lanecheck FILE.mir [--max 20] [--quiet] [--strict]      exit status 1 on a violation

The input is the MIR text of `llc -stop-after=greedy`, i.e. the machine IR behind the scalar register allocator.  The
check goes with compiler_patches/ because it shows the defect of LLVM issue llvm/llvm-project#225054 one stage before
the final ISA, and that the patch removes it.  It is a text analysis of one function and does not verify the
machine IR as a whole.

The analysis is a forward must-dataflow over the control-flow graph. It tracks, for every virtual register, the set
of its 32-bit lanes (sub0, sub1, ...) that hold a defined value, and for every stack slot the set of lanes that were
stored from a defined lane. The transfer functions are:
  %v = ...                      all lanes of %v defined
  [undef] %v.subX = ...         the lanes of subX added (with sub-register liveness `undef` only says that the other
                                lanes are not read; lanes defined earlier keep their value)
  SI_SPILL_*_SAVE %v, %stack.n  slot n := the defined lanes of %v            (a spill writes the whole register)
  %v = SI_SPILL_*_RESTORE %stack.n      %v := the lanes of slot n
  %a = COPY %b (same class, no sub-register)   %a := %b
At a join the sets are intersected. A VIOLATION is a use `%v.subX` (not flagged undef) of a lane that is not defined
on some path while other lanes of %v are. The register allocator's own liveness never allows that, except through a
stack slot whose lanes were overwritten by the spill of a partly defined register (LLVM issue
llvm/llvm-project#225054). A register of which NO lane is defined on some path is counted as UNDEFPATH. The source
program leaves the value undefined there (e.g. an undef PHI input) and the allocator stores nothing. A full-register
use (by an instruction other than a spill or a copy) of a register is a VIOLATION too if one of its undefined lanes
is undefined BECAUSE a reload read it from a slot that did not hold it. Otherwise it is counted as FULLUSE. The source
program itself then reads a lane that is defined on some paths only (an IMPLICIT_DEF'd half of a packed operand, a
resource word under a branch). FULLUSE is not part of the exit status unless --strict is given."""
import re
import sys

RE_BB = re.compile(r"^  bb\.(\d+)[ .:(]")
RE_SUCC = re.compile(r"%bb\.(\d+)")
RE_REGDECL = re.compile(r"-\s*\{\s*id:\s*(\d+),\s*class:\s*([A-Za-z0-9_]+)")
RE_OP = re.compile(r"((?:(?:undef|dead|killed|internal|early-clobber|implicit|implicit-def|renamable|debug-use)\s+)*)%(\d+)(?:\.([a-z0-9_]+))?(?::([A-Za-z0-9_]+))?")
RE_STACK = re.compile(r"%stack\.(\d+)")


def nlanes(cls):
    m = re.search(r"_(\d+)", cls or "")
    return max(1, int(m.group(1)) // 32) if m else 1


def sublanes(sub, n):
    if sub is None:
        return (1 << n) - 1
    if sub in ("lo16", "hi16"):
        return 1
    m = 0
    for part in sub.split("_"):
        if part.startswith("sub"):
            m |= 1 << int(part[3:])
        elif part in ("lo16", "hi16"):
            m |= 1
    return m


def parse(path):
    cls, blocks, order, cur = {}, {}, [], None
    for ln, line in enumerate(open(path), 1):
        if cur is None:
            m = RE_REGDECL.search(line)
            if m:
                cls[int(m.group(1))] = m.group(2)
        m = RE_BB.match(line)
        if m:
            cur = int(m.group(1))
            blocks[cur] = dict(ins=[], succ=[])
            order.append(cur)
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.startswith("successors:"):
            blocks[cur]["succ"] = [int(x) for x in RE_SUCC.findall(s)]
            continue
        if not s or s.startswith("liveins:") or s == "..." or s.startswith(";"):
            continue
        if line.startswith("    "):
            blocks[cur]["ins"].append((ln, s))
    return cls, blocks, order


def split_ins(s):
    """-> (defs, uses, opcode, slot); defs / uses = [(flags, vreg, sub, cls)]"""
    body = s.split(" :: ")[0]
    if " = " in body:
        lhs, rhs = body.split(" = ", 1)
    else:
        lhs, rhs = "", body
    toks = rhs.split()
    op = next((t for t in toks if not t.endswith(",") and re.match(r"^[A-Z_][A-Za-z0-9_]*$", t)), toks[0] if toks else "")
    defs = [m.groups() for m in RE_OP.finditer(lhs)]
    uses, idefs = [], []
    for m in RE_OP.finditer(rhs):
        (idefs if "implicit-def" in m.group(1) else uses).append(m.groups())
    st = RE_STACK.search(rhs)
    return defs + idefs, uses, op, (int(st.group(1)) if st else None)


def analyse(path, strict=False):
    cls, blocks, order = parse(path)
    width = {}

    def w(v, c):
        if c:
            cls.setdefault(v, c)
        if v not in width:
            width[v] = nlanes(cls.get(v))
        return width[v]

    prog = {b: [(ln, s) + split_ins(s) for ln, s in blocks[b]["ins"]] for b in order}
    preds = {b: [] for b in order}
    for b in order:
        for t in blocks[b]["succ"]:
            if t in preds:
                preds[t].append(b)
    TOP = None  # not reached yet
    out = {b: TOP for b in order}

    def run(b, state, report):
        R, S, U = dict(state[0]), dict(state[1]), dict(state[2])
        for ln, s, defs, uses, op, slot in prog[b]:
            save, restore = "_SAVE" in op and op.startswith("SI_SPILL"), "_RESTORE" in op and op.startswith("SI_SPILL")
            for fl, v, sub, c in uses:
                v = int(v)
                n = w(v, c)
                if "undef" in fl:
                    continue
                have = R.get(v, 0)
                need = sublanes(sub, n) & ((1 << n) - 1)
                if need & ~have and not have and not save and report is not None:
                    # no lane at all is defined on some path: the value itself is undefined there in the source
                    # program (an undef PHI input: the allocator stores nothing on that path), not a lost lane
                    report.append(("UNDEFPATH", ln, f"%{v}", need, s))
                elif sub is not None and need & ~have and report is not None:
                    report.append(("VIOLATION", ln, f"%{v}.{sub}", need & ~have, s))
                elif sub is None and need & ~have and not save and op != "COPY" and op != "KILL" and report is not None:
                    # U: lanes that are undefined BECAUSE a reload read them from a slot that did not hold them
                    report.append(("VIOLATION" if need & ~have & U.get(v, 0) else "FULLUSE", ln, f"%{v}", need & ~have, s))
            if save and slot is not None:
                first = s.split(op, 1)[1].split(",")[0].strip().split()[-1]  # the stored register (may be physical)
                if first.startswith("%") and uses:
                    S[slot] = R.get(int(uses[0][1]), 0) if uses[0][2] is None else 0
                else:
                    S[slot] = 0xFFFF  # a physical register: whole
            for fl, v, sub, c in defs:
                v = int(v)
                n = w(v, c)
                full = (1 << n) - 1
                if restore and slot is not None and sub is None:
                    R[v] = S.get(slot, 0) & full
                    U[v] = full & ~R[v]
                elif op == "COPY" and sub is None and len(uses) == 1 and uses[0][2] is None and w(int(uses[0][1]), uses[0][3]) == n:
                    R[v] = R.get(int(uses[0][1]), 0)
                    U[v] = U.get(int(uses[0][1]), 0)
                elif sub is None:
                    R[v] = full
                    U[v] = 0
                else:
                    R[v] = (R.get(v, 0) | sublanes(sub, n)) & full
                    U[v] = U.get(v, 0) & ~sublanes(sub, n)
        return R, S, {k: x for k, x in U.items() if x}

    def meet(sts):
        sts = [x for x in sts if x is not TOP]
        if not sts:
            return TOP
        R = {k: v for k, v in sts[0][0].items()}
        S = {k: v for k, v in sts[0][1].items()}
        U = {k: v for k, v in sts[0][2].items()}
        for r, s, u in sts[1:]:
            R = {k: v & r[k] for k, v in R.items() if k in r and v & r[k]}
            S = {k: v & s[k] for k, v in S.items() if k in s and v & s[k]}
            for k, v in u.items():
                U[k] = U.get(k, 0) | v
        return R, S, U

    entry = order[0]
    work, inq = [entry], {entry}
    while work:
        b = work.pop(0)
        inq.discard(b)
        st = ({}, {}, {}) if b == entry else meet([out[p] for p in preds[b]])
        if st is TOP:
            continue
        new = run(b, st, None)
        if new != out[b]:
            out[b] = new
            for t in blocks[b]["succ"]:
                if t in out and t not in inq:
                    work.append(t)
                    inq.add(t)
    rep = []
    for b in order:
        st = ({}, {}, {}) if b == entry else meet([out[p] for p in preds[b]])
        if st is not TOP:
            run(b, st, rep)
    nins = sum(len(prog[b]) for b in order)
    nsave = sum(1 for b in order for x in prog[b] if x[4].startswith("SI_SPILL") and "_SAVE" in x[4])
    nrest = sum(1 for b in order for x in prog[b] if x[4].startswith("SI_SPILL") and "_RESTORE" in x[4])
    return nins, nsave, nrest, rep


if __name__ == "__main__":
    a = sys.argv[1:]
    mx = int(a[a.index("--max") + 1]) if "--max" in a else 20
    strict, quiet = "--strict" in a, "--quiet" in a
    nins, nsave, nrest, rep = analyse(a[0], strict)
    vio = [r for r in rep if r[0] == "VIOLATION"]
    ful = [r for r in rep if r[0] == "FULLUSE"]
    und = [r for r in rep if r[0] == "UNDEFPATH"]
    print(f"{a[0]}: {nins} instructions, {nsave} spills, {nrest} reloads, {len(vio)} VIOLATIONS (a lane of a partly defined register used that some path did not define), "
          f"{len(ful)} full uses of a register partly defined in the source, {len(und)} uses of a register undefined on some path")
    if not quiet:
        for kind, ln, what, lanes, s in (vio + (ful + und if strict else []))[:mx]:
            print(f"  {kind} line {ln}: {what} lanes {[i for i in range(16) if lanes >> i & 1]} undefined in: {s[:150]}")
    sys.exit(1 if vio or (strict and ful) else 0)
