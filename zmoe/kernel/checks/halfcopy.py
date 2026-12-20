"""This module is the miscompile detector, which reads the final ISA of a kernel and finds the use of a kernel
argument that was never stored.

    python -m zmoe.kernel.checks.halfcopy FILE.s [FILE.s ...]      exit status 1 if a file has a CONFIRMED use

The defect it looks for is LLVM issue llvm/llvm-project#225054 (compiler_patches/README.md).  LLVM merges the
kernel-argument loads into wide scalar registers (s_load_dwordx4 / x8 / x16, with two to eight arguments in one
register).  When such a register is split and spilled (to lanes of a VGPR), a split copies only PART of it (the
arguments that are live there) and the WHOLE register is spilled, so the other lanes of the spill slot receive
whatever the scalar registers held.  That is by itself legal, because the compiler may store dead lanes, and it is
common (the default builds have several).  It is a miscompile when such a lane is reloaded and USED.

The analysis is a forward dataflow over the final ISA.  Every scalar register and every spill lane carries a tag.
("K", offset) is the kernel-argument dword at that byte offset.  ("T", line) is a value computed at that line.
("S", offset, line) is STALE, that is, a lane that stands for argument dword `offset` of a merged argument register
but was filled at `line` from a register that held something else.  Its neighbors in the spill group hold the
consecutive argument dwords.  A group is a run of consecutive lanes written from consecutive scalar registers.  A
group with ONE argument dword, in front, is a buffer resource made from an argument and is skipped.  Stale tags
follow reloads, moves and re-spills.  At a join a value is stale only if it is the same stale lane on every path, so
a report is definite, and a use that is stale on some paths only can be missed.  The detector reports every
instruction that READS a stale value (anything but a move, a spill or a reload), i.e. that computes with an argument
that was never stored.  Only the reads that confirmed() keeps set the exit status.

One limit is that the detector reads the first function of a listing (parse() stops at the first `.size` directive),
so a second kernel in the same listing is not read.  checks/guard.py hands it every function of a listing as a
listing of its own.

The detector is plain Python and runs without a GPU and without FlyDSL.  The input is the listing FlyDSL writes as
NN_final_isa.s with FLYDSL_DUMP_IR=1 or FLYDSL_DEBUG_DUMP_ASM=1 (in the directory that FLYDSL_DUMP_DIR names).
checks/guard.py does this for every build before its first launch."""
import re
import sys

SREG = re.compile(r"\bs(\d+)\b|\bs\[(\d+):(\d+)\]")
NODEF = ("s_cmp", "s_bitcmp", "s_cbranch", "s_branch", "s_waitcnt", "s_barrier", "s_nop", "s_sleep", "s_endpgm", "buffer_", "ds_", "scratch_", "v_writelane", "s_setprio")


def sregs(o):
    out = []
    for m in SREG.finditer(o):
        out += [int(m.group(1))] if m.group(1) else list(range(int(m.group(2)), int(m.group(3)) + 1))
    return out


def parse(path):
    ins, labels = [], {}
    for ln, line in enumerate(open(path), 1):
        s = line.split(";")[0].rstrip()
        m = re.match(r"^(\.?[A-Za-z_][\w.$]*):", s)
        if m:
            labels[m.group(1)] = len(ins)
            continue
        if not s.startswith("\t") or s.strip().startswith("."):
            if s.strip().startswith(".size") and ins:
                break
            continue
        t = s.strip().split(None, 1)
        ins.append((ln, t[0], [o.strip() for o in (t[1] if len(t) > 1 else "").split(",")]))
    return ins, labels


def isdef(mn):
    return not mn.startswith(NODEF) and (mn.startswith("s_") or mn.startswith(("v_readfirstlane", "v_cmp")))


def step(st, x):
    """st: dict key -> tag (key: int = sgpr, (vreg, lane) = spill lane).  -> new dict."""
    ln, mn, ops = x
    st = dict(st)
    if mn.startswith("s_load_dword") and len(ops) == 3 and all(st.get(r, (None,))[0] == "KB" for r in sregs(ops[1])) and re.fullmatch(r"(0x[0-9a-fA-F]+|\d+)", ops[2]):
        off = int(ops[2], 0)
        for k, r in enumerate(sregs(ops[0])):
            st[r] = ("K", off + 4 * k)
    elif mn in ("s_mov_b32", "s_mov_b64") and SREG.fullmatch(ops[1]):
        src = [st.get(r, ("T", ln)) for r in sregs(ops[1])]
        for r, t in zip(sregs(ops[0]), src):
            st[r] = t
    elif mn == "v_writelane_b32":
        st[(ops[0], int(ops[2]))] = st.get(sregs(ops[1])[0], ("T", ln)) if SREG.fullmatch(ops[1]) else ("T", ln)
    elif mn == "v_readlane_b32":
        if sregs(ops[0]):  # (the destination can be vcc_lo / vcc_hi)
            st[sregs(ops[0])[0]] = st.get((ops[1], int(ops[2])), ("T", ln))
    elif isdef(mn):
        for r in sregs(ops[0]):
            st[r] = ("T", ln)
    return st


def merge(a, b):
    if a is None:
        return dict(b)
    return {k: (a[k] if a[k] == b[k] else ("X", 0)) for k in a.keys() & b.keys()}


def flow(ins, succ, stale):
    """stale: {instruction index of a v_writelane: argument offset} -> IN states."""
    IN = [None] * len(ins)
    IN[0] = {0: ("KB", 0), 1: ("KB", 1)}
    work = [0]
    while work:
        i = work.pop()
        out = step(IN[i], ins[i])
        if i in stale:
            ln, mn, ops = ins[i]
            if out[(ops[0], int(ops[2]))][0] != "K":
                out[(ops[0], int(ops[2]))] = ("S", stale[i], ln)
        for j in succ[i]:
            m = merge(IN[j], out)
            if m != IN[j]:
                IN[j] = m
                work.append(j)
    return IN


def analyse(path):
    ins, labels = parse(path)
    n = len(ins)
    succ = [[] for _ in range(n)]
    for i, (ln, mn, ops) in enumerate(ins):
        if mn == "s_branch":
            succ[i] = [labels[ops[0]]]
        elif mn.startswith("s_cbranch"):
            succ[i] = [labels[ops[0]], i + 1]
        elif mn != "s_endpgm" and i + 1 < n:
            succ[i] = [i + 1]
    IN = flow(ins, succ, {})
    loads = set()  # [lo, hi) argument bytes of the merged loads
    for i, (ln, mn, ops) in enumerate(ins):
        if mn.startswith("s_load_dword") and len(ops) == 3 and IN[i] is not None and all(IN[i].get(r, (None,))[0] == "KB" for r in sregs(ops[1])):
            loads.add((int(ops[2], 0), int(ops[2], 0) + 4 * len(sregs(ops[0]))))
    # spill groups: consecutive lanes of one VGPR written from consecutive scalar registers (other instructions may sit between)
    groups, cur = [], []
    for i, (ln, mn, ops) in enumerate(ins):
        if mn == "v_writelane_b32" and SREG.fullmatch(ops[1]):
            item = (i, ops[0], int(ops[2]), sregs(ops[1])[0])
            if cur and cur[-1][1] == item[1] and cur[-1][2] + 1 == item[2] and cur[-1][3] + 1 == item[3] and i - cur[-1][0] <= 12:
                cur.append(item)
            else:
                if len(cur) > 1:
                    groups.append(cur)
                cur = [item]
    if len(cur) > 1:
        groups.append(cur)
    stale = {}
    for g in groups:
        tags = [IN[i].get(r, ("T", 0)) if IN[i] is not None else ("T", 0) for i, _, _, r in g]
        if not any(t[0] == "K" for t in tags) or all(t[0] == "K" for t in tags):
            continue
        k0 = next(k for k, t in enumerate(tags) if t[0] == "K")
        # (a buffer resource made from an argument is also "argument dword, computed, computed, computed": one
        # argument dword, in front; a merged argument register holds at least two, or has the dead part in front)
        if k0 == 0 and sum(t[0] == "K" for t in tags) == 1:
            continue
        base = tags[k0][1] - 4 * k0
        if all(t == ("K", base + 4 * k) for k, t in enumerate(tags) if t[0] == "K"):  # where a merged register has them
            for k, (i, v, lane, r) in enumerate(g):
                # ... and the lane belongs to the same merged load as one of the group's argument dwords
                if tags[k][0] != "K" and any(lo <= base + 4 * k < hi and any(lo <= t[1] < hi for t in tags if t[0] == "K") for lo, hi in loads):
                    stale[i] = base + 4 * k
    IN = flow(ins, succ, stale)
    uses = []
    for i, (ln, mn, ops) in enumerate(ins):
        if IN[i] is None or mn in ("s_mov_b32", "s_mov_b64", "v_writelane_b32", "v_readlane_b32"):
            continue
        for k, o in enumerate(ops):
            if k == 0 and isdef(mn):
                continue
            for r in sregs(o):
                t = IN[i].get(r, ("T", 0))
                if t[0] == "S":
                    uses.append((ln, mn + " " + ", ".join(ops), r, t))
    return len(ins), len(groups), len(stale), uses


def confirmed(uses):
    """The uses that cannot be a reused spill slot.  In such a use the stale lane stands for the HIGH dword of an 8-byte
    argument and is masked to 16 bits, which is how the high half of an address enters a buffer resource
    (`s_and_b32 d, s, 0xffff`).  (A lane of a dead argument may be given to another scalar, and its reads then show up
    as uses of a "stale" lane.  The working builds have such reports, but never one of this form.)"""
    return [u for u in uses if u[3][1] % 8 == 4 and re.fullmatch(r"s_and_b32 s\d+, s\d+, 0xffff", u[1]) and int(u[1].split(",")[1].strip()[1:]) == u[2]]


if __name__ == "__main__":
    rc = 0
    for p in sys.argv[1:]:
        n, ng, ns, uses = analyse(p)
        conf = confirmed(uses)
        print(f"{p}: {n} instructions, {ng} spill groups, {ns} stale lanes, {len(uses)} reads of a stale lane, {len(conf)} CONFIRMED (an address made from an argument that was never stored)")
        seen = set()
        for ln, txt, r, t in conf:
            if (t[1], t[2]) not in seen:
                seen.add((t[1], t[2]))
                print(f"  line {ln}: {txt}   <- s{r} stands for kernel-argument dword {t[1]:#x} (the high half of the 8-byte argument at {t[1] - 4:#x}) but its spill slot was filled at line {t[2]} from a register holding something else")
        rc |= bool(conf)
    sys.exit(rc)
