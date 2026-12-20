#!/usr/bin/env python3
"""This script computes by arithmetic the bytes a call needs and the bytes its loops issue.

The script computes three figures per call, to put next to the counted bytes:

    floor   the same for every kernel at a point: the weights of the active experts once, x once (M x H x 2), y once
    need    every byte once per reader: the weights of every tile (Z-MoE) or row block (baseline) once, the x rows
            of a piece or row block once, h and the partial outputs written once and read back once, y once
    issue   what the loops load as written: Z-MoE loads a piece's x rows once per gate and up pass and its h rows
            once per column pass of the down sweep; the baseline's first kernel loads a row block's x rows in each
            of its I / tile_n workgroups and its second kernel the block's h rows in each of its H / tile_n
            workgroups. issue >= need. What the L2 serves of the difference never reaches memory, so a counted
            value lies between need and issue unless the kernel fetches more than it uses.

Z-MoE, with H 7168 and I 2048 (MXFP4 is 0.5 B a weight and 1 scale byte per 32):
    tile = (expert, BM rows); piece = the units [a, b) of a tile on one workgroup, n = b - a
    weights   every unit of every tile once: tiles x (w1 + s1 + w2 + s2) bytes of an expert
    x         rows x H x 2 per piece; issue: times the gate and up passes of the piece (`gpasses`)
    h         rows x 64 n x 2 stored and read back; issue: read times the column passes
    slab      the partial outputs: rows x H x 4 per piece (2 with half-size partials), stored and read back by the
              reducers; stores of padding rows are dropped
    y         M x H x 2 stored
    plan      upper bounds: the ids and weights the workgroups read, a 64 B flag line per workgroup
Baseline (a row block = BM sorted rows of one expert):
    first kernel    grid = blocks x I / tile_n; a workgroup reads 2 tile_n rows of w1 x H and the block's x rows and
                    stores rows x tile_n x 2 of h
    second kernel   grid = blocks x H / tile_n; a workgroup reads tile_n rows of w2 x I and the block's h rows and
                    adds rows x tile_n x 2 into y with an atomic add (the line is read, then written back)
    sorter          fills y with zeros (M x H x 2) and writes the sorted rows

The inputs are the json files that parse.py wrote for counter runs of drv.py. Their `runs` records carry the rows
per expert of the input, the build and the plan. The script needs Python only and no GPU, and it runs in seconds.

    python benchmarks/bytes/need.py out/z_r.json out/b_r.json --json out/need.json
"""
import argparse
import json
import sys


def gpasses(n, sizes):
    """Gate and up passes of a piece of n units, as the kernel chains them. The chain is full passes of
    sizes[0], a borrow for 6 + 2, and then one masked pass (sizes 8, 4, 2, 1) or the binary remainder."""
    sizes = tuple(sizes)
    top = sizes[0]
    mask = sizes == (8, 4, 2, 1)
    nfull, rem = divmod(n, top)
    bor = 1 if (top == 6 and 2 <= rem <= 3 and nfull >= 1) else 0
    nfull -= bor
    rem += bor * top
    if mask and len(sizes) > 1 and rem > sizes[1]:
        nfull, rem = nfull + 1, 0
    p = nfull
    for i in range(1, len(sizes)):
        cnt = (1 if rem > (sizes[i + 1] if i + 1 < len(sizes) else 0) else 0) if mask else rem // sizes[i]
        p += cnt
        rem = 0 if cnt * sizes[i] >= rem else rem - cnt * sizes[i]
    return p


def tiles_of(counts, BM):
    """Rows of every tile or row block. The experts come in id order, and an expert's rows are cut into blocks of
    BM, of which the last can be short."""
    out = []
    for r in counts:
        while r > 0:
            out.append(min(r, BM))
            r -= BM
    return out


def need_z(r):
    H, I, K, M, BM = r["H"], r["I"], r["K"], r["M"], r["BM"]  # noqa: E741
    sl = 2 if r["slab_half"] else 4
    rows = tiles_of(r["counts"], BM)
    nme = r.get("nme") or [-(-q // 16) for q in rows]
    ok = len(rows) == len(nme) and all(-(-a // 16) == b for a, b in zip(rows, nme))
    if not ok:  # (a plan whose tiles are not the experts' rows in id order: fall back on whole blocks)
        rows = [16 * n for n in nme]
    T = len(nme)
    wexp = r["w1_bytes"] + r["s1_bytes"] + r["w2_bytes"] + r["s2_bytes"]
    P = dict(w_gate=[T * (r["w1_bytes"] + r["s1_bytes"]) // 2] * 2, w_up=[T * (r["w1_bytes"] + r["s1_bytes"]) // 2] * 2, w_down=[T * (r["w2_bytes"] + r["s2_bytes"])] * 2)
    x = [0, 0]
    hr = [0, 0]
    hw = sw = sr = 0
    npc = npass = ncol = 0
    for _, ps in r.get("pieces", []):
        for t, a, b in ps:
            n = b - a
            g = gpasses(n, r["g_slots"][str(nme[t])])
            c = r["ncp"][str(nme[t])]
            x[0] += rows[t] * H * 2
            x[1] += g * rows[t] * H * 2
            hw += rows[t] * 64 * n * 2
            hr[0] += rows[t] * 64 * n * 2
            hr[1] += c * rows[t] * 64 * n * 2
            sw += rows[t] * H * sl
            sr += rows[t] * H * sl
            npc, npass, ncol = npc + 1, npass + g, ncol + c
    g = r["CUS"]
    plan = (g * M * K * 4 + M * K * 8) if r.get("plan") == "direct" else (sum(rows) * 4 * 2 + M * K * 12)
    rd = dict(P, x=x, h=hr, slab=[sr, sr], plan=[plan, plan])
    wr = dict(h=[hw, hw], slab=[sw, sw], y=[M * H * 2] * 2, flags=[g * 64 * 2] * 2)
    act = sum(1 for q in r["counts"] if q)
    return dict(read=rd, write=wr, floor=dict(read=act * wexp + M * H * 2, write=M * H * 2), facts=dict(tiles=T, pieces=npc, gu_passes=npass, col_passes=ncol, rows=sum(rows), active=sum(1 for q in r["counts"] if q), weights_per_expert=wexp,
                                               tiles_match_counts=ok, BM=BM, slab=("q15" if r["slab_half"] else "fp32"), plan=r.get("plan"), units_per_piece=round(T * r["U"] / max(npc, 1), 2)))


def need_b(r):
    M = r["M"]
    H, I, K = 7168, 2048, 8  # noqa: E741  (DeepSeek-V3; the baseline record carries no shape)
    BM = r["BM"]
    c1, c2 = r["c1"], r["c2"]
    rows = tiles_of(r["counts"], BM)
    B = len(rows)
    n1, n2 = I // c1["tn"], H // c2["tn"]
    w1 = B * 2 * I * H * 17 // 32
    w2 = B * H * I * 17 // 32
    xr = sum(rows) * H * 2
    hb = sum(rows) * I * 2
    yb = sum(rows) * H * 2
    k1 = dict(read=dict(w_gate=[w1 // 2] * 2, w_up=[w1 // 2] * 2, x=[xr, n1 * xr], plan=[sum(rows) * 4 * n1] * 2), write=dict(h=[hb, hb]))
    k2 = dict(read=dict(w_down=[w2, w2], h=[hb, n2 * hb], y=[yb, yb], plan=[sum(rows) * 8 * n2] * 2), write=dict(y=[yb, yb]))
    ks = dict(read=dict(plan=[M * K * 8] * 2), write=dict(y=[M * H * 2] * 2, plan=[B * BM * 8 + B * 4] * 2))
    rd, wr = {}, {}
    for k in (k1, k2, ks):
        for nm, v in k["read"].items():
            rd[nm] = [rd.get(nm, [0, 0])[0] + v[0], rd.get(nm, [0, 0])[1] + v[1]]
        for nm, v in k["write"].items():
            wr[nm] = [wr.get(nm, [0, 0])[0] + v[0], wr.get(nm, [0, 0])[1] + v[1]]
    act = sum(1 for q in r["counts"] if q)
    return dict(read=rd, write=wr, floor=dict(read=act * 3 * H * I * 17 // 32 + M * H * 2, write=M * H * 2), kernels=dict(gemm1=k1, gemm2=k2, sorter=ks),
                facts=dict(tiles=B, rows=sum(rows), active=sum(1 for q in r["counts"] if q), BM=BM, tn1=c1["tn"], tn2=c2["tn"], wg1=B * n1, wg2=B * n2, grid1=r.get("grid1"), grid2=r.get("grid2"),
                           bnt1=c1.get("bcm"), bnt2=c2.get("bcm"), xcd1=c1.get("xcd"), xcd2=c2.get("xcd"), kw=c1.get("kw"), tk1=c1.get("tk"), tk2=c2.get("tk")))


def tot(d, j):
    return sum(v[j] for v in d.values())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="example:  python benchmarks/bytes/need.py out/z_r.json --json out/need.json")
    p.add_argument("files", nargs="+", help="json files written by parse.py")
    p.add_argument("--json", metavar="FILE", help="also write the figures to FILE (the input of table.py)")
    a = p.parse_args()
    out = {}
    for f in a.files:
        for r in json.load(open(f))["runs"]:
            key = f"{r['point']}|{r['variant']}"
            if key in out:
                continue
            n = need_z(r) if "g_slots" in r else need_b(r) if "c1" in r else None
            if n is None:
                print(f"need.py: {key}: the run has no plan record ({r.get('info_error') or r.get('plan_error')})", file=sys.stderr)
                continue
            n["M"], n["point"], n["variant"] = r["M"], r["point"], r["variant"]
            out[key] = n
    MB = 1e6
    print("point      variant                                  | read need / issue MB | write need / issue MB | parts read need(issue) MB ... | write ...")
    for key, n in out.items():
        rd, wr = n["read"], n["write"]
        parts = " ".join(f"{k} {v[0] / MB:.0f}" + (f"({v[1] / MB:.0f})" if v[1] != v[0] else "") for k, v in rd.items())
        wparts = " ".join(f"{k} {v[0] / MB:.0f}" for k, v in wr.items())
        print(f"{n['point']:10s} {n['variant'][:40]:40s} | {tot(rd, 0) / MB:8.0f} / {tot(rd, 1) / MB:8.0f} | {tot(wr, 0) / MB:7.0f} / {tot(wr, 1) / MB:7.0f} | {parts} | {wparts} | {n['facts']}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
