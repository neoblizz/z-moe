"""This module compares the device plan of a lock_on build with the host mirror, word for word.

lock_compare(op, topk_ids, topk_w, mask, g) reads back, after op.plan(...), everything the lock sorter and the plan
tail wrote (row count, the rule's words, sorted ids / weights / tile experts, route -> row table, cut table header,
cuts, tile writers) and compares it with lock_table + lock_sorted of zmoe/kernel/cut.py evaluated on the host from
the routing.  It returns the mirror's dict (plus n_words compared) and raises AssertionError with the first
difference.
"""
import numpy as np
import torch

from zmoe.kernel import cut as ZC
from zmoe.kernel.zmoe import CUT_HDR, TW_SH, cut_tw


def routes(topk_ids, topk_w, mask, E):
    ids = topk_ids.cpu().numpy().astype(np.int64)
    wb = topk_w.cpu().numpy().astype(np.float32).view(np.int32)
    en = np.ones(E, np.int64) if mask is None else (mask.cpu().numpy() != 0).astype(np.int64)
    return ids, wb, en


def lock_compare(op, topk_ids, topk_w, mask, g, rule=True):
    cfg = op.cfg
    E, K, BM, nm, U = cfg.E, cfg.K, cfg.BM, cfg.nm, cfg.U
    M = topk_ids.shape[0]
    torch.cuda.synchronize()
    ids, wb, en = routes(topk_ids, topk_w, mask, E)
    ok = (ids >= 0) & (ids < E)
    ok &= en[np.where(ok, ids, 0)] != 0
    cnt = np.bincount(ids[ok], minlength=E).tolist()
    for t in range(M):  # the mirror needs distinct experts per token (the sorter keeps one row per (token, expert))
        v = ids[t][ok[t]]
        assert len(set(v.tolist())) == len(v), "duplicate expert ids in a token: not a case of this check"
    lock = rule and cfg.LOCK and ZC.lock_fits(M, g, ZC.lock_cb(U, nm, op.cost), nm, M * K // BM + min(E, M * K) + g)
    r = ZC.lock_table(cnt, U, nm, g, op.cost) if lock else None
    if r is None:  # the default plan: no row pieces
        r = dict(sel=-1, k=[0] * E, kh=0)
        tiles, kh, base = ZC.lock_tiles(cnt, nm, r["k"])
        nme = [(rows + 15) // 16 for _, rows in tiles]
        ge, cut, tw = ZC.cut_table(nme, U, g, op.cost)
        fl, C = ZC.cut_header(nme, U, g, op.cost)
        r.update(tiles=tiles, base=base, nme=nme, ge=ge, cut=cut, tw=tw, hdr=[ge, g, fl, C])
    ntl = len(r["tiles"])
    nvb = (op.num_valid._base if op.num_valid._base is not None else op.num_valid).cpu().numpy()
    assert nvb[0] == ntl * BM and nvb[1] == M, ("row count", nvb[:2].tolist(), ntl * BM, M)
    n = 2
    if cfg.LOCK:
        w = nvb[ZC.LOCK_W : ZC.LOCK_W + ZC.LOCK_WORDS].tolist()
        assert w[0] == r["kh"] and w[1] == r["sel"] + 1 and w[8] == ntl, ("rule words", w, r["kh"], r["sel"], ntl)
        if lock:
            exp = [r["kh"], r["sel"] + 1, r["C0"], r["nt0"], r["cmax0"], (1 if r["flat0"] else 0) | (2 if r["near0"] else 0) | (4 if r["keep"] else 0), r["hc"], r["cc"], ntl]
            assert w == exp, ("rule words", w, exp)
        n += ZC.LOCK_WORDS
    lid = np.cumsum(en) - en  # the sorter's expert index: the rank among the enabled experts
    sid, sw, se, pos = ZC.lock_sorted(ids.tolist(), wb.tolist(), en.tolist(), nm, r["k"], M, K)
    d_sid = op.sorted_ids[: ntl * BM].cpu().numpy()
    d_sw = op.sorted_w[: ntl * BM].cpu().numpy().view(np.int32)
    bad = np.flatnonzero(d_sid != np.asarray(sid, np.int64).astype(np.int32))
    assert bad.size == 0, ("sorted_ids", int(bad[0]), int(d_sid[bad[0]]), sid[bad[0]], bad.size)
    bad = np.flatnonzero(d_sw != np.asarray(sw, np.int64).astype(np.int32))
    assert bad.size == 0, ("sorted_w", int(bad[0]), bad.size)
    d_se = op.sorted_e[:ntl].cpu().numpy().tolist()
    assert d_se == se, ("sorted_e (global ids behind the plan tail)", d_se[:8], se[:8])
    assert lid is not None
    rm = op.rmeta.cpu().numpy()
    for (t, s), p in pos.items():
        assert rm[t * K + s] == p, ("rmeta", t, s, int(rm[t * K + s]), p)
    n += 2 * ntl * BM + ntl + len(pos)
    c = op.cuts.cpu().numpy().tolist()
    assert c[:4] == r["hdr"], ("cut header", c[:4], r["hdr"])
    ge = r["ge"]
    assert c[CUT_HDR : CUT_HDR + ge + 1] == r["cut"], ("cuts", [(i, a, b) for i, (a, b) in enumerate(zip(c[CUT_HDR : CUT_HDR + ge + 1], r["cut"])) if a != b][:4])
    dtw = [(c[cut_tw(g) + t] & ((1 << TW_SH) - 1), c[cut_tw(g) + t] >> TW_SH) for t in range(ntl)]
    assert dtw == [tuple(x) for x in r["tw"]], ("tile writers", [(i, a, b) for i, (a, b) in enumerate(zip(dtw, r["tw"])) if a != tuple(b)][:4])
    ZC.check_table(r["nme"], U, ge, r["cut"], r["tw"])
    n += 4 + ge + 1 + ntl
    r["n_words"] = n
    r["cnt"] = cnt
    return r
