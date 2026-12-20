"""This module defines ZMoeOp, the Z-MoE op that picks its own tile height.

A Z-MoE kernel is built for one tile height BM (rows of an expert a workgroup sweeps together).  No height is best for
every batch, because short tiles waste nothing at decode and tall ones keep the tiles of a prefill batch within the
grid.  ZMoeOp holds one ZMoe per height, all on the SAME weight tensors, and compiles a height when it is first used.
It picks the height per call, on the host, from what is known before anything runs:

    BM(M) = the smallest power of two >= 2 M K / max(E, CUS), clamped to [16, 128]      (bf16 weights: [16, 64])

With at least as many experts as CUs that is twice the mean number of rows per expert, so under near-uniform routing
every expert still fits in one tile.  With fewer experts it is twice the mean number of rows per workgroup, so the
tiles still fit a grid of one workgroup per CU.  Neither holds where the clamp limits the height.  The rule needs no
table and no search.  However, it cannot know the tile count of the actual routing (the best height is the smallest
whose tiles fit the grid).  We measured the regret against the best height per point on the first system.  On
DeepSeek-V3 it is 0.65 to 1.1 % on average, but 16 % at worst on single trace windows where the tiles exceed the grid
by a few.  That was the case at M 256 real routing with 260 tiles at BM 16 and at M 1024 with 269 at BM 64.  The rule
is NOT as good on other shapes (3.3 % on Qwen3-30B-A3B, 4.3 % on the DeepSeek-V3 TP8 shard).

Under an expert mask that enables at most half of the experts (an expert-parallel shard) another rule applies.  The
shard sees about k nl / E routes per token and has fewer tiles than workgroups, and every tile is K-split.  The best
height then follows the square root of the shard's expected rows (masked_tile_height below).  Unmasked calls are not
affected.
"""

from __future__ import annotations

from dataclasses import replace

from zmoe.kernel.zmoe import ZMoe, ZMoeConfig

SLAB_FLAGS = ("slab_q15",)  # half-precision pair-packed slab: off by default
PACK_LINE = 512  # an op with a packed slab: the calls of M H > PACK_LINE CUS run the packed build (M >= 19 on DeepSeek-V3)
# ZMoeOp(fast=True): the calls of M H > FAST_LINE CUS run the fast builds, the others the build of fast=False.  A constant
# of its own: M >= 27 on DeepSeek-V3 with 256 CUs (26 x 7168 / 256 = 728 <= 736 < 756 = 27 x 7168 / 256).  Held timing,
# by mean, real decode routing, fast / default: just above the packed slab's line (M 19 to 23) q15 buys nothing and read
# 0.1 to 0.4 % slow on system A; at M 24 to 26 the fast build still read 1.0002 to 1.0017 on system A in 8 of 10 readings
# (M 25 beyond the run's resolution on one set of draws, twice) and 0.9988 to 0.9998 on system B; from M 27 no reading
# is above 1 on either system.
FAST_LINE = 736
# ZMoeOp(fast=True) and the channel exponents (ZMoeConfig.slab_cs, part of the preset).  The op picks its builds and its
# line BY THE WEIGHTS, from the word of the header of the channel tables (zmoe.cs_tables), which it makes at its first
# call above FAST_LINE:
#   word 0  weights of one scale (every exponent 0): the builds WITHOUT the exponents (the preset with slab_cs off),
#           from FAST_LINE on.  The build with the exponents would give the same bits; next to the pass-aligned cut
#           (the 16-row build) its reducers cost 0.8 to 1.0 % at M 27 to 36 decode on such weights (measured; without
#           the cut: 1.0003 to 1.0013), so the op does not run it.
#   bit 1   the LAYER has exponents (the pattern of DeepSeek-V3's last layer): the builds with the exponents, from
#           FAST_LINE_CS on: M H > 1132 CUS, M >= 41 on DeepSeek-V3 (40 x 28 = 1120 <= 1132 < 1148); below it the build
#           of fast=False (the default op's kernel and bits).  Held timing, by mean, real decode routing, fast with the
#           layer's copy of the reducers forced (slab_cs=2) / default, two sets of draws, system B | system A:
#           M 27 1.0097 | 1.0108, M 30 1.0029; 1.0046 | 1.0032; 1.0060,
#           M 32 0.9969; 0.9979 | 0.9974; 0.9977 (the shares end on token rows there), M 33 1.0048 | 1.0052, M 34 1.0034 |
#           1.0041, M 36 0.9968; 1.0000 | 0.9991; 1.0026, M 38 0.9977 | 0.9969, M 40 0.9979; 0.9986 | 1.0002; 0.9999;
#           from M 41 no reading is above 1 on either system (M 41 0.9919 | 0.9918, M 42 0.9983 | 0.9995, M 44 0.979;
#           0.990 | 0.979; 0.991, M 64 0.962 | 0.964).  What the line gives up: M 38 to 40, 0.0 to 0.3 %.
#   bit 0   an expert has factors of its OWN (the reducers' per-route copy): the builds with the exponents, from
#           FAST_LINE_OWN on: M H > 1188 CUS, M >= 43 (42 x 28 = 1176 <= 1188 < 1204).  The same runs, slab_cs=3 /
#           default: M 36 1.0014; 1.0055 | 1.0051; 1.0087, M 40 1.0023; 1.0041 | 1.0058; 1.0057, M 41 0.9973 | 0.9969,
#           M 42 1.0063 | 1.0051; from M 43 no reading above 1 (M 43 0.9863 | 0.9854, M 44 0.983; 0.994 | 0.984; 0.997,
#           M 48 0.994 | 0.996, M 64 0.963 | 0.965).
# slab_cs NAMED next to the flag (True, or the measurement values 2 / 3) is the caller's: the builds with the exponents
# from FAST_LINE on, whatever the weights say (that is how the two lines were measured).  Both lines were measured on
# REAL DECODE routing: at UNIFORM routing the builds they select are slower than the default from the line to M 60 on
# both systems (the layer's copy 1.0006 to 1.0050 at M 41 to 60, the per-route copy 1.0037 to 1.0071 at M 43 to 60;
# level at M 64; balanced M 48 0.999 to 1.005); weights of one scale are not affected (the op runs the builds without
# the exponents there).
FAST_LINE_CS = 1132
FAST_LINE_OWN = 1188


def tile_height(M, K, E, top=128, cus=256):
    """Smallest power of two >= 2 M K / max(E, cus) in [16, top]."""
    bm, d = 16, max(E, cus)
    while bm < top and bm * d < 2 * M * K:
        bm *= 2
    return bm


def routes_here(K, E, nl, tokens="routed"):
    """Expected routes of a token that land on a shard holding nl of the E experts, under uniform routing.
    With tokens = "routed" the call carries only the tokens with at least one route here (what an
    expert-parallel dispatcher sends a shard), and the result is K nl / E over the probability that a token
    has one, 1 - C(E - nl, K) / C(E, K).  With "all" every token of the batch is passed with the mask, and the
    result is K nl / E."""
    if nl <= 0:
        return 0.0
    if nl >= E:
        return float(K)
    if tokens == "all":
        return K * nl / E
    p = 1.0
    for i in range(K):
        p *= max(0, E - nl - i) / (E - i)
    return K * nl / E / (1.0 - p)


def masked_tile_height(M, K, E, nl, top=128, tokens="routed"):
    """Tile height of a call under an expert mask with nl of E experts enabled.  It is the smallest power of two BM
    in [16, top] with BM^2 >= rows / 4, where rows = M routes_here(K, E, nl) are the expected rows of the shard.

    tile_height() is not used here because a shard has fewer tiles than workgroups, so every tile is cut into K-split
    pieces and each piece writes its own fp32 partial of the tile's BM rows.  The weights streamed fall with the tile
    count (about rows / BM) and the partials grow with BM per piece (CUS pieces whatever the tile count), so the best
    height grows like the square root of the shard's TOTAL rows, whatever the number of experts they are spread over.
    The 4 is ONE fitted constant.  It was fitted on DeepSeek-V3 MXFP4 on MI355X with 2 / 4 / 8 / 16 shards and
    M 16 .. 8192 real routing.  On the held-out cases (3 / 6 shards, other windows and token counts, Qwen3
    I 1536 / 768, Kimi-K2) the rule is within 1.4 % of the best height on average and 17 % at worst.  ZMoeOp uses it
    for masks of at most half of the experts.  It is not validated on bf16 weights."""
    rows = M * routes_here(K, E, nl, tokens)
    bm = 16
    while bm < top and 4 * bm * bm < rows:
        bm *= 2
    return bm


class ZMoeOp:
    """The op that a caller uses as y = op(x, topk_ids, topk_w), for any number of tokens M.

    x is [M, H] bf16, topk_ids and topk_w are [M, K], and y is [M, H] bf16.  The weights are given at construction
    as Wg, Wu [E, I, H] and W2 [E, H, I] in bf16, or as packed = (w1, s1, w2, s2) with w_dtype="fp4", which are the
    four uint8 tensors of MXFP4 weights that FlyDSL's moe_2stage_a16wmix takes, read in place (see ZMoe).  Other
    keywords are ZMoeConfig fields.

    Per call the op does the following:
      1. It picks the tile height from M (tile_height; masked_tile_height when an expert_mask enables at most half
         of the experts; mask_tokens says whether such a call carries "routed" tokens only, the default, or "all").
      2. It makes the build of that height at its first use (one ZMoe per height, all on the same weight tensors).
         The kernels of a build compile at its first call.
      3. It checks the status word of the launch.  check=True (default) synchronizes and checks every call; "next"
         returns after the launch and reads the status at the start of the next call on this op, or in finish();
         False reads nothing until finish().
      4. It repairs what it can.  A call whose flag wait met its 2 s deadline (another waiting kernel on the GPU) is
         launched again.  A token that names an expert twice is handled.  Where the plan cannot give every route
         its own row, the call is computed again with the duplicates' weights added up.  Otherwise the op raises.
         It never returns a partly written y.

    fast=True (off by default, MXFP4 weights only) is a faster variant of the same kernel.  It uses q15 partial
    outputs, the pass-aligned cut (16-row build), lock-step row pieces (64-row build), and channel exponents where
    the weights need them.  On DeepSeek-V3 it runs from M 27 (M 41 on a layer with channel exponents, M 43 with
    per-expert factors), and smaller calls run the default build.  The output is deterministic, but its last bits
    differ from the default's.  The correctness matrix passes on weights of one scale per slab slot.  On a layer
    like DeepSeek-V3's last it does not claim the default's tolerance (369 of 370 calls passed), and real weights
    with real inputs were not run.

    share_n=N builds for a GPU that up to N Z-MoE launches use at once, whereas the default build assumes that no
    other waiting kernel is on the device.  alloc is a callable nbytes -> contiguous uint8 tensor.  Each build then
    keeps all its work buffers in one arena obtained from it, and the caller decides where that arena lies.

    The measurements behind these rules are in docs/03-the-kernel.md and docs/06-experiments.md.
    """

    def __init__(self, H, I, E, K, w_dtype="bf16", Wg=None, Wu=None, W2=None, packed=None, check=True, alloc=None, mask_tokens="routed", **cfg_kw):  # noqa: E741
        assert mask_tokens in ("routed", "all"), mask_tokens
        self.mask_tokens = mask_tokens
        self._nl = (None, None, None)  # (key of the last mask tensor, its enabled count, the tensor)
        self.kw = dict(H=H, I=I, E=E, K=K, w_dtype=w_dtype, **cfg_kw)
        self.alloc = alloc  # see ZMoe: nbytes -> uint8 arena for the work buffers of a build (None: torch allocations)
        self.top = 128 if w_dtype == "fp4" else 64
        self.check = check
        self._w = dict(Wg=Wg, Wu=Wu, W2=W2, packed=packed)
        self._ops = {}  # tile height -> ZMoe; (tile height, "fp32") -> its fp32-slab build when a packed slab (or fast) is switched on
        self.packed_slab = any(cfg_kw.get(f) for f in SLAB_FLAGS)
        self.fast = bool(cfg_kw.get("fast"))  # ZMoeConfig.fast: every build resolves the preset for its own tile height
        self.twin = self.packed_slab or self.fast  # the calls that are not packs(M) run a second, plain build of their height
        self.line = FAST_LINE if self.fast else PACK_LINE  # packs(M): M H > line CUS (a fast op with the preset's channel exponents: _cs_word)
        self._has_w = packed is not None or W2 is not None  # (an op without weights makes no build: the no-launch tests)
        self._csf = {}  # fast: tile height -> the build of the op's keywords has the exponents BY THE PRESET (_cs_follows)
        self._cst = None  # ... the build that holds the op's channel tables: the first q15 build with the exponents it made (_cs_learn)
        self._csw = None  # ... the word of their header that the builds and `line` were chosen for (None: no table yet: FAST_LINE)
        self._csv = None  # ... the version counters of the packed (w2, s2) that word is of (None: nothing to follow)
        self._m0 = FAST_LINE * cfg_kw.get("CUS", 256) // H + 1  # ... the first M above FAST_LINE: the calls from there on depend on the word
        self._same = {}  # fast: tile height -> the preset changes nothing in that build (_plain)
        self._first = None
        self._bm = {}  # M -> key in _ops of the build its calls run (the closed forms, remembered)
        self._last = None  # the build of the last call

    def tile_height(self, M, nl=None):
        """nl: enabled experts of the call's expert mask (None: an unmasked call).  The shard rule
        (masked_tile_height) applies when the mask enables at most half of the experts (expert-parallel over two or
        more shards), and a mask that keeps more than half is treated as an unmasked call.  The switch at one half
        is NOT validated.  One measurement, on power-of-two M, found the unmasked rule as good or better at
        192 / 224 / 255 of 256 enabled experts.  A second, on M 200 to 3000, found the shard rule better at 192
        (1.6 % mean regret against 8.8 %) and the two about equal at 224.  We left this question open."""
        if nl is not None and 2 * nl <= self.kw["E"]:
            return masked_tile_height(M, self.kw["K"], self.kw["E"], nl, self.top, self.mask_tokens)
        K, E, cus = self.kw["K"], self.kw["E"], self.kw.get("CUS", 256)
        return tile_height(M, K, E, self.top, cus)

    def enabled(self, mask):
        """Enabled experts of an expert mask (None without one).  The mask is read once per mask tensor version,
        like the op's expert map (ZMoe._expert_map), so a deployment's fixed mask costs nothing per call."""
        if mask is None:
            return None
        key = (mask.data_ptr(), mask._version)
        if self._nl[0] != key:
            assert mask.numel() == self.kw["E"], f"expert_mask has {mask.numel()} entries, E = {self.kw['E']}"
            self._nl = (key, int((mask != 0).sum().item()), mask)  # holding the mask keeps the key unique
        return self._nl[1]

    def packs(self, M):
        """Whether a call of M tokens uses the half-precision slab when it is switched on.  It does only where the
        reducers stream, at M H > 512 CUS (PACK_LINE), i.e. where a reducer's share of a token row is more than 128
        output quads (its batched path).  Below that (decode, M <= 18 on DeepSeek-V3) the slab is a few hundred KiB
        and nothing is saved, and the wider reducer code was measured to cost 1 to 4 microseconds, so those calls run
        the fp32-slab build, bit for bit the default op.
        With fast=True the line between the calls of the fast builds and those of the build of fast=False is
        fast's own, M H > 736 CUS (FAST_LINE), whatever else is named next to the flag.  On DeepSeek-V3 that
        is M >= 27, and M <= 26 run the default op's kernel and bits.  On weights whose channel tables have
        exponents the line is higher (FAST_LINE_CS / FAST_LINE_OWN by the header's word, see _cs_word), and
        `line` holds the one in force."""
        return self.twin and M * self.kw["H"] > self.line * self.kw.get("CUS", 256)

    def _key(self, M, bm):
        """Key in _ops of the build a call of M tokens runs at tile height bm.  The key bm stands for the build
        of the op's keywords and (bm, "fp32") for its plain twin, which is for the calls that are not packs(M)
        and, in a fast op, for every call of a height in whose build the preset changes nothing (bf16 weights).
        In that case one build serves both.
        In a fast op whose builds have the channel exponents by the preset, the first call above FAST_LINE makes
        the tables (_cs_learn), and the builds and the line are then those of their header's word (_cs_word)."""
        if not self.twin:
            return bm
        if self.fast and self._plain(bm):
            return (bm, "fp32")
        if self._csw is None and self.fast and self._has_w and self.packs(M) and self._cs_follows(bm):
            self._cs_learn(bm)
        return bm if self.packs(M) else (bm, "fp32")

    def _cs_follows(self, bm):
        """In a fast op, whether the builds and the line of tile height bm follow the channel tables.  They do
        where the PRESET gave that build the exponents (ZMoeConfig._fast_fields, wherever it has the q15
        format).  They do NOT where the caller named slab_cs next to the flag (True, or the measurement values
        2 / 3).  Then every call above FAST_LINE runs the build with the exponents (with 2 / 3: its forced
        copy), whatever the header says."""
        f = self._csf.get(bm)
        if f is None:
            f = self._csf[bm] = self.fast and "slab_cs" not in self.kw and bool(ZMoeConfig(BM=bm, **self.kw).CS)
        return f

    def _cs_learn(self, bm):
        """In a fast op with the preset's exponents and no table yet, the q15 build WITH the exponents of tile
        height bm is created (not launched).  Creating it makes the channel tables from the packed W2
        (ZMoe._cs_sync, one exponent per (expert, output channel) from the row norms), which every later build
        of the op shares.  It stays the tables' holder, but it is one of the op's builds only where the weights
        have exponents (_cs_word)."""
        cfg = ZMoeConfig(BM=bm, **self.kw)
        b = ZMoe(cfg, share=self._first, alloc=self.alloc) if self._first is not None else ZMoe(cfg, alloc=self.alloc, **self._w)
        if self._first is None:
            self._first, self._w = b, None
        self._cst = b
        self._cs_word()

    def _cs_word(self):
        """In a fast op with the preset's exponents, sets the builds and `line` by the word of the tables' header
        AS IT IS NOW.  With the word 0 (weights of one scale) the builds are those WITHOUT the exponents (the preset
        with slab_cs off, same bits as with them) and the line is FAST_LINE.  With bit 1 alone (the LAYER has
        exponents) they are the builds with the exponents (their reducers run the copy that multiplies the sums by the
        layer's factors) and the line is FAST_LINE_CS.  With bit 0 (an expert has factors of its OWN) they are the same
        builds (the per-route copy) and the line is FAST_LINE_OWN.  Between FAST_LINE and the line in force a call runs
        the build of fast=False, which is the default op's kernel and bits.  When the word changes (the caller wrote
        other weights into the packed tensors, which __call__ finds by comparing their version counters, or cs_remake()
        was called), the builds of the other kind are dropped and made again on demand."""
        t = self._cst
        w = t._csh["word"]
        self._csv = t._csv
        if w != self._csw:
            self._csw = w
            self.line = FAST_LINE_OWN if w & 1 else FAST_LINE_CS if w & 2 else FAST_LINE
            self._bm.clear()
            for k in [k for k, o in self._ops.items() if type(k) is int and self._cs_follows(k) and bool(o.cfg.CS) != (w != 0)]:
                o = self._ops.pop(k)
                if o._pending:
                    o.finish()  # (unchecked launches of a build that is dropped: checked first)
            if w != 0:
                self._ops.setdefault(t.cfg.BM, t)  # the holder is the build of its tile height

    def _plain(self, bm):
        """In a fast op, whether the build of tile height bm is the one of fast=False (the preset
        switches nothing on there)."""
        same = self._same.get(bm)
        if same is None:
            same = self._same[bm] = replace(ZMoeConfig(BM=bm, **self.kw), fast=False) == self._plain_cfg(bm)
        return same

    def _plain_cfg(self, bm):
        """In a fast op, the configuration of the plain twin of tile height bm, which is the op's keywords
        without the preset (fast=False) and without a packed slab.  With no other field named it is the
        default build of that height."""
        return ZMoeConfig(BM=bm, **dict(self.kw, fast=False, **{f: False for f in SLAB_FLAGS}))

    def build_for(self, M, nl=None):
        """The build a call of M tokens runs (nl: enabled experts of its mask)."""
        bm = self.tile_height(M, nl)
        return self.build(bm, fp32=type(self._key(M, bm)) is tuple)

    def build(self, bm, fp32=False):
        """The ZMoe of tile height bm.  It is created on first use, and its kernels compile at its first call.
        fp32 (only with a packed slab or fast switched on) selects the plain twin of that height, which has fp32
        partials and, in a fast op, no preset (_plain_cfg).  A fast op also has only that build where the preset
        changes nothing."""
        key = (bm, "fp32") if self.twin and (fp32 or (self.fast and self._plain(bm))) else bm
        op = self._ops.get(key)
        if op is None:
            if key != bm and self.fast:
                cfg = self._plain_cfg(bm)
            else:
                if self._csw is None and self.fast and self._has_w and self._cs_follows(bm):
                    self._cs_learn(bm)  # (a build asked for by height before any call: the tables first)
                    op = self._ops.get(key)
                    if op is not None:
                        return op
                cfg = ZMoeConfig(BM=bm, **self.kw)
                if key != bm:
                    cfg = replace(cfg, **{f: False for f in SLAB_FLAGS})
                elif self._csw == 0 and self._cs_follows(bm):
                    cfg = replace(cfg, slab_cs=False)  # weights of one scale: the q15 build without the exponents
            bm = key
            op = self._ops[bm] = ZMoe(cfg, share=self._first, alloc=self.alloc) if self._first is not None else ZMoe(cfg, alloc=self.alloc, **self._w)
            if self._first is None:
                self._first, self._w = op, None  # the preshuffled weights live in the first build; the others share them
        return op

    def __call__(self, x, topk_ids, topk_w, g=None, y=None, expert_mask=None, check=None, direct=None, bm=None):
        M = x.shape[0]
        if self._csv is not None and M >= self._m0:
            # fast with the preset's exponents: a call above FAST_LINE depends on the tables' header; the caller may have
            # written other weights into the packed tensors (their version counters: two attribute reads)
            t = self._cst
            if t.w2._version != self._csv[0] or t.s2._version != self._csv[1]:
                t._cs_sync()
                self._cs_word()
        if bm is None:
            nl = None if expert_mask is None else self.enabled(expert_mask)
            mk = M if nl is None else (M, nl)
            key = self._bm.get(mk)
            if key is None:
                bm = self.tile_height(M, nl)
                key = self._bm[mk] = self._key(M, bm)
        else:
            key = self._key(M, bm)
        op = self._ops.get(key)
        if op is None:
            op = self.build(key[0], fp32=True) if type(key) is tuple else self.build(key)
        last = self._last
        if last is not op:
            if last is not None and last._pending:
                last.finish()  # unchecked launches of another build: checked before this one runs
            self._last = op
        return op(x, topk_ids, topk_w, g, y, expert_mask, self.check if check is None else check, direct)

    def cs_remake(self):
        """With slab_cs, makes the exponents, the tables and the op's copy of the W2 scales again, from the packed W2
        as it is NOW (ZMoe._cs_sync).  The op follows the packed w2 / s2 it was given.  Every launch compares their
        version counters, and after an in-place torch operation on them (or on a view of them) it makes the exponents,
        the tables and the copy again in front of that launch.  A write that torch does not count is NOT seen, and the
        output is then WRONG where the default's follows the tensors.  This applies to a write through `.data`, numpy,
        DLPack or another library's handle on the memory, or by a device kernel.  Tensors made in inference mode have
        no counter at all.  Call cs_remake() after such a write.  Returns the number of builds that follow."""
        n = 0
        for op in ([self._cst] if self._cst is not None else []) + [o for o in self._ops.values() if o.cfg.CS and o is not self._cst]:
            op._cs_sync(force=n == 0)  # made once: the builds share the tables
            n += 1
        if self._cst is not None:  # a fast op with the preset's exponents: its builds and its line follow the new header
            self._cs_word()
        return n

    def finish(self):
        for op in self._ops.values():
            if op._pending:
                op.finish()

    def status(self):
        return max((op.status() for op in self._ops.values() if op.flags is not None), default=0)

    @property
    def retries(self):
        return sum(op.retries for op in self._ops.values())

    @property
    def fallbacks(self):
        return sum(op.fallbacks for op in self._ops.values())

    @property
    def wide_fallbacks(self):
        return sum(op.wide_fallbacks for op in self._ops.values())

    @property
    def dedups(self):
        return sum(op.dedups for op in self._ops.values())

    @property
    def plan_ones(self):  # plan_one: plans made in one launch
        return sum(op.plan_ones for op in self._ops.values())

    @property
    def plan_fallbacks(self):  # ... that did not complete and were made again by the sorter's kernels
        return sum(op.plan_fallbacks for op in self._ops.values())

    def buffer_bytes(self):
        """Bytes of the per-build work buffers (slab plane, h scratch, plan, flags) allocated so far, by tile height.
        The weights are counted once under "weights"."""
        out = {}
        for bm, op in self._ops.items():
            if op._cap is not None:  # (key (bm, "fp32"): the fp32-slab build of that height next to a packed one)
                ts = (op.sorted_ids, op.sorted_w, op.sorted_e, op.num_valid, op.cuts, op.rmeta, op.ws, op.hs, op.flags, op.ps, op.sorter_sink) + ((op.pc,) if op.pc is not None else ())
                out[bm] = sum(t.numel() * t.element_size() for t in ts) - op.num_valid.numel() * 4  # cuts and num_valid share one buffer
        f = self._first
        if f is not None:
            out["weights"] = sum(t.numel() * t.element_size() for t in (f.w1, f.s1, f.w2, f.s2) if t is not None)
            if "buf" in f._csh:  # slab_cs: the tables of channel factors and, if an exponent is not zero, the folded copy of the W2 scales
                out["cs"] = f._csh["buf"].numel() + (f._csh["fold"].numel() if f._csh["fold"] is not None else 0)
        return out
