"""This module defines the workloads of the experiments, which consist of layer shapes, synthetic
weights and routing generators.

    W = make_weights("toy", "mxfp4", seed=0)      # weights of one layer; keep them, they are large
    inp = make_inputs(64, "uniform", W, seed=0)   # x, topk_ids, topk_weights for 64 tokens
    y_ref = inp.reference()                       # fp64 [M, H]

Everything is drawn from seeded torch generators, except that `replay_routing` draws with a
seeded numpy generator. The weights are drawn on the device they live on, and x and the routing
are drawn on the CPU. The same seed, device type and torch build give the same tensors, and the
published output hashes are computed from exactly these. Another torch build or another device
type can give other values.

The kinds of routing (`routing=`) are:

    "uniform"   every token draws K distinct experts uniformly
    "zipf"      K distinct experts drawn with p_e proportional to 1 / (e + 1): expert 0 is the hottest
    "balanced"  every expert gets the same number of rows, K M / E, when E divides M: expert e
                takes the tokens (e M / E + i) mod M for i < K M / E. Otherwise token t takes the
                experts (t K + j) mod E for j < K.
    "replay:<kind>[:L<layer>]"   expert ids recorded from a model, read from a trace file
                (`replay_routing`); kind is prefill, cold, decode or gen

The token weights are a softmax over K normal draws in every kind, because the kernel's time
does not depend on them.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import torch
from torch import Tensor

from zmoe.mxfp4 import dequantize, quantize, shuffle_codes, shuffle_scales
from zmoe.reference import moe_ffn_reference

# name -> (E, K, H, I): experts, experts per token, hidden size, intermediate size
SHAPES = {
    "dsv3": (256, 8, 7168, 2048),  # DeepSeek-V3
    "dsv3_tp8": (256, 8, 7168, 256),  # one of eight tensor-parallel shards of it (I / 8)
    "qwen3": (128, 8, 4096, 1536),  # Qwen3-235B-A22B
    "qwen3_30b": (128, 8, 2048, 768),  # Qwen3-30B-A3B, the model the routing trace comes from
    "toy": (16, 4, 256, 256),  # small enough for tests on a CPU
    "kimik2": (384, 8, 7168, 2048),  # Kimi-K2
    "gptoss120": (128, 4, 3072, 2944),  # gpt-oss-120b is 2880 by 2880: H padded to 3072, I to a multiple of 128
    "gptoss120p": (128, 4, 3072, 3072),  # the same with I padded to 3072 as well
}

TRACE_ENV = "ZMOE_ROUTING_TRACE"


@dataclass
class Weights:
    """The weights of one layer. `gate_up` is [E, 2I, H] (per expert, I gate rows and then I up
    rows) and `down` is [E, H, I], both bf16. With MXFP4 they hold the quantized values, and the
    four `*_codes` / `*_scales` tensors hold the codes in the logical layout of `zmoe.mxfp4`.

    `shared=True` adds one expert that every token routes to with weight 1. It has id E - 1 and
    takes the last of the K slots, so E and K are one larger than in `SHAPES`.
    """

    shape: str
    E: int
    K: int
    H: int
    I: int  # noqa: E741
    weight_format: str
    shared: bool
    seed: int
    gate_up: Tensor
    down: Tensor
    gate_up_codes: Tensor | None = None
    gate_up_scales: Tensor | None = None
    down_codes: Tensor | None = None
    down_scales: Tensor | None = None

    @property
    def gate(self) -> Tensor:
        return self.gate_up[:, : self.I, :]

    @property
    def up(self) -> Tensor:
        return self.gate_up[:, self.I :, :]

    @property
    def E_routed(self) -> int:
        return self.E - (1 if self.shared else 0)

    @property
    def bytes_per_weight(self) -> float:
        """2 for bf16, 0.53125 for MXFP4 (4 bits and 1 / 32 of a scale byte)."""
        return 2.0 if self.weight_format == "bf16" else 0.53125

    def packed(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """(w1, s1, w2, s2), the MXFP4 codes and scales in the byte order the kernel reads. They
        are copies, which take 6 GB more for the DeepSeek-V3 shape."""
        if self.weight_format != "mxfp4":
            raise ValueError("packed() needs weights made with weight_format='mxfp4'")
        return (
            shuffle_codes(self.gate_up_codes),
            shuffle_scales(self.gate_up_scales),
            shuffle_codes(self.down_codes),
            shuffle_scales(self.down_scales),
        )


def make_weights(
    shape: str = "dsv3",
    weight_format: str = "bf16",
    shared: bool = False,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> Weights:
    """Draw normal weights, scaled by 1 / sqrt(fan-in), for a layer of `SHAPES[shape]`.

    Expert e depends on (seed, e, H, I, weight_format) alone, so an expert is the same with and
    without the shared one. `device=None` is the GPU when torch sees one and the CPU otherwise.
    The DeepSeek-V3 shape takes 22.5 GB as bf16, and MXFP4 adds 6 GB of codes and scales.
    """
    if weight_format not in ("bf16", "mxfp4"):
        raise ValueError(f"weight_format must be 'bf16' or 'mxfp4'; got {weight_format!r}")
    E, K, H, I = SHAPES[shape]  # noqa: E741
    if shared:
        E, K = E + 1, K + 1
    dev = torch.device(device if device is not None else "cuda" if torch.cuda.is_available() else "cpu")
    gate_up = torch.empty(E, 2 * I, H, dtype=torch.bfloat16, device=dev)
    down = torch.empty(E, H, I, dtype=torch.bfloat16, device=dev)
    q = weight_format == "mxfp4"
    gate_up_codes = torch.empty(E * 2 * I, H // 2, dtype=torch.uint8, device=dev) if q else None
    gate_up_scales = torch.empty(E * 2 * I, H // 32, dtype=torch.uint8, device=dev) if q else None
    down_codes = torch.empty(E * H, I // 2, dtype=torch.uint8, device=dev) if q else None
    down_scales = torch.empty(E * H, I // 32, dtype=torch.uint8, device=dev) if q else None
    g = torch.Generator(device=dev)
    for e in range(E):
        g.manual_seed(int(seed) * 1000003 + e)
        w1 = torch.randn(2 * I, H, generator=g, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(H))
        w2 = torch.randn(H, I, generator=g, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(I))
        if q:
            r1, r2 = slice(e * 2 * I, (e + 1) * 2 * I), slice(e * H, (e + 1) * H)
            gate_up_codes[r1], gate_up_scales[r1] = quantize(w1)
            gate_up[e] = dequantize(gate_up_codes[r1], gate_up_scales[r1]).to(torch.bfloat16)
            down_codes[r2], down_scales[r2] = quantize(w2)
            down[e] = dequantize(down_codes[r2], down_scales[r2]).to(torch.bfloat16)
        else:
            gate_up[e] = w1.to(torch.bfloat16)
            down[e] = w2.to(torch.bfloat16)
    return Weights(shape, E, K, H, I, weight_format, shared, seed, gate_up, down,
                   gate_up_codes, gate_up_scales, down_codes, down_scales)  # fmt: skip


def make_routing(
    M: int,
    E_routed: int,
    K_routed: int,
    routing: str = "uniform",
    seed: int = 0,
    trace: str | None = None,
) -> tuple[Tensor, Tensor]:
    """(topk_ids [M, K] int64, topk_weights [M, K] fp32) on the CPU, for the routed experts.

    The kinds are listed in the module docstring. `trace` is the file a replay reads.
    """
    g = torch.Generator(device="cpu")
    kind = routing.split(":")[0]
    g.manual_seed(int(seed) * 7919 + 17 * M + {"uniform": 1, "zipf": 2, "balanced": 3}.get(kind, 4))
    E, K = E_routed, K_routed
    if routing.startswith("replay:"):
        parts = routing.split(":")
        layer = int(parts[2][1:]) if len(parts) > 2 else None
        ids = replay_routing(M, E, K, parts[1], layer, seed, trace)
    elif routing == "uniform":
        ids = torch.rand(M, E, generator=g).topk(K, dim=1).indices
    elif routing == "zipf":  # Gumbel top-k: K distinct experts in order of their Plackett-Luce draw
        logp = -torch.log(torch.arange(1, E + 1, dtype=torch.float64))
        u = torch.rand(M, E, generator=g, dtype=torch.float64).clamp_min(1e-300)
        ids = (logp[None, :] - torch.log(-torch.log(u))).topk(K, dim=1).indices
    elif routing == "balanced":
        if M % E == 0:
            s = M // E
            n = K * s
            e = torch.arange(E).repeat_interleave(n)
            t = (e * s + torch.arange(n).repeat(E)) % M
            order = torch.argsort(t, stable=True)
            ids = e[order].view(M, K)
        else:
            ids = (torch.arange(M)[:, None] * K + torch.arange(K)[None, :]) % E
    else:
        raise ValueError(f"unknown routing {routing!r}: uniform, zipf, balanced or replay:<kind>[:L<layer>]")
    w = torch.softmax(torch.randn(M, K, generator=g), dim=1).float()
    return ids.long(), w


# ------------------------------------------------------------------------- replay of recorded routing
_TRACES: dict = {}


def load_trace(path: str | None = None) -> dict:
    """Read a routing trace from the `.npz` file at `path`, or at the environment variable
    ZMOE_ROUTING_TRACE.

    The file holds these arrays:

        ids       [T, L, 8] uint8  the 8 experts of every token at L layers, most probable first
        role      [T]              1 user text, 2 tool result, 3 model output; tokens in session order
        cold_ids  [Tc, L, 8]       the start of one session
        gen_ids   [G, L, 8]        free-running generation
        layers    [L]              the layers that were recorded
        meta      a JSON string    E and K of the source model
    """
    path = path or os.environ.get(TRACE_ENV)
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            "replay routing reads recorded expert ids from a trace file, and "
            + (f"{path!r} does not exist" if path else "none was given")
            + f". Pass trace=PATH or set {TRACE_ENV}. docs/09-reproduce.md says where the trace of the "
            "experiments is and how to record one from a model."
        )
    if path not in _TRACES:
        import numpy as np

        z = np.load(path)
        d = {k: z[k] for k in ("ids", "role", "cold_ids", "gen_ids", "layers")}
        d["meta"] = json.loads(str(z["meta"]))
        d["new_idx"] = np.flatnonzero((d["role"] == 1) | (d["role"] == 2))
        d["dec_idx"] = np.flatnonzero(d["role"] == 3)
        _TRACES[path] = d
    return _TRACES[path]


def replay_layers(path: str | None = None) -> list[int]:
    """The layers a trace recorded."""
    return [int(v) for v in load_trace(path)["layers"]]


def replay_routing(
    M: int,
    E_routed: int,
    K_routed: int,
    kind: str = "prefill",
    layer: int | None = None,
    seed: int = 0,
    path: str | None = None,
) -> Tensor:
    """Expert ids [M, K_routed] int64 replayed from a trace and mapped onto E_routed experts.

    The kinds are:

        "prefill"  M consecutive new tokens (user text and tool results) in session order, from
                   a start that `seed` picks
        "cold"     M consecutive tokens from the start of a session
        "decode"   M tokens drawn from the positions of model output of all sessions, one per
                   concurrent stream
        "gen"      M tokens drawn from free-running generation

    `layer` is one of `replay_layers()`, by default the middle one.

    The trace has E_src experts and E_routed must be r E_src. Source expert e becomes one of
    r e .. r e + r - 1, drawn uniformly per (token, slot), so a token keeps K distinct experts
    and the load of a source expert splits evenly over its r children. With r above 1 this is
    the routing of the source model stretched over more experts and is not the routing of the
    larger model. K_routed below the trace's K keeps the most probable experts.
    """
    import numpy as np

    kinds = {"prefill": 0, "cold": 1, "decode": 2, "gen": 3}
    if kind not in kinds:
        raise ValueError(f"unknown replay kind {kind!r}: prefill, cold, decode or gen")
    tr = load_trace(path)
    E_src, K_src = tr["meta"]["E"], tr["meta"]["K"]
    if E_routed % E_src or K_routed > K_src:
        raise ValueError(f"replay needs E_routed = r * {E_src} and K <= {K_src}; got E {E_routed}, K {K_routed}")
    r = E_routed // E_src
    layers = replay_layers(path)
    li = len(layers) // 2 if layer is None else layers.index(int(layer))
    rng = np.random.default_rng([int(seed), M, li, kinds[kind]])
    if kind == "prefill":
        pool = tr["new_idx"]
        src = tr["ids"][pool[(int(rng.integers(0, len(pool))) + np.arange(M)) % len(pool)], li]
    elif kind == "cold":
        src = tr["cold_ids"][np.arange(M) % len(tr["cold_ids"]), li]
    elif kind == "decode":
        pool = tr["dec_idx"]
        src = tr["ids"][rng.choice(pool, M, replace=M > len(pool)), li]
    else:
        src = tr["gen_ids"][rng.choice(len(tr["gen_ids"]), M, replace=M > len(tr["gen_ids"])), li]
    ids = src[:, :K_routed].astype(np.int64) * r
    if r > 1:
        ids = ids + rng.integers(0, r, size=ids.shape)
    return torch.from_numpy(ids)


# ------------------------------------------------------------------------------------------- inputs
@dataclass
class MoEInputs:
    """One call, with x [M, H] bf16, topk_ids [M, K] int32 and topk_weights [M, K] fp32,
    all on the device of the weights `W`."""

    W: Weights
    M: int
    routing: str
    seed: int
    x: Tensor
    topk_ids: Tensor
    topk_weights: Tensor
    _ref: dict = field(default_factory=dict, repr=False)

    E = property(lambda self: self.W.E)
    K = property(lambda self: self.W.K)
    H = property(lambda self: self.W.H)
    I = property(lambda self: self.W.I)  # noqa: E741

    @property
    def counts(self) -> Tensor:
        """Rows per expert, [E] int64."""
        return torch.bincount(self.topk_ids.flatten().long(), minlength=self.E)

    @property
    def active(self) -> int:
        """Experts with at least one row."""
        return int((self.counts > 0).sum())

    def reference(self, round_h: bool = True) -> Tensor:
        """`moe_ffn_reference` of this call, fp64 [M, H], computed once per `round_h`."""
        if round_h not in self._ref:
            self._ref[round_h] = moe_ffn_reference(
                self.x, self.topk_ids, self.topk_weights, self.W.gate, self.W.up, self.W.down, round_h=round_h
            )
        return self._ref[round_h]


def make_inputs(
    M: int,
    routing: str = "uniform",
    weights: Weights | None = None,
    seed: int = 0,
    trace: str | None = None,
    **weights_kw,
) -> MoEInputs:
    """Draw one call of M tokens for `weights` (made with `make_weights(seed=seed, **weights_kw)`
    when none are given). x is normal and the routing is of the kind `routing`."""
    W = weights if weights is not None else make_weights(seed=seed, **weights_kw)
    dev = W.gate_up.device
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) * 104729 + M)
    x = torch.randn(M, W.H, generator=g).to(torch.bfloat16).to(dev)
    ids, w = make_routing(M, W.E_routed, W.K - (1 if W.shared else 0), routing, seed, trace)
    if W.shared:
        ids = torch.cat([ids, torch.full((M, 1), W.E - 1, dtype=torch.long)], dim=1)
        w = torch.cat([w, torch.ones(M, 1)], dim=1)
    return MoEInputs(W, M, routing, seed, x, ids.to(torch.int32).to(dev).contiguous(), w.to(dev).contiguous())
