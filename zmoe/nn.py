"""This module defines MoEFFN, the MoE feed-forward layer as a torch module.

    layer = MoEFFN.from_weights(gate, up, down, top_k=8)
    y = layer(x, topk_ids, topk_weights)

On an MI355X with FlyDSL a call runs the Z-MoE kernel. A call of up to 256 tokens is one launch,
and a larger call is normally a plan launch and the compute launch. This applies to layers with
at most 256 experts and at most 8 experts per token that are built with the default `share_n`.
On any other machine a call computes the fp64 reference of `zmoe.reference` and rounds it to
bf16. This is the output that the kernel is checked against, and it is computed at the speed of
a loop over the experts.

The kernel is built per tile height, and the first call that needs a height compiles its build.
Before that build is launched, the guard of `zmoe.kernel.checks` reads its instruction listing,
which takes one more compile. On system B on day 9 the first call of a small layer (H 256, I 256)
took 6.5 s with bf16 weights and 11.6 s with MXFP4 weights. The first call at 4,096 tokens of
DeepSeek-V3's shape took 53 to 62 s there. Later calls of that height run the compiled build.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import torch
from torch import Tensor

from zmoe import backend as _backend
from zmoe.mxfp4 import pack_mxfp4, unpack_mxfp4
from zmoe.reference import moe_ffn_reference

_CONFIG_RESERVED = ("H", "I", "E", "K", "BM", "w_dtype", "fast", "share_n")


class MoEFFN(torch.nn.Module):
    """The fused MoE feed-forward layer, for inference.

        y_t = sum_e g_te * W2_e (silu(Wg_e x_t) * (Wu_e x_t))

    Token t has `top_k` routes, which are the experts `topk_ids[t]` with the weights
    g = `topk_weights[t]`. Wg_e and Wu_e are the gate and up projections of expert e, [I, H], and
    W2_e is its down projection, [H, I]. The activation is SiLU, the only one the kernel has.

    `hidden_size` and `intermediate_size` must be multiples of 64 (of 128 with MXFP4 weights),
    `top_k` must be 1 to 127, and the gate and up weights of one expert must stay below 2 GiB.

    weight_format: "bf16" or "mxfp4". With bf16 the module holds `gate`, `up` [E, I, H] and
    `down` [E, H, I] as buffers. The kernel works on a copy of them in its own load order, so
    the weights are in memory twice (2 x 22.5 GB for DeepSeek-V3) until `release_weights()` is
    called. With MXFP4 the module holds the four packed tensors of `zmoe.pack_mxfp4` as buffers
    `w1`, `s1`, `w2`, `s2`, and the kernel reads them in place.

    fast: True selects the faster variant of the kernel. It applies to MXFP4 weights and changes
    nothing with bf16 weights. Partial outputs are stored in 16 bits in place of 32, so the last
    bits of y differ from the default's, but two equal calls still return equal bits. The variant
    keeps the tolerance where the output channels of a layer are of one scale and does not claim
    it on a layer like DeepSeek-V3's last one (docs/03-the-kernel.md).

    backend: "auto" runs the kernel where `zmoe.kernel_available()` allows it and the reference
    elsewhere, with one warning that names the reason. "kernel" raises an error with that reason
    instead, and "reference" never imports FlyDSL.

    check: True synchronizes and checks every call. With "next" a call returns after the launch
    and is checked at the next call. False leaves every check to `finish()`.

    share_n: the number of Z-MoE launches that can be on the GPU at once, 1 to 16. Two processes
    that run this layer on one GPU need 2. With the default, two launches that meet wait for each
    other until a deadline of 2 s and are launched again.

    alloc: a callable nbytes -> uint8 tensor on the GPU. The kernel then keeps all its work
    buffers in one arena obtained from it, so the caller decides where they lie.

    config: fields of the kernel's `ZMoeConfig`, passed on as they are. They select variants and
    debug builds of the kernel and are not a stable interface.

    A module made by this constructor holds zeros, and `load_state_dict` fills it. `from_weights`
    and `from_packed_mxfp4` take tensors that exist.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        *,
        weight_format: str = "bf16",
        fast: bool = False,
        backend: str = "auto",
        check: bool | str = True,
        share_n: int = 1,
        alloc: Callable[[int], Tensor] | None = None,
        config: dict | None = None,
        _weights: tuple[Tensor, ...] | None = None,
    ) -> None:
        super().__init__()
        H, I, E = hidden_size, intermediate_size, num_experts  # noqa: E741
        _check_layer(H, I, E, top_k, weight_format)
        if backend not in ("auto", "kernel", "reference"):
            raise ValueError(f"backend must be 'auto', 'kernel' or 'reference'; got {backend!r}")
        if check not in (True, False, "next"):
            raise ValueError(f"check must be True, False or 'next'; got {check!r}")
        if not 1 <= share_n <= 16:
            raise ValueError(f"share_n must be between 1 and 16; got {share_n}")
        reserved = [k for k in (config or {}) if k in _CONFIG_RESERVED]
        if reserved:
            raise ValueError(f"config cannot set {reserved}: the module's own arguments decide them")
        self.hidden_size, self.intermediate_size, self.num_experts, self.top_k = H, I, E, top_k
        self.weight_format, self.fast, self.check, self.share_n = weight_format, bool(fast), check, share_n
        self.alloc, self.config = alloc, dict(config or {})
        if weight_format == "bf16":
            self._names = ("gate", "up", "down")
            shapes, dtype = ((E, I, H), (E, I, H), (E, H, I)), torch.bfloat16
        else:
            self._names = ("w1", "s1", "w2", "s2")
            shapes, dtype = _packed_shapes(H, I, E), torch.uint8
        for i, name in enumerate(self._names):  # inference only: buffers, not parameters
            self.register_buffer(name, torch.zeros(shapes[i], dtype=dtype) if _weights is None else _weights[i])
        self._requested = backend
        self._resolved: str | None = None
        self._key: list | None = None  # (address, version) of every weight buffer the state below was made for
        self._op = None  # the kernel's op, built at the first call that runs on the kernel
        self._unpacked: tuple[Tensor, Tensor, Tensor] | None = None  # MXFP4 weights as bf16, for the reference
        self._device: torch.device | None = None
        self._warned = False  # the fallback to the reference was announced

    @classmethod
    def from_weights(cls, gate: Tensor, up: Tensor, down: Tensor, *, top_k: int, **kwargs) -> "MoEFFN":
        """Make the layer from gate, up [E, I, H] and down [E, H, I], whose shapes give the sizes.

        Contiguous bf16 tensors are used as they are, without a copy, and a tensor of another
        dtype is cast, which copies it. With `weight_format="mxfp4"` the weights are quantized by
        `zmoe.pack_mxfp4` and the layer computes with the quantized values.
        """
        if gate.dim() != 3 or up.shape != gate.shape or down.shape != (gate.shape[0], gate.shape[2], gate.shape[1]):
            raise ValueError(
                f"gate and up must be [E, I, H] and down [E, H, I]; got {tuple(gate.shape)}, "
                f"{tuple(up.shape)} and {tuple(down.shape)}"
            )
        E, I, H = gate.shape  # noqa: E741
        weights = tuple(w.detach() for w in (gate, up, down))  # a parameter comes in as a plain tensor
        if kwargs.get("weight_format", "bf16") == "mxfp4":
            weights = pack_mxfp4(*weights)
        else:  # the kernel reads the rows of one expert as one block of memory
            weights = tuple(w.to(torch.bfloat16) if w[0].is_contiguous() else w.to(torch.bfloat16).contiguous()
                            for w in weights)  # fmt: skip
        return cls(H, I, E, top_k, _weights=weights, **kwargs)

    @classmethod
    def from_packed_mxfp4(
        cls,
        w1: Tensor,
        s1: Tensor,
        w2: Tensor,
        s2: Tensor,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        **kwargs,
    ) -> "MoEFFN":
        """Make the layer from packed MXFP4 weights, which are used in place. They are the
        four uint8 tensors that `zmoe.pack_mxfp4` returns and that FlyDSL's
        `moe_2stage_a16wmix` takes."""
        H, I, E = hidden_size, intermediate_size, num_experts  # noqa: E741
        _check_layer(H, I, E, top_k, "mxfp4")
        need = {"w1": E * I * H, "s1": E * 2 * I * _pad(H // 32, 8),
                "w2": E * H * I // 2, "s2": E * H * _pad(I // 32, 8)}  # fmt: skip
        for name, t in zip(need, (w1, s1, w2, s2)):
            if t.dtype != torch.uint8 or not t.is_contiguous():
                raise ValueError(f"{name} must be a contiguous uint8 tensor; got {t.dtype}")
            if t.numel() < need[name] or (name[0] == "w" and t.numel() != need[name]):
                at_least = "at least " if name[0] == "s" else ""
                raise ValueError(f"{name} must hold {at_least}{need[name]} bytes for this layer; got {t.numel()}")
        return cls(hidden_size, intermediate_size, num_experts, top_k,
                   weight_format="mxfp4", _weights=(w1, s1, w2, s2), **kwargs)  # fmt: skip

    def forward(
        self,
        x: Tensor,
        topk_ids: Tensor,
        topk_weights: Tensor,
        *,
        expert_mask: Tensor | None = None,
        grid: int | None = None,
        out: Tensor | None = None,
    ) -> Tensor:
        """Compute y [M, H] in bf16 for M tokens.

        x is [M, H], and a tensor that is not contiguous bf16 is copied into one first. topk_ids
        and topk_weights are [M, K], the ids as integers below `num_experts` and the weights as
        floats. The ids are not checked, because a check would read them back from the GPU on
        every call. A token that names one expert twice is handled. The call works under
        `torch.no_grad()` and under `torch.inference_mode()`, and on the kernel the y it returns
        is then an ordinary tensor.

        expert_mask: [E], 0 disables an expert and drops its routes (an expert-parallel shard).
            The kernel reads a mask once per tensor and again after an in-place change. A mask
            made under `torch.inference_mode()` has no version counter to show such a change, so
            it is copied and read at every call. Make a fixed mask outside inference mode.
        grid: the number of workgroups to launch. None launches one per compute unit and lets the
            kernel pick how many of them work. Another grid sums in another order, so it gives
            other last bits.
        out: a contiguous bf16 [M, H] tensor to write y into.
        """
        H, K = self.hidden_size, self.top_k
        if x.dim() != 2 or x.shape[1] != H or not x.is_floating_point():
            raise ValueError(f"x must be a float tensor [M, {H}]; got {tuple(x.shape)} {x.dtype}")
        M = x.shape[0]
        if topk_ids.shape != (M, K) or topk_ids.is_floating_point() or topk_ids.dtype == torch.bool:
            raise ValueError(f"topk_ids must be an integer tensor [{M}, {K}]; "
                             f"got {tuple(topk_ids.shape)} {topk_ids.dtype}")  # fmt: skip
        if topk_weights.shape != (M, K) or not topk_weights.is_floating_point():
            raise ValueError(f"topk_weights must be a float tensor [{M}, {K}]; "
                             f"got {tuple(topk_weights.shape)} {topk_weights.dtype}")  # fmt: skip
        if (x.requires_grad or topk_weights.requires_grad) and torch.is_grad_enabled():
            raise RuntimeError("MoEFFN is inference only and has no backward pass: call it under "
                               "torch.no_grad() or detach its inputs")  # fmt: skip
        if M >= 2**24 or M * H * 2 >= 2**31:
            raise ValueError(f"one call takes fewer than 2^24 tokens and less than 2 GiB of x; got M = {M}")
        if grid is not None and (not isinstance(grid, int) or grid < 1):
            raise ValueError(f"grid must be None or a number of workgroups, 1 or more; got {grid!r}")
        if expert_mask is not None and expert_mask.shape != (self.num_experts,):
            raise ValueError(f"expert_mask must be [{self.num_experts}]; got {tuple(expert_mask.shape)}")
        if out is not None and (out.shape != (M, H) or out.dtype != torch.bfloat16 or not out.is_contiguous()):
            raise ValueError(f"out must be a contiguous bf16 tensor [{M}, {H}]; got {tuple(out.shape)} {out.dtype}")
        where, device = self._sync(), self._device
        if (x.device != device or topk_ids.device != device or topk_weights.device != device
                or (expert_mask is not None and expert_mask.device != device)
                or (out is not None and out.device != device)):  # fmt: skip
            raise ValueError(f"every tensor of a call must be on the device of the weights, {device}")
        if M == 0:
            return torch.empty((0, H), dtype=torch.bfloat16, device=device) if out is None else out
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            x = x.to(torch.bfloat16).contiguous()
        if where == "kernel":
            if expert_mask is not None:
                if expert_mask.dtype != torch.int32 or not expert_mask.is_contiguous():
                    expert_mask = expert_mask.to(torch.int32).contiguous()
                if expert_mask.is_inference():  # the op keys what it derives from a mask on the version counter
                    with torch.inference_mode(False):
                        expert_mask = expert_mask.clone()
            if torch.is_inference_mode_enabled():
                # The op keeps work buffers and updates them in place at later calls. A tensor made in
                # inference mode cannot be updated outside of it, so the op never runs in that mode.
                with torch.inference_mode(False):
                    return self._kernel_op()(x, topk_ids, topk_weights, g=grid, y=out, expert_mask=expert_mask)
            op = self._op if self._op is not None else self._kernel_op()
            return op(x, topk_ids, topk_weights, g=grid, y=out, expert_mask=expert_mask)
        with torch.no_grad():
            gate, up, down = self._logical_weights()
            y = moe_ffn_reference(x, topk_ids, topk_weights, gate, up, down, expert_mask=expert_mask)
            y = y.float().to(torch.bfloat16)
            return y if out is None else out.copy_(y)

    def finish(self) -> None:
        """Wait for the launches that `check=False` or `check="next"` left unchecked and check them.

        It repairs a call where it can, by launching it again, and raises otherwise. The y of a
        call that raised must not be used. With `check=True`, and on the reference, there is
        nothing to do.
        """
        if self._op is not None:
            with torch.inference_mode(False):  # a repair launches again and may make buffers (see forward)
                self._op.finish()

    def release_weights(self) -> None:
        """Drop the module's bf16 weights. The kernel copies them at the first call, so call the
        layer once before this.

        The memory is free once nothing else holds the three tensors. The module then has no
        weights in its `state_dict`, and new weights need a new module.
        """
        if self.weight_format != "bf16" or self.backend != "kernel":
            raise RuntimeError("release_weights() applies to bf16 weights on the kernel: packed MXFP4 "
                               "is read in place, and the reference computes from these tensors")  # fmt: skip
        if self._op is None:
            raise RuntimeError("call the layer once first: the kernel copies the weights at its first call")
        self.gate = self.up = self.down = None

    @property
    def backend(self) -> str:
        """Where the calls run for the device the weights are on now, "kernel" or "reference"."""
        return self._sync()

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, intermediate_size={self.intermediate_size}, "
            f"num_experts={self.num_experts}, top_k={self.top_k}, weight_format={self.weight_format!r}, "
            f"backend={(self._resolved or self._requested)!r}" + (", fast=True" if self.fast else "")
        )

    # ----------------------------------------------------------------------------------- inside
    def _sync(self) -> str:
        """Follow the weight buffers. When one moved or changed in place (`.to()`,
        `load_state_dict`), pick the backend for their device again and drop what was made from
        the old ones."""
        buffers = self._buffers
        weights = [buffers[name] for name in self._names]
        if weights[0] is None:  # released: the kernel's copy is all there is
            return "kernel"
        key = [stamp(w) for w in weights]
        if key != self._key:
            self.finish()
            self._key, self._op, self._unpacked = key, None, None
            self._device = weights[0].device
            self._resolved = self._choose(self._device)
        return self._resolved

    def _choose(self, device: torch.device) -> str:
        if self._requested == "reference":
            return "reference"
        ok, why = _backend.kernel_available(device)
        if ok:
            return "kernel"
        if self._requested == "kernel":
            raise RuntimeError(f"backend='kernel' cannot run here: {why}")
        if not self._warned:
            self._warned = True
            warnings.warn(f"zmoe runs its fp64 reference, which is slow: {why}. "
                          "Pass backend='reference' when that is intended.")  # fmt: skip
        return "reference"

    def _kernel_op(self):
        if self._op is None:
            weights = tuple(getattr(self, name) for name in self._names)
            form = {"weights": weights} if self.weight_format == "bf16" else {"packed": weights}
            self._op = _backend.kernel_op(
                self.hidden_size, self.intermediate_size, self.num_experts, self.top_k, **form,
                fast=self.fast, check=self.check, share_n=self.share_n, alloc=self.alloc, config=self.config,
            )  # fmt: skip
        return self._op

    def _logical_weights(self) -> tuple[Tensor, Tensor, Tensor]:
        """gate, up, down as bf16 values, for the reference."""
        if self.weight_format == "bf16":
            return self.gate, self.up, self.down
        if self._unpacked is None:
            self._unpacked = unpack_mxfp4(
                self.w1, self.s1, self.w2, self.s2, hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size, num_experts=self.num_experts,
            )  # fmt: skip
        return self._unpacked


def stamp(t: Tensor) -> tuple[int, int]:
    """(address, version counter) of a tensor. The pair changes when the tensor is replaced or
    written in place by a torch operation. A tensor made in inference mode has no counter, so a
    write to it is not seen."""
    try:
        return t.data_ptr(), t._version
    except RuntimeError:
        return t.data_ptr(), -1


def _pad(n: int, multiple: int) -> int:
    return -(-n // multiple) * multiple


def _packed_shapes(H: int, I: int, E: int) -> tuple[tuple[int, int], ...]:  # noqa: E741
    """Shapes of (w1, s1, w2, s2) as `pack_mxfp4` returns them, with scale blocks padded to a
    multiple of 8 and scale rows to a multiple of 256."""
    return ((E * 2 * I, H // 2), (_pad(E * 2 * I, 256), _pad(H // 32, 8)),
            (E * H, I // 2), (_pad(E * H, 256), _pad(I // 32, 8)))  # fmt: skip


def _check_layer(H: int, I: int, E: int, K: int, weight_format: str) -> None:  # noqa: E741
    """The sizes the kernel can run, checked here so that a wrong one fails with its reason."""
    if weight_format not in ("bf16", "mxfp4"):
        raise ValueError(f"weight_format must be 'bf16' or 'mxfp4'; got {weight_format!r}")
    step = 64 if weight_format == "bf16" else 128
    if H < step or H % step or I < step or I % step:
        raise ValueError(
            f"hidden_size and intermediate_size must be multiples of {step} for {weight_format} weights; "
            f"got {H} and {I}"
        )
    if E < 1 or not 1 <= K < 128:
        raise ValueError(f"num_experts must be at least 1 and top_k between 1 and 127; got {E} and {K}")
    if 2 * I * H * (2.0 if weight_format == "bf16" else 0.5) >= 2**31:
        raise ValueError(f"the gate and up weights of one expert must stay below 2 GiB; I = {I}, H = {H}")
