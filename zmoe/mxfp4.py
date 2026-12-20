"""This module converts weights in plain torch to and from MXFP4, a format of 4-bit codes with
one 8-bit scale per 32 elements.

A row of a weight matrix is cut into blocks of 32 elements along the reduction dimension (H
for the gate and up projections, I for the down projection). A block stores one E8M0 scale,
the power of two 2^(s - 127) in one byte, and 32 e2m1 codes of 4 bits each. A code is a sign
and one of the magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6. A weight is code times scale and takes
4.25 bits, where bf16 takes 16.

`quantize` and `dequantize` convert between values and this logical layout. `pack_mxfp4` goes on
to the byte order in which the kernel loads the weights. That order is the one of the four packed
tensors that FlyDSL's `moe_2stage_a16wmix` kernel takes (FlyDSL's helpers `shuffle_weight` and
`e8m0_shuffle`), so weights packed for that kernel are read here in place.
"""

from __future__ import annotations

import torch
from torch import Tensor

BLOCK = 32  # elements that share one scale
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # magnitudes of codes 0..7; bit 3 is the sign
_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)  # between neighboring magnitudes


def _e2m1_codes(v: Tensor) -> Tensor:
    """fp32 values -> codes 0..15 of the nearest magnitude. A tie goes to the even code, and
    the magnitude is 6 at most."""
    magnitude = v.abs()
    code = torch.zeros(v.shape, dtype=torch.uint8, device=v.device)
    for lower, midpoint in enumerate(_MIDPOINTS):  # a tie leaves an even code and lifts an odd one
        code += (magnitude >= midpoint) if lower % 2 else (magnitude > midpoint)
    return code | (torch.signbit(v).to(torch.uint8) << 3)


def _e8m0_code(v: Tensor) -> Tensor:
    """fp32 values >= 0 -> the byte of the nearest power of two. A mantissa of 1.5 rounds up."""
    bits = v.contiguous().view(torch.int32)
    exponent, fraction = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    up = (fraction >= 0x400000) & ((exponent > 0) | (fraction > 0x400000))
    return torch.where(exponent == 0xFF, exponent, exponent + up).to(torch.uint8)


def _e8m0_value(code: Tensor) -> Tensor:
    """Scale byte s -> fp32 2^(s - 127). As in FlyDSL's helper, 0 reads as 2^-127 and 255 as NaN."""
    c = code.to(torch.int32)
    bits = c << 23
    bits = torch.where(c == 0, torch.full_like(c, 0x00400000), bits)
    bits = torch.where(c == 0xFF, torch.full_like(c, 0x7F800001), bits)
    return bits.view(torch.float32)


def quantize(w: Tensor) -> tuple[Tensor, Tensor]:
    """Values [R, K] -> (codes [R, K / 2], scales [R, K / 32]), both uint8. K is a multiple of 32.

    Per block, the scale is the power of two nearest to a quarter of the block's largest
    magnitude, so that element lands on 3, 4 or 6 and nothing saturates. Every element is
    then rounded to the nearest e2m1 value. Two codes share a byte, with the even element
    in the low nibble.
    """
    rows, k = w.shape
    if k % BLOCK:
        raise ValueError(f"MXFP4 quantizes blocks of {BLOCK} elements; the last dimension is {k}")
    blocks = w.reshape(-1, BLOCK).float()
    scales = _e8m0_code(blocks.abs().amax(dim=1) / 4.0)
    nibbles = _e2m1_codes(blocks / _e8m0_value(scales)[:, None]).view(-1, 2)
    codes = nibbles[:, 0] | (nibbles[:, 1] << 4)
    return codes.view(rows, k // 2), scales.view(rows, k // BLOCK)


def dequantize(codes: Tensor, scales: Tensor) -> Tensor:
    """(codes [R, K / 2], scales [R, K / 32]) -> values [R, K] in fp32.

    The conversion is exact, and every result is also a bf16 value, because a code has two
    significant bits and the scale is a power of two.
    """
    rows = codes.shape[0]
    nibbles = torch.stack((codes & 0xF, codes >> 4), dim=-1).view(rows, -1)
    table = torch.tensor(E2M1_VALUES + tuple(-m for m in E2M1_VALUES), device=codes.device)
    values = table[nibbles.long()]
    return (values.view(rows, -1, BLOCK) * _e8m0_value(scales)[:, :, None]).view(rows, -1)


def shuffle_codes(codes: Tensor) -> Tensor:
    """Codes [N, K / 2] -> the order of `shuffle_weight`, same shape.

    The byte index is (row // 16, k // 64, k // 32 % 2, row % 16, 16 bytes), so 16 consecutive
    bytes are 32 codes of one row, the operand one lane loads for one step of 32 along K.
    """
    n, kb = codes.shape
    return codes.reshape(n // 16, 16, kb // 32, 2, 16).permute(0, 2, 3, 1, 4).reshape(n, kb)


def unshuffle_codes(shuffled: Tensor, n: int, kb: int) -> Tensor:
    """Invert `shuffle_codes` and return the codes [n, kb]."""
    return shuffled.reshape(n // 16, kb // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, kb)


def shuffle_scales(scales: Tensor) -> Tensor:
    """Scales [N, K / 32] -> the order of `e8m0_shuffle`, padded with zeros.

    Rows are padded to a multiple of 256 and blocks to a multiple of 8, so 32 rows by 8 blocks
    fill one record of 256 bytes. The byte index is (row // 32, block // 8, block % 4,
    row % 16, block // 4 % 2, row // 16 % 2).
    """
    n, nb = scales.shape
    padded = scales.new_zeros((-(-n // 256) * 256, -(-nb // 8) * 8))
    padded[:n, :nb] = scales
    sm, sn = padded.shape
    return padded.view(sm // 32, 2, 16, sn // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).reshape(sm, sn)


def unshuffle_scales(shuffled: Tensor, n: int, nb: int) -> Tensor:
    """Invert `shuffle_scales` and return the scales [n, nb] without the padding."""
    sn = -(-nb // 8) * 8
    records = shuffled.reshape(-1)[: n * sn].view(n // 32, sn // 8, 4, 16, 2, 2)
    return records.permute(0, 5, 3, 1, 4, 2).reshape(n, sn)[:, :nb]


def _check_sizes(hidden_size: int, intermediate_size: int) -> None:
    if hidden_size % 128 or intermediate_size % 128:
        raise ValueError(
            "MXFP4 weights need hidden_size and intermediate_size to be multiples of 128; "
            f"got {hidden_size} and {intermediate_size}"
        )


def pack_mxfp4(gate: Tensor, up: Tensor, down: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Quantize a layer to MXFP4 and return (w1, s1, w2, s2) as the kernel reads them.

    gate and up are [E, I, H] and down is [E, H, I], where H and I are multiples of 128. All four
    results are uint8 on the device of `gate`:

        w1  codes  [E * 2I, H / 2]   rows of an expert: its I gate rows, then its I up rows
        s1  scales [E * 2I, H / 32]  blocks padded to a multiple of 8
        w2  codes  [E * H, I / 2]
        s2  scales [E * H, I / 32]   blocks padded to a multiple of 8, rows to a multiple of 256

    The values the kernel then computes with are the quantized ones, which `unpack_mxfp4`
    returns. Packing those again does not give the same bytes. A block whose largest magnitude
    landed on 6 takes the next scale the second time, which happens in about a quarter of the
    blocks of normal draws, so keep packed weights packed.
    """
    num_experts, intermediate_size, hidden_size = gate.shape
    if up.shape != gate.shape or down.shape != (num_experts, hidden_size, intermediate_size):
        raise ValueError(
            f"gate and up must be [E, I, H] and down [E, H, I]; got {tuple(gate.shape)}, "
            f"{tuple(up.shape)} and {tuple(down.shape)}"
        )
    _check_sizes(hidden_size, intermediate_size)
    rows1, rows2 = 2 * intermediate_size, hidden_size
    w1 = torch.empty((num_experts * rows1, hidden_size // 2), dtype=torch.uint8, device=gate.device)
    s1 = torch.empty((num_experts * rows1, hidden_size // BLOCK), dtype=torch.uint8, device=gate.device)
    w2 = torch.empty((num_experts * rows2, intermediate_size // 2), dtype=torch.uint8, device=gate.device)
    s2 = torch.empty((num_experts * rows2, intermediate_size // BLOCK), dtype=torch.uint8, device=gate.device)
    for e in range(num_experts):  # one expert at a time: the fp32 copies stay small
        r1, r2 = slice(e * rows1, (e + 1) * rows1), slice(e * rows2, (e + 1) * rows2)
        w1[r1], s1[r1] = quantize(torch.cat((gate[e], up[e])))
        w2[r2], s2[r2] = quantize(down[e])
    return shuffle_codes(w1), shuffle_scales(s1), shuffle_codes(w2), shuffle_scales(s2)


def unpack_mxfp4(
    w1: Tensor,
    s1: Tensor,
    w2: Tensor,
    s2: Tensor,
    *,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Invert `pack_mxfp4` and return (gate, up, down) in bf16.

    The values are exactly the packed ones. gate and up come back as two views of one
    [E, 2I, H] tensor.
    """
    _check_sizes(hidden_size, intermediate_size)
    rows1, rows2 = 2 * intermediate_size, hidden_size
    codes1 = unshuffle_codes(w1, num_experts * rows1, hidden_size // 2)
    scales1 = unshuffle_scales(s1, num_experts * rows1, hidden_size // BLOCK)
    codes2 = unshuffle_codes(w2, num_experts * rows2, intermediate_size // 2)
    scales2 = unshuffle_scales(s2, num_experts * rows2, intermediate_size // BLOCK)
    gate_up = torch.empty((num_experts, rows1, hidden_size), dtype=torch.bfloat16, device=w1.device)
    down = torch.empty((num_experts, rows2, intermediate_size), dtype=torch.bfloat16, device=w1.device)
    for e in range(num_experts):
        r1, r2 = slice(e * rows1, (e + 1) * rows1), slice(e * rows2, (e + 1) * rows2)
        gate_up[e] = dequantize(codes1[r1], scales1[r1])
        down[e] = dequantize(codes2[r2], scales2[r2])
    return gate_up[:, :intermediate_size], gate_up[:, intermediate_size:], down
