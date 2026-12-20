"""The MXFP4 codec and the two byte orders, checked against the format's definition."""

import pytest
import torch

from zmoe import mxfp4, pack_mxfp4, unpack_mxfp4
from zmoe.mxfp4 import E2M1_VALUES, dequantize, quantize


def block(values, fill=0.0):
    """One row of 32 elements that starts with `values`."""
    return torch.tensor([list(values) + [fill] * (32 - len(values))], dtype=torch.float32)


def test_every_code_decodes_to_its_value():
    codes = torch.tensor([[lo | hi << 4 for lo, hi in zip(range(0, 16, 2), range(1, 16, 2))] * 2], dtype=torch.uint8)
    values = dequantize(codes, torch.tensor([[127]], dtype=torch.uint8))  # scale 2^0
    expected = torch.tensor(E2M1_VALUES + tuple(-v for v in E2M1_VALUES))
    assert torch.equal(values[0, :16], expected)
    assert torch.signbit(values[0, 8])  # code 8 is -0
    assert torch.equal(dequantize(codes, torch.tensor([[130]], dtype=torch.uint8)), 8 * values)


def test_representable_values_survive():
    row = block((4.0, 0.5, 1.0, 1.5, 2.0, 3.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, 0.0))
    for scale in (1.0, 2.0**-9, 2.0**20):
        codes, scales = quantize(row * scale)
        assert codes.shape == (1, 16) and scales.shape == (1, 1) and codes.dtype == scales.dtype == torch.uint8
        assert torch.equal(dequantize(codes, scales), row * scale)


def test_the_scale_is_the_power_of_two_nearest_to_a_quarter_of_the_largest_magnitude():
    cases = {4.0: 127, 5.9: 127, 6.0: 128, 7.9: 128, 8.0: 128, 2.0: 126, 3.0: 127, 2.9: 126, 1e-3: 115}
    for largest, expected in cases.items():
        _, scales = quantize(block((largest, -0.1 * largest)))
        assert int(scales) == expected, largest
    # so the largest element lands on 3, 4 or 6 and never saturates
    w = torch.randn(64, 256, generator=torch.Generator().manual_seed(0)) * 0.03
    codes, scales = quantize(w)
    largest = dequantize(codes, torch.full_like(scales, 127)).view(-1, 32).abs().amax(dim=1)
    assert set(largest.tolist()) <= {3.0, 4.0, 6.0}


def test_rounding_is_to_the_nearest_value_with_ties_to_the_even_code():
    # largest magnitude 4, so the scale is 1 and the elements are rounded as they stand
    row = block((4.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 0.26, 0.74, 1.76, 2.51, 3.49, -0.25, -0.76, 0.1, -0.1))
    values = dequantize(*quantize(row))
    assert values[0, :16].tolist() == [4.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 0.5, 0.5, 2.0, 3.0, 3.0, -0.0, -1.0, 0.0, -0.0]
    assert torch.signbit(values[0, 12]) and torch.signbit(values[0, 15])  # a negative element keeps its sign at 0
    # largest magnitude 5 rounds to 4 (the tie goes to the even code), and anything above stays at 6
    assert dequantize(*quantize(block((5.0, 4.9, 5.1))))[0, :3].tolist() == [4.0, 4.0, 6.0]
    assert mxfp4._e2m1_codes(torch.tensor([6.0, 7.0, 1e30, -1e30])).tolist() == [7, 7, 7, 15]


def test_the_error_is_at_most_half_a_step():
    w = torch.randn(128, 512, generator=torch.Generator().manual_seed(1))
    codes, scales = quantize(w)
    step = 2.0 ** (scales.float() - 127)  # the largest gap between neighboring values is 2 scales (4 to 6)
    error = (dequantize(codes, scales) - w).abs().view(128, -1, 32)
    assert bool((error <= step[:, :, None]).all())
    assert torch.nn.functional.cosine_similarity(dequantize(codes, scales).flatten(), w.flatten(), dim=0) > 0.99


def test_quantizing_twice_moves_the_blocks_that_end_on_6():
    w = torch.randn(256, 256, generator=torch.Generator().manual_seed(0))
    codes, scales = quantize(w)
    once = dequantize(codes, scales)
    twice = dequantize(*quantize(once))
    changed = (once != twice).view(-1, 32).any(dim=1)
    ends_on_6 = dequantize(codes, torch.full_like(scales, 127)).view(-1, 32).abs().amax(dim=1) == 6.0
    assert not (changed & ~ends_on_6).any()  # 6 s is 1.5 times 4 s: a quarter of it rounds up to the next scale
    assert 0.15 < float(changed.float().mean()) < 0.35


def test_a_block_of_zeros():
    codes, scales = quantize(torch.zeros(2, 64))
    assert not codes.any() and not scales.any()
    assert not dequantize(codes, scales).any()


def test_dequantized_values_are_bf16_values():
    w = torch.randn(32, 128, generator=torch.Generator().manual_seed(2)) * 1e-2
    values = dequantize(*quantize(w))
    assert torch.equal(values.to(torch.bfloat16).float(), values)


def test_code_bytes_are_in_the_load_order():
    # logical byte (row, kb) goes to (row // 16, kb // 32, kb // 16 % 2, row % 16, kb % 16)
    n, kb = 64, 96
    logical = torch.arange(n * kb).view(n, kb)
    tagged = (logical % 251).to(torch.uint8)
    shuffled = mxfp4.shuffle_codes(tagged).view(n // 16, kb // 32, 2, 16, 16)
    for row, col in ((0, 0), (1, 0), (17, 5), (33, 47), (63, 95), (40, 64)):
        assert shuffled[row // 16, col // 32, col // 16 % 2, row % 16, col % 16] == tagged[row, col]
    assert torch.equal(mxfp4.unshuffle_codes(shuffled.view(n, kb), n, kb), tagged)
    # 16 consecutive bytes are 32 codes of one row
    assert torch.equal(shuffled[1, 2, 1, 3], tagged[16 + 3, 2 * 32 + 16 : 2 * 32 + 32])


def test_scale_bytes_are_in_records_of_256_bytes():
    # logical byte (row, block) goes to (row // 32, block // 8, block % 4, row % 16, block // 4 % 2, row // 16 % 2)
    n, nb = 384, 12  # padded to 512 rows and 16 blocks
    scales = (torch.arange(n * nb).view(n, nb) % 250 + 1).to(torch.uint8)
    shuffled = mxfp4.shuffle_scales(scales)
    assert shuffled.shape == (512, 16)
    records = shuffled.view(512 // 32, 2, 4, 16, 2, 2)
    for row, blk in ((0, 0), (31, 7), (32, 8), (100, 11), (383, 3), (200, 5)):
        assert records[row // 32, blk // 8, blk % 4, row % 16, blk // 4 % 2, row // 16 % 2] == scales[row, blk]
    assert int((shuffled != 0).sum()) == n * nb  # the padding is zero
    assert not shuffled.view(-1)[n * 16 :].any()  # padded rows come last: the data is a prefix
    assert torch.equal(mxfp4.unshuffle_scales(shuffled, n, nb), scales)


def test_pack_and_unpack():
    g = torch.Generator().manual_seed(3)
    E, I, H = 3, 128, 384  # noqa: E741
    gate, up, down = torch.randn(E, I, H, generator=g), torch.randn(E, I, H, generator=g), torch.randn(E, H, I, generator=g)
    w1, s1, w2, s2 = pack_mxfp4(gate, up, down)
    assert [tuple(t.shape) for t in (w1, s1, w2, s2)] == [(E * 2 * I, H // 2), (E * 2 * I, 16), (E * H, I // 2), (1280, 8)]
    assert all(t.dtype == torch.uint8 and t.is_contiguous() for t in (w1, s1, w2, s2))
    gate_q, up_q, down_q = unpack_mxfp4(w1, s1, w2, s2, hidden_size=H, intermediate_size=I, num_experts=E)
    assert gate_q.dtype == torch.bfloat16 and gate_q.shape == gate.shape and down_q.shape == down.shape
    for e in range(E):  # the packed values are the quantized ones, expert by expert
        assert torch.equal(gate_q[e].float(), dequantize(*quantize(gate[e])))
        assert torch.equal(up_q[e].float(), dequantize(*quantize(up[e])))
        assert torch.equal(down_q[e].float(), dequantize(*quantize(down[e])))
    # the kernel accepts scales without the padded rows: so does unpack
    again = unpack_mxfp4(w1, s1, w2, s2.view(-1)[: E * H * 8], hidden_size=H, intermediate_size=I, num_experts=E)
    assert torch.equal(again[2], down_q)


def test_bf16_weights_pack_like_their_fp32_values():
    g = torch.Generator().manual_seed(4)
    gate, up, down = (torch.randn(2, 128, 128, generator=g).to(torch.bfloat16) for _ in range(3))
    for a, b in zip(pack_mxfp4(gate, up, down), pack_mxfp4(gate.float(), up.float(), down.float())):
        assert torch.equal(a, b)


def test_sizes_that_cannot_be_packed():
    with pytest.raises(ValueError, match="blocks of 32"):
        quantize(torch.zeros(4, 48))
    with pytest.raises(ValueError, match="multiples of 128"):
        pack_mxfp4(torch.zeros(2, 64, 128), torch.zeros(2, 64, 128), torch.zeros(2, 128, 64))
    with pytest.raises(ValueError, match=r"\[E, I, H\]"):
        pack_mxfp4(torch.zeros(2, 128, 128), torch.zeros(2, 128, 128), torch.zeros(2, 128, 256))
    with pytest.raises(ValueError, match="multiples of 128"):
        unpack_mxfp4(*[torch.zeros(1, dtype=torch.uint8)] * 4, hidden_size=96, intermediate_size=128, num_experts=1)


def test_the_codec_needs_no_fp4_dtype(monkeypatch):
    for name in ("float4_e2m1fn_x2", "float8_e8m0fnu"):
        monkeypatch.delattr(torch, name, raising=False)
    w = torch.randn(1, 128, 128, generator=torch.Generator().manual_seed(5))
    packed = pack_mxfp4(w, w, w.transpose(1, 2))
    assert unpack_mxfp4(*packed, hidden_size=128, intermediate_size=128, num_experts=1)[0].shape == (1, 128, 128)
