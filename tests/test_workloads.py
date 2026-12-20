"""These tests check what the workload generators promise about shapes,
seeds and routing."""

import json

import numpy as np
import pytest
import torch

from zmoe import unpack_mxfp4, workloads
from zmoe.workloads import SHAPES, make_inputs, make_routing, make_weights


def test_shapes_fit_the_kernel():
    for name, (E, K, H, I) in SHAPES.items():  # noqa: E741
        assert H % 128 == 0 and I % 128 == 0 and 1 <= K < 128 and K <= E, name
    assert SHAPES["dsv3"] == (256, 8, 7168, 2048)


def test_weights(toy, toy_mxfp4):
    E, K, H, I = SHAPES["toy"]  # noqa: E741
    assert (toy.E, toy.K, toy.H, toy.I) == (E, K, H, I)
    assert toy.gate.shape == toy.up.shape == (E, I, H) and toy.down.shape == (E, H, I)
    assert toy.gate.dtype == toy.down.dtype == torch.bfloat16
    assert toy.gate[0].is_contiguous() and toy.up[0].is_contiguous()
    assert abs(float(toy.gate.float().std()) * H**0.5 - 1) < 0.05  # scaled by 1 / sqrt(fan-in)
    assert toy.bytes_per_weight == 2.0 and toy_mxfp4.bytes_per_weight == 0.53125
    with pytest.raises(ValueError, match="mxfp4"):
        toy.packed()
    with pytest.raises(ValueError, match="weight_format"):
        make_weights("toy", "fp8", device="cpu")


def test_the_same_seed_gives_the_same_tensors(toy):
    again = make_weights("toy", "bf16", seed=0, device="cpu")
    assert torch.equal(again.gate_up, toy.gate_up) and torch.equal(again.down, toy.down)
    other = make_weights("toy", "bf16", seed=1, device="cpu")
    assert not torch.equal(other.gate_up, toy.gate_up)
    a, b = make_inputs(40, "zipf", toy, seed=3), make_inputs(40, "zipf", toy, seed=3)
    assert torch.equal(a.x, b.x) and torch.equal(a.topk_ids, b.topk_ids) and torch.equal(a.topk_weights, b.topk_weights)


def test_an_expert_does_not_depend_on_the_shared_one(toy):
    shared = make_weights("toy", "bf16", shared=True, seed=0, device="cpu")
    assert (shared.E, shared.K, shared.E_routed) == (toy.E + 1, toy.K + 1, toy.E)
    assert torch.equal(shared.gate_up[: toy.E], toy.gate_up) and torch.equal(shared.down[: toy.E], toy.down)
    inp = make_inputs(12, "uniform", shared, seed=0)
    assert inp.topk_ids.shape == (12, toy.K + 1)
    assert bool((inp.topk_ids[:, -1] == toy.E).all()) and bool((inp.topk_weights[:, -1] == 1).all())


def test_mxfp4_weights_are_the_packed_values(toy_mxfp4):
    W = toy_mxfp4
    w1, s1, w2, s2 = W.packed()
    assert [t.shape for t in (w1, s1, w2, s2)] == [(W.E * 2 * W.I, W.H // 2), (W.E * 2 * W.I, 8), (W.E * W.H, W.I // 2), (W.E * W.H, 8)]
    gate, up, down = unpack_mxfp4(w1, s1, w2, s2, hidden_size=W.H, intermediate_size=W.I, num_experts=W.E)
    assert torch.equal(gate, W.gate) and torch.equal(up, W.up) and torch.equal(down, W.down)


@pytest.mark.parametrize("routing", ["uniform", "zipf", "balanced"])
@pytest.mark.parametrize("M", [1, 7, 64, 100])
def test_routing(routing, M):
    E, K = 16, 4
    ids, weights = make_routing(M, E, K, routing, seed=2)
    assert ids.shape == weights.shape == (M, K) and ids.dtype == torch.int64 and weights.dtype == torch.float32
    assert int(ids.min()) >= 0 and int(ids.max()) < E
    assert all(len(set(row)) == K for row in ids.tolist())  # K distinct experts per token
    assert torch.allclose(weights.sum(dim=1), torch.ones(M), atol=1e-6)


def test_balanced_gives_every_expert_the_same_rows():
    ids, _ = make_routing(1024, 256, 8, "balanced")
    assert torch.bincount(ids.flatten(), minlength=256).tolist() == [32] * 256
    assert sorted(torch.nonzero(ids == 5)[:, 0].tolist()) == sorted((4 * 5 + i) % 1024 for i in range(32))
    ids, _ = make_routing(10, 16, 4, "balanced")  # E does not divide M: token t takes (t K + j) mod E
    assert ids[3].tolist() == [12, 13, 14, 15] and ids[4].tolist() == [0, 1, 2, 3]


def test_zipf_makes_expert_0_the_hottest():
    ids, _ = make_routing(4096, 64, 4, "zipf", seed=0)
    counts = torch.bincount(ids.flatten(), minlength=64)
    assert int(counts.argmax()) == 0 and int(counts[0]) > 4 * int(counts[32:].max())


def test_inputs(toy):
    inp = make_inputs(20, "uniform", toy, seed=1)
    assert inp.x.shape == (20, toy.H) and inp.x.dtype == torch.bfloat16
    assert inp.topk_ids.dtype == torch.int32 and inp.topk_weights.dtype == torch.float32
    assert inp.topk_ids.is_contiguous() and inp.topk_weights.is_contiguous()
    assert (inp.E, inp.K, inp.H, inp.I, inp.M) == (toy.E, toy.K, toy.H, toy.I, 20)
    assert int(inp.counts.sum()) == 20 * toy.K and inp.active == int((inp.counts > 0).sum())
    assert inp.reference() is inp.reference() and inp.reference().dtype == torch.float64
    assert inp.reference(round_h=False) is not inp.reference()


def test_unknown_routing():
    with pytest.raises(ValueError, match="unknown routing"):
        make_routing(4, 16, 4, "round-robin")


@pytest.fixture
def trace(tmp_path):
    """A trace of a source model with 8 experts and K 4, recorded at 3 layers."""
    rng = np.random.default_rng(0)

    def draw(tokens):  # [tokens, 3 layers, 4]: distinct experts per token and layer
        return np.stack([np.stack([rng.permutation(8)[:4] for _ in range(3)]) for _ in range(tokens)]).astype(np.uint8)

    path = tmp_path / "trace.npz"
    np.savez(path, ids=draw(600), role=rng.integers(1, 4, 600).astype(np.uint8), cold_ids=draw(64), gen_ids=draw(32),
             layers=np.array([0, 5, 11]), meta=json.dumps({"E": 8, "K": 4}))  # fmt: skip
    return str(path)


@pytest.mark.parametrize("kind", ["prefill", "cold", "decode", "gen"])
def test_replay(trace, kind):
    ids, weights = make_routing(50, 16, 4, f"replay:{kind}", seed=1, trace=trace)  # 16 = 2 x 8: every expert splits in two
    assert ids.shape == (50, 4) and int(ids.min()) >= 0 and int(ids.max()) < 16
    assert all(len(set(row)) == 4 for row in (ids // 2).tolist())  # the source experts of a token stay distinct
    again, _ = make_routing(50, 16, 4, f"replay:{kind}", seed=1, trace=trace)
    assert torch.equal(ids, again)
    native, _ = make_routing(50, 8, 3, f"replay:{kind}:L11", seed=1, trace=trace)  # K below the trace's K
    assert native.shape == (50, 3) and int(native.max()) < 8
    assert workloads.replay_layers(trace) == [0, 5, 11]


def test_replay_reads_the_path_from_the_environment(trace, monkeypatch, toy):
    monkeypatch.setenv("ZMOE_ROUTING_TRACE", trace)
    inp = make_inputs(30, "replay:decode", toy, seed=0)  # toy has 16 experts
    assert torch.equal(inp.topk_ids.long().cpu(), make_routing(30, 16, 4, "replay:decode", seed=0, trace=trace)[0])


def test_replay_without_a_trace_says_how_to_get_one(monkeypatch, tmp_path):
    monkeypatch.delenv("ZMOE_ROUTING_TRACE", raising=False)
    with pytest.raises(FileNotFoundError, match="ZMOE_ROUTING_TRACE") as error:
        make_routing(8, 128, 8, "replay:prefill")
    assert "docs/09-reproduce.md" in str(error.value)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        make_routing(8, 128, 8, "replay:prefill", trace=str(tmp_path / "missing.npz"))


def test_replay_refuses_what_the_trace_cannot_give(trace):
    with pytest.raises(ValueError, match="E_routed"):
        make_routing(8, 12, 4, "replay:prefill", trace=trace)  # 12 is not a multiple of 8
    with pytest.raises(ValueError, match="E_routed"):
        make_routing(8, 16, 6, "replay:prefill", trace=trace)  # the trace has 4 experts per token
    with pytest.raises(ValueError, match="unknown replay kind"):
        make_routing(8, 16, 4, "replay:warm", trace=trace)
