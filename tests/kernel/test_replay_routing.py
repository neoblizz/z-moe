"""Tests of replayed routing, which maps expert ids recorded from Qwen3-30B-A3B onto the kernel's shapes.

The tests read the routing trace (ZMOE_ROUTING_TRACE). They check that a replay is repeatable, that a token keeps
distinct experts, that splitting a source expert in two keeps its load, and that real routing is skewed.

    python -m pytest tests/kernel/test_replay_routing.py
"""

import pytest
import torch

from support import inputs


pytestmark = pytest.mark.gpu

@pytest.mark.parametrize("kind", ["prefill", "cold", "decode", "gen"])
@pytest.mark.parametrize("E,K", [(256, 8), (128, 8), (128, 4)])
def test_replay_invariants(kind, E, K):
    for M in (1, 7, 64, 257, 4096, 70000):
        ids, w = inputs.make_routing(M, E, K, f"replay:{kind}", seed=3)
        assert ids.shape == (M, K) and ids.dtype == torch.int64
        assert int(ids.min()) >= 0 and int(ids.max()) < E
        s = ids.sort(dim=1).values
        assert bool((s[:, 1:] != s[:, :-1]).all()), "experts of a token must be distinct"
        assert torch.equal(ids, inputs.make_routing(M, E, K, f"replay:{kind}", seed=3)[0])
        assert w.shape == (M, K) and torch.allclose(w.sum(1), torch.ones(M), atol=1e-5)


def test_replay_split_keeps_parent_load_and_layers():
    for layer in inputs.replay_layers():
        a = inputs.replay_routing(4096, 128, 8, "prefill", layer=layer, seed=1)
        b = inputs.replay_routing(4096, 256, 8, "prefill", layer=layer, seed=1)
        assert torch.equal(b // 2, a)
    ids, _ = inputs.make_routing(64, 256, 8, "replay:decode:L47", seed=0)
    assert ids.shape == (64, 8)


def test_replay_rejects_unmappable_shape():
    with pytest.raises(ValueError):
        inputs.make_routing(8, 16, 4, "replay:decode")


def test_real_routing_is_skewed():
    """Measured property the benchmarks rely on: real routing is far from uniform."""
    ids, _ = inputs.make_routing(2048, 256, 8, "replay:prefill", seed=0)
    c = torch.bincount(ids.flatten(), minlength=256).double()
    assert float(c.max()) / 64.0 > 4.0 and int((c > 0).sum()) < 256
