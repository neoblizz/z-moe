"""This example builds an MoE block in plain torch and then the same block on MoEFFN, to show
where the layer sits in a model.

    python examples/02_from_torch.py

`PlainMoE` is the block as model code has it. It has a router, a top-k, and three Linear layers
per expert, which are called in a loop over the experts. `FusedMoE` keeps the router and gives
the stacked weights of the experts to `zmoe.MoEFFN`, so the loop becomes one call. Both blocks
run in bf16, and they differ by rounding. The plain block rounds to bf16 after every operation,
whereas MoEFFN rounds h once and y once.
Expected output (the digits of the last line depend on the torch build):

    plain block: y (32, 128) torch.bfloat16
    fused block: y (32, 128) torch.bfloat16, backend reference
    largest difference: 2.5 % of the output's rms

On an MI355X with FlyDSL the second line ends in `backend kernel`. The last line read 2.7 % on
system B on day 9, where the plain block runs on the GPU as well.
"""

import torch
from torch import nn

import zmoe


def route(router: nn.Linear, x: torch.Tensor, top_k: int):
    """Top-k expert ids and weights [M, K] of every token, from the router's softmax."""
    weights, ids = torch.softmax(router(x).float(), dim=-1).topk(top_k, dim=-1)
    return ids, weights / weights.sum(dim=-1, keepdim=True)


class Expert(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down(nn.functional.silu(self.gate(x)) * self.up(x))


class PlainMoE(nn.Module):
    def __init__(self, hidden: int, intermediate: int, num_experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(hidden, num_experts, bias=False)
        self.experts = nn.ModuleList(Expert(hidden, intermediate) for _ in range(num_experts))

    def forward(self, x):
        ids, weights = route(self.router, x, self.top_k)
        y = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            rows, slots = torch.nonzero(ids == e, as_tuple=True)
            y.index_add_(0, rows, weights[rows, slots, None].to(x.dtype) * expert(x[rows]))
        return y


class FusedMoE(nn.Module):
    """The same block with its router and one MoEFFN as its experts."""

    def __init__(self, plain: PlainMoE):
        super().__init__()
        self.router, self.top_k = plain.router, plain.top_k

        def stacked(name: str) -> torch.Tensor:  # [E, I, H] for gate and up, [E, H, I] for down
            return torch.stack([getattr(expert, name).weight for expert in plain.experts])

        self.experts = zmoe.MoEFFN.from_weights(stacked("gate"), stacked("up"), stacked("down"), top_k=self.top_k)

    def forward(self, x):
        ids, weights = route(self.router, x, self.top_k)
        return self.experts(x, ids, weights)


torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
plain = PlainMoE(hidden=128, intermediate=256, num_experts=8, top_k=2).to(dev, torch.bfloat16)
fused = FusedMoE(plain)
x = torch.randn(32, 128, device=dev).to(torch.bfloat16)
with torch.no_grad():
    y_plain, y_fused = plain(x), fused(x)

difference = (y_plain.double() - y_fused.double()).abs().max()
rms = y_plain.double().pow(2).mean().sqrt()
print(f"plain block: y {tuple(y_plain.shape)} {y_plain.dtype}")
print(f"fused block: y {tuple(y_fused.shape)} {y_fused.dtype}, backend {fused.experts.backend}")
print(f"largest difference: {100 * float(difference / rms):.1f} % of the output's rms")
