"""This example calls one small MoE layer once and checks its output against the formula.

    python examples/01_hello.py

The layer has 8 experts of H 128 and I 256. Each of the 16 tokens of the call takes 2 of them.
On an MI355X with FlyDSL the call is one launch of the kernel. On any other machine it runs the
fp64 reference, and Python prints one warning that says why. Expected output there:

    backend: reference
    y: (16, 128) torch.bfloat16
    outside the tolerance of the loop: 0 of 2048 elements

On an MI355X the first line reads `backend: kernel` and the other two are the same, as a run on
system B on day 9 showed. The first call of a process compiles the kernel, and the guard reads its
listing before the launch. The last line must match on every machine.
"""

import torch
import torch.nn.functional as F

import zmoe

E, K, H, I, M = 8, 2, 128, 256, 16  # experts, experts per token, hidden, intermediate, tokens
torch.manual_seed(0)
gate = (torch.randn(E, I, H) / H**0.5).to(torch.bfloat16)
up = (torch.randn(E, I, H) / H**0.5).to(torch.bfloat16)
down = (torch.randn(E, H, I) / I**0.5).to(torch.bfloat16)
x = torch.randn(M, H).to(torch.bfloat16)
topk_weights, topk_ids = torch.softmax(torch.randn(M, E), dim=-1).topk(K, dim=-1)  # what a router returns

dev = "cuda" if torch.cuda.is_available() else "cpu"
layer = zmoe.MoEFFN.from_weights(gate.to(dev), up.to(dev), down.to(dev), top_k=K)
y = layer(x.to(dev), topk_ids.to(dev), topk_weights.to(dev)).cpu()

# The same sum as a loop over tokens and routes, in fp64.
y_loop = torch.zeros(M, H, dtype=torch.float64)
for t in range(M):
    xt = x[t].double()
    for e, g in zip(topk_ids[t].tolist(), topk_weights[t].tolist()):
        h = F.silu(gate[e].double() @ xt) * (up[e].double() @ xt)
        h = h.float().to(torch.bfloat16).double()  # the kernel keeps h in bf16
        y_loop[t] += g * (down[e].double() @ h)

result = zmoe.tolerance(y, y_loop)
print(f"backend: {layer.backend}")
print(f"y: {tuple(y.shape)} {y.dtype}")
print(f"outside the tolerance of the loop: {result['n_bad']} of {y.numel()} elements")
