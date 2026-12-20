"""PyTorch reference of the Z-MoE formula (h = act(x Wg^T) * (x Wu^T), y = sum_e g_e * h_e W2_e^T)."""

import torch


def zmoe_reference(x, topk_ids, topk_w, Wg, Wu, W2, act="silu", round_h=True):
    """x [M, H] bf16; topk_ids / topk_w [M, K]; Wg, Wu [E, I, H]; W2 [E, H, I] (bf16-rounded values).
    Returns fp64 y [M, H].  round_h: h is rounded to bf16 before the down projection, as in the kernel, which
    stores h as bf16.  ids < 0 are dropped routes."""
    M, H = x.shape[0], W2.shape[1]
    y = torch.zeros((M, H), dtype=torch.float64, device=x.device)
    xd = x.double()
    for e in torch.unique(topk_ids).tolist():
        if e < 0:
            continue
        rows, slots = torch.nonzero(topk_ids == e, as_tuple=True)
        xe = xd[rows]
        gt = xe @ Wg[e].double().T
        up = xe @ Wu[e].double().T
        h = (torch.nn.functional.silu(gt) if act == "silu" else gt) * up
        if round_h:
            h = h.float().to(torch.bfloat16).double()
        y.index_add_(0, rows, topk_w[rows, slots].double()[:, None] * (h @ W2[e].double().T))
    return y
