"""Z-MoE: a work-centric Mixture-of-Experts feed-forward kernel for AMD Instinct MI355X.

    import zmoe
    layer = zmoe.MoEFFN.from_weights(gate, up, down, top_k=8)
    y = layer(x, topk_ids, topk_weights)

Importing this package needs torch and nothing else. FlyDSL is imported when a layer first runs
on the kernel. The planner and the algorithm in plain torch are the submodules `zmoe.plan` and
`zmoe.sketch`; the kernel is `zmoe.kernel`.
"""

from zmoe.backend import kernel_available
from zmoe.functional import moe_ffn
from zmoe.mxfp4 import pack_mxfp4, unpack_mxfp4
from zmoe.nn import MoEFFN
from zmoe.reference import moe_ffn_reference, tolerance

__version__ = "0.1.0"

__all__ = [
    "MoEFFN",
    "moe_ffn",
    "moe_ffn_reference",
    "pack_mxfp4",
    "unpack_mxfp4",
    "kernel_available",
    "tolerance",
    "__version__",
]
