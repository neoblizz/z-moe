# Third-party notices

Z-MoE is licensed under the MIT License ([LICENSE](LICENSE)). It contains or follows material of other
projects, listed here with their terms.

## FlyDSL

The kernel is written in [FlyDSL](https://github.com/ROCm/FlyDSL) and was developed against its commit
`c9220c476479b87b2cfcd5fac37878896a23be17`. FlyDSL is licensed under the Apache License 2.0; some of its files carry
the MIT license.

- [`zmoe/kernel/dsl.py`](zmoe/kernel/dsl.py) and [`zmoe/kernel/ktime.py`](zmoe/kernel/ktime.py) contain device
  helpers that follow FlyDSL's `kernels/mega_moe_tp/common.py`, which is MIT-licensed (notice below).
- [`zmoe/mxfp4.py`](zmoe/mxfp4.py) writes the byte layouts of FlyDSL's helpers `shuffle_weight`
  (`tests/utils.py`, Apache-2.0) and `e8m0_shuffle` (`tests/kernels/utils/gemm_common_utils.py`, MIT, notice below),
  so that weights packed for FlyDSL's kernels are read in place.
- [`zmoe/kernel/sorter.py`](zmoe/kernel/sorter.py) quotes two lines of FlyDSL's `kernels/moe/moe_sorting_kernel.py`
  (Apache-2.0) as the anchor of a patch that it applies at run time to the reader's own FlyDSL checkout.

```
MIT License

Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## LLVM

[`compiler_patches/`](compiler_patches/) holds a patch to LLVM's `InlineSpiller.cpp` and a lit test. Both are derived
from [LLVM](https://github.com/llvm/llvm-project) and are offered under LLVM's terms, the Apache License 2.0 with
LLVM Exceptions. The function of the lit test is the reproducer of llvm/llvm-project#225054 as it was reduced for
llvm/llvm-project pull request 238213.

## Fira Sans and Fira Mono

The figures are set in Fira Sans and Fira Mono, whose font files are in [`docs/anim/fonts/`](docs/anim/fonts/) under
the SIL Open Font License 1.1 ([`OFL.txt`](docs/anim/fonts/OFL.txt)). Copyright (c) 2012-2015, The Mozilla Foundation
and Telefonica S.A.

## Qwen

[`benchmarks/routing/capture_routing.py`](benchmarks/routing/capture_routing.py) renders its prompts with the
tool-call wording of the chat template of Qwen3-30B-A3B, a model released under the Apache License 2.0. The
routing trace and its statistics in [`benchmarks/routing/`](benchmarks/routing/) hold expert ids that were recorded
from that model on sessions of the Hugging Face dataset `semianalysisai/swebench-cc-traces-raw`, which has no
dataset card and so no stated license; the trace holds no text and no token ids
([data card](benchmarks/routing/README.md)).
