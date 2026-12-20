[Z-MoE](../README.md) / Documentation

# Documentation

| | Chapter | Topics | Reading Time | Code |
|---|---|---|---|---|
| 1 | [The Problem](01-the-problem.md) | the computation of one call, the idle matrix units of the baseline kernel, and the five rules that we set for a replacement | 11 min | [examples/04_read_a_plan.py](../examples/04_read_a_plan.py) |
| 2 | [The Idea](02-the-idea.md) | the units of each tile that a workgroup owns, for any grid size, and the cost of a finer grid | 17 min | [zmoe/plan.py](../zmoe/plan.py), [zmoe/kernel/cut.py](../zmoe/kernel/cut.py) |
| 3 | [The Kernel](03-the-kernel.md) | the work of a workgroup between launch and exit, and the reduction of the private partial outputs into y | 16 min | [zmoe/kernel/compute.py](../zmoe/kernel/compute.py), [zmoe/sketch.py](../zmoe/sketch.py) |
| 4 | [Where the Time Goes](04-where-the-time-goes.md) | the memory stream that the workgroups share, the bytes that a call moves through it, and the gap to the baseline at decode | 11 min | [benchmarks/bytes/](../benchmarks/bytes/) |
| 5 | [Using Z-MoE from PyTorch](05-using-it.md) | installation, the call from torch, and the choice between the default and the fast variant | 11 min | [zmoe/nn.py](../zmoe/nn.py), [examples/](../examples/) |
| 6 | [Experiments](06-experiments.md) | every workload point against the baseline at its best configuration, the wins as well as the losses, and the measurement method | 29 min | [benchmarks/held.py](../benchmarks/held.py), [results/](../results/) |
| 7 | [What Did Not Work](07-what-did-not-work.md) | sixteen ideas that we dropped, with the bound that motivated each one and the measurement that stopped it | 13 min | the fields of `ZMoeConfig` in [zmoe/kernel/config.py](../zmoe/kernel/config.py) |
| 8 | [Lessons Learned](08-lessons-learned.md) | seven things that we got wrong, and eight measurement practices | 10 min | |
| 9 | [Reproducing the Results](09-reproduce.md) | the command behind every table and figure, its requirements and its run time | 8 min | [benchmarks/](../benchmarks/), [docs/anim/](anim/) |
| | [Glossary](glossary.md) | the terms of the kernel, the device and the measurements, in one or two lines each | | |

## Reading Guide

- To use Z-MoE, read chapter 5 and then go through the four [examples](../examples/).
- To understand the idea, read chapters 1 to 3 and then run [zmoe/sketch.py](../zmoe/sketch.py), the algorithm in plain torch, on your laptop.
- To judge the numbers, read chapter 6 and then chapter 4, and look at the data in [results/](../results/).
- To learn from what failed, read chapter 7 and then chapter 8.

---
<p align="right"><a href="../README.md">&larr; README</a> &nbsp;|&nbsp; <a href="01-the-problem.md">1. The Problem &rarr;</a></p>
