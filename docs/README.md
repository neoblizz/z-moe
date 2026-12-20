[Z-MoE](../README.md) / Chapters

# The chapters

| | Chapter | What it covers | Minutes | The code it explains |
|---|---|---|---|---|
| 1 | [At DeepSeek-V3's shape, the tile-centric baseline's matrix units are idle almost half the time](01-the-problem.md) | what one call computes, where the existing kernel loses its time, and the five rules we set for a replacement | 9 | [examples/04_read_a_plan.py](../examples/04_read_a_plan.py) |
| 2 | [Equal work for every workgroup, by arithmetic](02-the-idea.md) | which units of which tiles a workgroup owns, for any grid size, and what a finer grid costs | 14 | [zmoe/plan.py](../zmoe/plan.py), [zmoe/kernel/cut.py](../zmoe/kernel/cut.py) |
| 3 | [One workgroup, three products, and a sum without atomics](03-the-kernel.md) | what a workgroup executes between launch and exit, and how private partial outputs become y | 14 | [zmoe/kernel/zmoe.py](../zmoe/kernel/zmoe.py), [zmoe/sketch.py](../zmoe/sketch.py) |
| 4 | [Where the time goes: counted bytes at prefill, the tail of the cut at decode](04-where-the-time-goes.md) | why an idle workgroup is not capacity lost one for one, and where the bytes of a call go | 9 | [benchmarks/bytes/](../benchmarks/bytes/) |
| 5 | [From a torch module to one launch](05-using-it.md) | how to install it, call it from torch, and choose between the default and the fast variant | 9 | [zmoe/nn.py](../zmoe/nn.py), [examples/](../examples/) |
| 6 | [Against the baseline at its best: the table, and how it was measured](06-experiments.md) | every workload point with its wins and losses, and the method behind the numbers | 25 | [benchmarks/held.py](../benchmarks/held.py), [results/](../results/) |
| 7 | [What did not work, and why each idea failed](07-what-did-not-work.md) | sixteen ideas, each with the bound that made it look right and the measurement that stopped it | 11 | the fields of `ZMoeConfig` in [zmoe/kernel/zmoe.py](../zmoe/kernel/zmoe.py) |
| 8 | [What eight days taught us about measuring a kernel](08-what-eight-days-taught-us.md) | seven beliefs that a measurement changed, and eight rules for measuring a kernel | 8 | |
| 9 | [Reproducing every table and figure](09-reproduce.md) | the command behind each number, what it needs and how long it takes | 7 | [benchmarks/](../benchmarks/), [docs/anim/](anim/) |
| | [Glossary](glossary.md) | the words of the kernel, the device and the measurements, one or two lines each | | |

## Four ways through

- To use it: chapter 5, then the four [examples](../examples/).
- To understand the idea: chapters 1 to 3, then run [zmoe/sketch.py](../zmoe/sketch.py), the algorithm in plain torch, on your laptop.
- To judge the numbers: chapter 6, then chapter 4 and the data in [results/](../results/).
- To learn from what failed: chapter 7, then chapter 8.

---
<p align="right"><a href="../README.md">&larr; README</a> &nbsp;|&nbsp; <a href="01-the-problem.md">1. The problem &rarr;</a></p>
