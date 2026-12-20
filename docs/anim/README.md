# Figures

Every figure in `docs/fig/` is drawn by one script in this directory, from the planner's own numbers or
from the data in `results/`. No figure is drawn by hand and no number is typed into a frame. Each script
recomputes what it shows and stops if the two differ. To draw a figure, run its script from the repository
root after `pip install -e ".[figures]"`:

    python3 docs/anim/schedule.py      # docs/fig/schedule.gif and schedule.png

| Script | Figure | Source |
|---|---|---|
| `schedule.py` | `schedule.gif`: six unequal tiles under two schedules | the planner |
| `cut.py` | `cut.gif`: the tiles laid on one line and the line cut by arithmetic | the planner |
| `grid.py` | `grid.gif`: the same line for 6, 8, 12 and 256 workgroups | the planner |
| `words.py` | `words.png`: tile, unit, piece, slab and reducer on one plan | the planner |
| `cost_line.py` | `cost-line.png`: the cuts on the cost line, one of which snaps to a tile boundary | the planner |
| `real_plans.py` | `real-plans.png`: the plans of two recorded decode calls | `results/plans_decode.json` |
| `unit.py` | `unit.gif`: the three products of one piece | the planner, `results/passes_one_wavefront.csv` |
| `matrix_slots.py` | `matrix-slots.png`: one wavefront's passes in ticks, one matrix unit of each kernel over 216 slots | `results/passes_one_wavefront.csv`, `mfma_slots.csv` |
| `reduce.py` | `reduce.gif`: the private slabs, the plain flags and the sum in a fixed order | the planner |
| `bubbles.py` | `bubbles.gif`: the matrix units of both kernels over one call | `results/matrix_units.npz` |
| `in_step.py` | `in-step.gif`: two tiles of one expert in and out of step | `results/in_step_expert.csv`, `bytes.csv` |
| `launch_timeline.py` | `launch-timeline.png`: 256 launch ids of one call | `results/launch_timeline_m576.csv` |
| `bytes.py` | `bytes.png`: counted bytes per call | `results/bytes.csv` |
| `decode_account.py` | `decode-account.png`: the decode gap split into its terms | `results/decode_account.csv` |
| `results.py` | `results.png`: every standard point against the baseline, with `n.c.` where a ratio is not counted | `results/table_of_record.csv` |
| `reading.py` | `reading.gif`: how to read that chart | `results/table_of_record.csv` |
| `calibration.py` | `calibration.png`: the share of ticks that a trace draws as STALL next to the busy share of the matrix unit | `results/trace_calibration.csv` |
| `grid_sweep.py` | `grid-sweep.png`: time against grid size | `results/grid_sweep.csv` |

The scripts need Pillow 10 with raqm and do not need a GPU. `style.py` defines the look of the figures, that is, the
colors by role, the type, the sizes and the timing. `engine.py` draws rectangles, rules and
text on the pixel grid, collects frames with their durations and writes GIF and PNG files. `fonts/` holds Fira Sans and
Fira Mono with their license. `check_numbers.py` recomputes the numbers of `schedule.py` and `cut.py`, and every other
script carries its own `check()`. Frame 0 of a GIF is the finished picture and the PNG next to it is that frame, so a
figure reads the same with motion switched off.
