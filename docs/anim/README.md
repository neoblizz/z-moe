# The drawings

Every figure in `docs/fig/` is drawn by one script here, from the planner's own numbers or from the data in
`results/`. Nothing is drawn by hand and no number is typed into a frame: each script recomputes what it shows and
stops on a difference. From the repository root, after `pip install -e ".[figures]"`:

    python3 docs/anim/schedule.py      # docs/fig/schedule.gif and schedule.png

| script | figure | drawn from |
|---|---|---|
| `schedule.py` | `schedule.gif`: six unequal tiles under two schedules | the planner |
| `cut.py` | `cut.gif`: flatten the tiles, cut by arithmetic | the planner |
| `grid.py` | `grid.gif`: the same line for 6, 8, 12 and 256 workgroups | the planner |
| `words.py` | `words.png`: tile, unit, piece, slab, reducer | the planner |
| `cost_line.py` | `cost-line.png`: cuts on the cost line, and the one that snaps | the planner |
| `real_plans.py` | `real-plans.png`: two recorded decode calls as plans | `results/plans_decode.json` |
| `unit.py` | `unit.gif`: one piece, three products | the planner, `results/passes_one_wavefront.csv` |
| `matrix_slots.py` | `matrix-slots.png`: one wavefront's passes in ticks, one matrix unit of each kernel over 216 slots | `results/passes_one_wavefront.csv`, `mfma_slots.csv` |
| `reduce.py` | `reduce.gif`: private slabs, plain flags, a sum in a fixed order | the planner |
| `bubbles.py` | `bubbles.gif`: the matrix units of both kernels over one call | `results/matrix_units.npz` |
| `in_step.py` | `in-step.gif`: two tiles of one expert in and out of step | `results/in_step_expert.csv`, `bytes.csv` |
| `launch_timeline.py` | `launch-timeline.png`: 256 launch ids of one call | `results/launch_timeline_m576.csv` |
| `bytes.py` | `bytes.png`: counted bytes per call | `results/bytes.csv` |
| `decode_account.py` | `decode-account.png`: the decode gap, term by term | `results/decode_account.csv` |
| `results.py` | `results.png`: every standard point against the baseline; `n.c.` where a ratio is not counted | `results/table_of_record.csv` |
| `reading.py` | `reading.gif`: how to read that chart | `results/table_of_record.csv` |
| `calibration.py` | `calibration.png`: what a trace draws and what the matrix unit does | `results/trace_calibration.csv` |
| `grid_sweep.py` | `grid-sweep.png`: time against grid size | `results/grid_sweep.csv` |

The scripts need Pillow 10 with raqm and no GPU. `style.py` holds the look: colors by role, type, sizes, timing.
`engine.py` draws: rectangles, rules and text on the pixel grid, frames with durations, GIF and PNG. `fonts/` holds
Fira Sans and Fira Mono with their license. `check_numbers.py` recomputes the numbers of `schedule.py` and `cut.py`;
every other script carries its own `check()`. Frame 0 of a GIF is the finished picture, and the PNG next to it is
that frame, so a figure reads the same with motion switched off.
