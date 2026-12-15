# Cross-border tour scheduling visualizer

`xborder_tour_scheduling_viz.py` reads cross-border tour entry/return probability tables in either format and writes a single interactive HTML report (Plotly).

| Format | Example | Layout | Periods |
|---|---|---|---|
| `ctramp` | `input/xborder/crossBorder_tourEntryAndReturn.csv` | long: `Purpose, EntryPeriod, ReturnPeriod, Percent` | 40: 1 = 3–5 AM, 2–39 = half hours 5 AM–midnight, 40 = midnight–3 AM |
| `asim` | `src/asim/configs/crossborder/tour_scheduling_probs_new2.csv` | wide: `purpose_id`, `<entry>_<return>` columns | 48 half hours, period 1 = 12:00 AM |

The format is auto-detected. Period clock times and the 40→48 mapping follow `create_scheduling_probs_and_alts()` in `src/asim/scripts/xborder/cross_border_model.py`.

## Usage

From the repo root:

```bash
uv run xborder-scheduling-viz <file1.csv> [file2.csv ...] [options] -o outputs/report.html
```

# one table
python xborder_tour_scheduling_viz.py tour_scheduling_probs_new2.csv

# legacy vs. ActivitySim, plus the legacy table expanded to 48 periods the way
# the preprocessor does it, and a cell-by-cell diff against new2
python xborder_tour_scheduling_viz.py \
    input/xborder/crossBorder_tourEntryAndReturn.csv \
    src/asim/configs/crossborder/tour_scheduling_probs_new2.csv \
    --labels ctramp new2 --expand-legacy \
    -o xborder_scheduling.html --summary-csv xborder_scheduling_summary.csv
```

Options: `--ctramp-purposes` / `--asim-purposes` (comma lists; defaults `work,school,cargo,shop,visit,other` and `work,school,shop,visit,other`), `--asim-day-start-hour`, `--normalize-heatmaps`, `--cdn` (smaller HTML that loads plotly.js from the web).

## Report contents

- Summary table per file × purpose: probability sum, mass with return before entry, mean entry/return time, mean duration, and shares of same-period, ≤2 h, entry before 6 AM, and return after 9 PM.
- Entry-time and return-time distributions on a clock axis, as share of tours per hour (so the 2-hour and 3-hour CT-RAMP periods are comparable with half-hour periods).
- Distribution of time at destination.
- An entry × return heatmap for each file, with a dropdown to pick the purpose.
- With `--expand-legacy`: a diff heatmap and summary stats for each ASim table against the expanded legacy table.
