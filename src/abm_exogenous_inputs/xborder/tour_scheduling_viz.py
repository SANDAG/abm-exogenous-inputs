"""
Visualize cross-border tour entry/return time-period distributions.

Reads either of the two formats used in SANDAG/ABM and writes one interactive
HTML report (Plotly):

  ctramp  input/xborder/crossBorder_tourEntryAndReturn.csv
          long format: Purpose, EntryPeriod, ReturnPeriod, Percent
          40 CT-RAMP periods: 1 = 3:00-5:00 AM, 2..39 = half hours 5:00 AM-midnight,
          40 = midnight-3:00 AM. Purposes 0..5 = work, school, cargo, shop, visit, other.

  asim    src/asim/configs/crossborder/tour_scheduling_probs_*.csv
          wide format: purpose_id, then one column per "<entry>_<return>" pair
          48 ActivitySim half-hour periods, period 1 = 12:00-12:30 AM.
          Purposes 0..4 = work, school, shop, visit, other (preprocessing.yaml).

The period/clock conventions mirror create_scheduling_probs_and_alts() in
src/asim/scripts/xborder/cross_border_model.py (CT-RAMP period k -> ASim k+9,
CT-RAMP 1 -> ASim 7-10, CT-RAMP 40 -> ASim 1-6).

Examples
--------
  # one file
  python xborder_tour_scheduling_viz.py tour_scheduling_probs_new2.csv

  # legacy vs. what ActivitySim uses, plus the legacy table run through the
  # same 40->48 expansion the preprocessor does, and a cell-by-cell diff
  python xborder_tour_scheduling_viz.py crossBorder_tourEntryAndReturn.csv \
      tour_scheduling_probs_new2.csv --labels ctramp new2 --expand-legacy \
      -o xborder_scheduling.html --summary-csv xborder_scheduling_summary.csv
"""

from __future__ import annotations

import argparse
import html
import os
import re
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go

CTRAMP_PURPOSES = ["work", "school", "cargo", "shop", "visit", "other"]
ASIM_PURPOSES = ["work", "school", "shop", "visit", "other"]
N_ASIM = 48
N_CTRAMP = 40

# ---------------------------------------------------------------------------
# Period clock definitions (minutes after midnight; may exceed 1440)
# ---------------------------------------------------------------------------


def ctramp_period_clock(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (start_minute, length_minutes) for CT-RAMP 40-period indices."""
    p = np.asarray(p)
    start = np.where(p == 1, 180, np.where(p == N_CTRAMP, 1440, 300 + (p - 2) * 30))
    length = np.where(p == 1, 120, np.where(p == N_CTRAMP, 180, 30))
    return start, length


def asim_period_clock(p: np.ndarray, day_start_min: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (start_minute, length_minutes) for ActivitySim half-hour periods."""
    p = np.asarray(p)
    return day_start_min + (p - 1) * 30, np.full(p.shape, 30)


def clock_label(minutes: float) -> str:
    m = int(round(minutes)) % 1440
    h, mm = divmod(m, 60)
    suffix = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    return f"{h12}:{mm:02d} {suffix}"


# ---------------------------------------------------------------------------
# Readers -> one tidy table: source, fmt, purpose_id, purpose, entry, ret, prob
# ---------------------------------------------------------------------------

PAIR_RE = re.compile(r"^(\d+)_(\d+)$")


def detect_format(df: pd.DataFrame) -> str:
    cols = {c.lower() for c in df.columns}
    if {"purpose", "entryperiod", "returnperiod", "percent"} <= cols:
        return "ctramp"
    if "purpose_id" in cols and sum(bool(PAIR_RE.match(str(c))) for c in df.columns) > 0:
        return "asim"
    raise ValueError(
        "Unrecognized format: expected CT-RAMP long columns "
        "(Purpose, EntryPeriod, ReturnPeriod, Percent) or ActivitySim wide "
        "columns (purpose_id, <entry>_<return>, ...)"
    )


def read_schedule(path: str, label: str, fmt: str = "auto",
                  purposes: list[str] | None = None,
                  asim_day_start_min: int = 0) -> pd.DataFrame:
    raw = pd.read_csv(path)
    fmt = detect_format(raw) if fmt == "auto" else fmt

    if fmt == "ctramp":
        ren = {c: c.lower() for c in raw.columns}
        d = raw.rename(columns=ren).rename(columns={
            "purpose": "purpose_id", "entryperiod": "entry",
            "returnperiod": "ret", "percent": "prob"})
        d = d[["purpose_id", "entry", "ret", "prob"]].copy()
        names = purposes or CTRAMP_PURPOSES
    else:
        pair_cols = [c for c in raw.columns if PAIR_RE.match(str(c))]
        d = raw[["purpose_id"] + pair_cols].melt(
            id_vars="purpose_id", var_name="pair", value_name="prob")
        ij = d["pair"].str.extract(PAIR_RE).astype(int)
        # Column "<i>_<j>": i = entry (outbound) period, j = return period.
        # (Verified: every non-zero cell in the SANDAG tables has i <= j.)
        d["entry"], d["ret"] = ij[0], ij[1]
        d = d.drop(columns="pair")
        names = purposes or ASIM_PURPOSES

    d["purpose_id"] = d["purpose_id"].astype(int)
    d["purpose"] = d["purpose_id"].map(
        lambda i: names[i] if 0 <= i < len(names) else f"purpose_{i}")
    d["source"] = label
    d["fmt"] = fmt
    return add_clock(d, asim_day_start_min)


def add_clock(d: pd.DataFrame, asim_day_start_min: int = 0) -> pd.DataFrame:
    d = d.copy()
    is_ct = (d["fmt"] == "ctramp").to_numpy()
    for col, pref in (("entry", "entry"), ("ret", "ret")):
        p = d[col].to_numpy()
        s_ct, l_ct = ctramp_period_clock(p)
        s_as, l_as = asim_period_clock(p, asim_day_start_min)
        d[f"{pref}_start"] = np.where(is_ct, s_ct, s_as)
        d[f"{pref}_len"] = np.where(is_ct, l_ct, l_as)
        d[f"{pref}_mid"] = d[f"{pref}_start"] + d[f"{pref}_len"] / 2
    d["duration_h"] = (d["ret_mid"] - d["entry_mid"]) / 60.0
    return d


# ---------------------------------------------------------------------------
# CT-RAMP 40 -> ActivitySim 48, same logic as cross_border_model.py
# ---------------------------------------------------------------------------


def _ct_to_asim_range(p: int) -> range:
    if p == 0:          # after-midnight bucket (CT-RAMP 40 recoded to 0)
        return range(1, 7)
    if p == 1:          # 3:00-5:00 AM
        return range(7, 11)
    return range(p + 9, p + 10)


def expand_ctramp_to_asim(ct: pd.DataFrame, label: str,
                          drop_purpose: str | None = "cargo",
                          asim_purposes: list[str] | None = None) -> pd.DataFrame:
    """Replicates create_scheduling_probs_and_alts(): drop cargo, force tours
    entering before midnight and returning after it to return in CT-RAMP 39,
    recode 40->0, then split each CT-RAMP cell evenly over the ASim cells it
    covers where entry <= return."""
    d = ct[["purpose", "entry", "ret", "prob"]].copy()
    if drop_purpose:
        d = d[d["purpose"] != drop_purpose]
    trunc = (d["ret"] == N_CTRAMP) & (d["entry"] < N_CTRAMP)
    d.loc[trunc, "ret"] = N_CTRAMP - 1
    d = d.replace({"entry": {N_CTRAMP: 0}, "ret": {N_CTRAMP: 0}})
    d = d.groupby(["purpose", "entry", "ret"], as_index=False)["prob"].sum()

    rows = []
    for r in d.itertuples(index=False):
        if r.prob == 0:
            continue
        cells = [(i, j) for i in _ct_to_asim_range(r.entry)
                 for j in _ct_to_asim_range(r.ret) if i <= j]
        if not cells:
            print(f"warning: {label}: {r.purpose} CT-RAMP cell "
                  f"({r.entry},{r.ret}) prob={r.prob:.4g} has no valid ASim cell",
                  file=sys.stderr)
            continue
        share = r.prob / len(cells)
        rows.extend((r.purpose, i, j, share) for i, j in cells)

    out = pd.DataFrame(rows, columns=["purpose", "entry", "ret", "prob"])
    out = out.groupby(["purpose", "entry", "ret"], as_index=False)["prob"].sum()
    names = asim_purposes or ASIM_PURPOSES
    out["purpose_id"] = out["purpose"].map(
        {n: i for i, n in enumerate(names)}).fillna(-1).astype(int)
    out["source"] = label
    out["fmt"] = "asim"
    return add_clock(out)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def _wmean(x, w):
    return float(np.average(x, weights=w)) if w.sum() > 0 else np.nan


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (src, purp), g in d.groupby(["source", "purpose"], sort=False):
        w = g["prob"]
        tot = w.sum()
        out.append({
            "source": src,
            "purpose": purp,
            "periods": "40 (CT-RAMP)" if g["fmt"].iat[0] == "ctramp" else "48 (ASim)",
            "prob_sum": tot,
            "nonzero_cells": int((w > 0).sum()),
            "mass_return_before_entry": w[g["ret"] < g["entry"]].sum(),
            "mean_entry": clock_label(_wmean(g["entry_mid"], w)),
            "mean_return": clock_label(_wmean(g["ret_mid"], w)),
            "mean_duration_h": _wmean(g["duration_h"], w),
            "share_same_period": w[g["ret"] == g["entry"]].sum() / tot if tot else np.nan,
            "share_duration_le_2h": w[g["duration_h"] <= 2].sum() / tot if tot else np.nan,
            "share_entry_before_6am": w[g["entry_mid"] < 360].sum() / tot if tot else np.nan,
            "share_return_after_9pm": w[g["ret_mid"] >= 1260].sum() / tot if tot else np.nan,
        })
    return pd.DataFrame(out)


def marginal_density(g: pd.DataFrame, which: str) -> tuple[list, list]:
    """Step-line x/y (hours after midnight, probability per hour) for one
    purpose/source; dividing by period length puts 2- and 3-hour CT-RAMP
    periods on the same footing as half-hour ones."""
    m = (g.groupby([f"{which}_start", f"{which}_len"])["prob"].sum()
          .reset_index().sort_values(f"{which}_start"))
    tot = m["prob"].sum()
    xs = list(m[f"{which}_start"] / 60)
    ys = list((m["prob"] / tot) / (m[f"{which}_len"] / 60)) if tot else [0] * len(m)
    last = m.iloc[-1]
    xs.append((last[f"{which}_start"] + last[f"{which}_len"]) / 60)
    ys.append(ys[-1])
    return xs, ys


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

PALETTE = ["#2a6fdb", "#e0782b", "#2f9e6e", "#b4469b", "#8a6d1f", "#5a5a5a"]
HOUR_TICKS = dict(tickmode="array", tickvals=list(range(0, 28, 3)),
                  ticktext=[clock_label(h * 60) for h in range(0, 28, 3)])


def _purposes_in_order(d: pd.DataFrame) -> list[str]:
    order = list(dict.fromkeys(CTRAMP_PURPOSES + ASIM_PURPOSES))
    present = list(dict.fromkeys(d["purpose"]))
    return [p for p in order if p in present] + [p for p in present if p not in order]


def _period_ticks(fmt: str) -> list[str]:
    if fmt == "ctramp":
        s, ln = ctramp_period_clock(np.arange(1, N_CTRAMP + 1))
    else:
        s, ln = asim_period_clock(np.arange(1, N_ASIM + 1))
    n = len(s)
    return [f"{i + 1} ({clock_label(s[i])}–{clock_label(s[i] + ln[i])})" for i in range(n)]


def heatmap_figure(d: pd.DataFrame, source: str, normalize: bool) -> go.Figure:
    g_all = d[d["source"] == source]
    fmt = g_all["fmt"].iat[0]
    n = N_CTRAMP if fmt == "ctramp" else N_ASIM
    ticks = _period_ticks(fmt)
    purposes = _purposes_in_order(g_all)
    fig = go.Figure()
    for k, purp in enumerate(purposes):
        g = g_all[g_all["purpose"] == purp]
        z = np.full((n, n), np.nan)
        for e, r, p in g[["entry", "ret", "prob"]].itertuples(index=False):
            if 1 <= e <= n and 1 <= r <= n:
                z[r - 1, e - 1] = p
        if normalize and np.nansum(z) > 0:
            z = z / np.nansum(z)
        zplot = np.where(z > 0, z, np.nan)  # blank out zeros so structure shows
        fig.add_trace(go.Heatmap(
            z=zplot, x=ticks, y=ticks,
            hovertemplate="entry %{x}<br>return %{y}"
                          "<br>prob %{z:.4%}<extra>" + html.escape(purp) + "</extra>",
            colorscale="Viridis", visible=(k == 0), colorbar=dict(tickformat=".1%")))
    fig.add_trace(go.Scatter(x=[ticks[0], ticks[-1]], y=[ticks[0], ticks[-1]], mode="lines", showlegend=False,
                             line=dict(color="rgba(120,120,120,.6)", dash="dot"),
                             hoverinfo="skip"))
    buttons = [dict(label=p, method="update",
                    args=[{"visible": [i == k for i in range(len(purposes))] + [True]}])
               for k, p in enumerate(purposes)]
    idx = range(0, n, 4) if fmt == "asim" else [0] + list(range(1, n, 4)) + [n - 1]
    tv = [ticks[i] for i in idx]
    tt = [ticks[i].split(" (")[0] + " · " + ticks[i].split("(")[1].split("–")[0] for i in idx]
    fig.update_layout(
        title=f"{source}: entry × return period ({'48 ASim' if fmt == 'asim' else '40 CT-RAMP'} periods)",
        updatemenus=[dict(buttons=buttons, direction="down", x=1, xanchor="right",
                          y=1.08, yanchor="bottom")],
        xaxis=dict(title="entry period", type="category", tickvals=tv, ticktext=tt, tickangle=-45),
        yaxis=dict(title="return period", type="category", tickvals=tv, ticktext=tt,
                   automargin=True),
        height=760, margin=dict(t=90))
    return fig


def marginal_figure(d: pd.DataFrame, which: str) -> go.Figure:
    purposes = _purposes_in_order(d)
    sources = list(dict.fromkeys(d["source"]))
    fig = go.Figure()
    for k, purp in enumerate(purposes):
        for s_i, src in enumerate(sources):
            g = d[(d["source"] == src) & (d["purpose"] == purp)]
            if g.empty or g["prob"].sum() == 0:
                fig.add_trace(go.Scatter(x=[], y=[], name=src, visible=(k == 0)))
                continue
            xs, ys = marginal_density(g, which)
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", name=src, visible=(k == 0), line_shape="hv",
                line=dict(color=PALETTE[s_i % len(PALETTE)], width=2,
                          dash="dot" if "→" in src else "solid"),
                hovertemplate="%{y:.1%} per hour<extra>" + html.escape(src) + "</extra>"))
    ns = len(sources)
    buttons = [dict(label=p, method="update",
                    args=[{"visible": [i // ns == k for i in range(ns * len(purposes))]}])
               for k, p in enumerate(purposes)]
    label = "Border entry (outbound) time" if which == "entry" else "Return time"
    fig.update_layout(
        title=f"{label} — share of tours per hour of clock time",
        updatemenus=[dict(buttons=buttons, direction="down", x=1, xanchor="right",
                          y=1.12, yanchor="bottom")],
        xaxis=dict(title="time of day", range=[0, 27], **HOUR_TICKS),
        yaxis=dict(title="share of tours per hour", tickformat=".0%", rangemode="tozero"),
        height=430, margin=dict(t=100), hovermode="x unified")
    return fig


def duration_figure(d: pd.DataFrame) -> go.Figure:
    purposes = _purposes_in_order(d)
    sources = list(dict.fromkeys(d["source"]))
    fig = go.Figure()
    for k, purp in enumerate(purposes):
        for s_i, src in enumerate(sources):
            g = d[(d["source"] == src) & (d["purpose"] == purp)]
            tot = g["prob"].sum()
            if g.empty or tot == 0:
                fig.add_trace(go.Bar(x=[], y=[], name=src, visible=(k == 0)))
                continue
            b = (g.assign(bin=(g["duration_h"] * 2).round() / 2)
                  .groupby("bin")["prob"].sum() / tot)
            fig.add_trace(go.Bar(
                x=b.index, y=b.values, name=src, visible=(k == 0),
                marker_color=PALETTE[s_i % len(PALETTE)], opacity=0.75,
                hovertemplate="%{x} h: %{y:.2%}<extra>" + html.escape(src) + "</extra>"))
    ns = len(sources)
    buttons = [dict(label=p, method="update",
                    args=[{"visible": [i // ns == k for i in range(ns * len(purposes))]}])
               for k, p in enumerate(purposes)]
    fig.update_layout(
        title="Time at destination (return − entry, period midpoints, 30-min bins)",
        barmode="overlay",
        updatemenus=[dict(buttons=buttons, direction="down", x=1, xanchor="right",
                          y=1.12, yanchor="bottom")],
        xaxis=dict(title="hours", dtick=2), yaxis=dict(title="share of tours", tickformat=".0%"),
        height=430, margin=dict(t=100))
    return fig


def diff_figure(a: pd.DataFrame, b: pd.DataFrame, la: str, lb: str) -> tuple[go.Figure, pd.DataFrame]:
    """Cell-by-cell difference b - a for two 48-period tables, by purpose."""
    key = ["purpose", "entry", "ret"]
    m = (a.groupby(key)["prob"].sum().rename("a").to_frame()
         .join(b.groupby(key)["prob"].sum().rename("b"), how="outer").fillna(0)
         .reset_index())
    m["diff"] = m["b"] - m["a"]
    purposes = _purposes_in_order(m)
    stats = (m.groupby("purpose")
              .apply(lambda g: pd.Series({
                  "total_abs_diff": g["diff"].abs().sum(),
                  "half_L1 (share of tours moved)": g["diff"].abs().sum() / 2,
                  "max_cell_abs_diff": g["diff"].abs().max(),
                  "cells_changed(>1e-6)": int((g["diff"].abs() > 1e-6).sum())}),
                     include_groups=False)
              .reindex(purposes).reset_index())
    ticks = _period_ticks("asim")
    fig = go.Figure()
    for k, purp in enumerate(purposes):
        g = m[m["purpose"] == purp]
        z = np.full((N_ASIM, N_ASIM), np.nan)
        for e, r, v in g[["entry", "ret", "diff"]].itertuples(index=False):
            if abs(v) > 1e-9:
                z[r - 1, e - 1] = v
        lim = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 1
        fig.add_trace(go.Heatmap(
            z=z, x=ticks, y=ticks,
            zmin=-lim, zmax=lim, colorscale="RdBu", reversescale=True,
            hovertemplate="entry %{x}<br>return %{y}"
                          "<br>Δ %{z:+.4%}<extra>" + html.escape(purp) + "</extra>",
            visible=(k == 0), colorbar=dict(tickformat="+.2%")))
    buttons = [dict(label=p, method="update",
                    args=[{"visible": [i == k for i in range(len(purposes))]}])
               for k, p in enumerate(purposes)]
    tv = [ticks[i] for i in range(0, N_ASIM, 4)]
    tt = [t.split(" (")[0] + " · " + t.split("(")[1].split("–")[0] for t in tv]
    fig.update_layout(
        title=f"Δ probability: {lb} − {la} (red = more in {lb})",
        updatemenus=[dict(buttons=buttons, direction="down", x=1, xanchor="right",
                          y=1.08, yanchor="bottom")],
        xaxis=dict(title="entry period", type="category", tickvals=tv, ticktext=tt, tickangle=-45),
        yaxis=dict(title="return period", type="category", tickvals=tv, ticktext=tt,
                   automargin=True),
        height=760, margin=dict(t=90))
    return fig, stats


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0 auto;
max-width:1150px;padding:16px;color:#1d1d1f;background:#fff}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2.2rem;border-bottom:1px solid #ddd;padding-bottom:4px}
p.note{color:#555;font-size:.9rem;max-width:70ch}
table{border-collapse:collapse;font-size:.82rem;margin:8px 0;display:block;overflow-x:auto}
th,td{border:1px solid #ddd;padding:4px 7px;text-align:right;white-space:nowrap}
th{background:#f4f4f6}td:first-child,td:nth-child(2){text-align:left}
"""


def _fmt_table(df: pd.DataFrame) -> str:
    fm = {}
    for c in df.columns:
        if c.startswith("share") or c in ("prob_sum", "mass_return_before_entry") \
                or "diff" in c or "L1" in c:
            fm[c] = lambda v: f"{v:.2%}" if pd.notna(v) else ""
        elif c == "mean_duration_h":
            fm[c] = lambda v: f"{v:.2f}"
    return df.to_html(index=False, formatters=fm, border=0, escape=True)


def build_report(d: pd.DataFrame, out: str, diffs: list, normalize_heatmaps: bool,
                 inputs: list[tuple[str, str, str]], embed_js: bool) -> None:
    summary = summarize(d)
    figs: list[tuple[str, str | None, go.Figure | str]] = []

    figs.append(("Summary", "Probabilities should sum to 100% per purpose and "
                 "carry no mass where return precedes entry. Means use period midpoints.",
                 _fmt_table(summary)))
    figs.append(("Entry time", "Densities are per hour of clock time, so the 2-hour "
                 "(3–5 AM) and 3-hour (after-midnight) CT-RAMP periods are comparable "
                 "with half-hour periods. Use the dropdown to switch purpose.",
                 marginal_figure(d, "entry")))
    figs.append(("Return time", None, marginal_figure(d, "ret")))
    figs.append(("Duration", None, duration_figure(d)))
    for src in dict.fromkeys(d["source"]):
        figs.append((f"Joint distribution — {src}",
                     "Zero cells are blank; dotted line is entry = return.",
                     heatmap_figure(d, src, normalize_heatmaps)))
    for la, lb, fig, stats in diffs:
        figs.append((f"Difference — {lb} vs {la}",
                     "half_L1 is the share of tours that would have to move to a "
                     "different entry/return cell to turn one table into the other.",
                     _fmt_table(stats)))
        figs.append(("", None, fig))

    parts = [f"<!doctype html><html><head><meta charset='utf-8'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Cross-border tour scheduling</title><style>{CSS}</style></head><body>",
             "<h1>Cross-border tour entry &amp; return distributions</h1>",
             "<p class='note'>Inputs: " + "; ".join(
                 f"<b>{html.escape(l)}</b> = {html.escape(os.path.basename(p))} ({f})"
                 for l, p, f in inputs) + "</p>"]
    first = True
    for title, note, obj in figs:
        if title:
            parts.append(f"<h2>{html.escape(title)}</h2>")
        if note:
            parts.append(f"<p class='note'>{note}</p>")
        if isinstance(obj, str):
            parts.append(obj)
        else:
            inc = (True if embed_js else "cdn") if first else False
            parts.append(obj.to_html(full_html=False, include_plotlyjs=inc,
                                     config={"displaylogo": False}))
            first = False
    parts.append("</body></html>")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="scheduling CSV(s), either format")
    ap.add_argument("--labels", nargs="+", help="display label per file (default: file stem)")
    ap.add_argument("--format", choices=["auto", "ctramp", "asim"], default="auto")
    ap.add_argument("--ctramp-purposes", default=",".join(CTRAMP_PURPOSES),
                    help="comma list for CT-RAMP purpose ids 0..n")
    ap.add_argument("--asim-purposes", default=",".join(ASIM_PURPOSES),
                    help="comma list for ASim purpose_id 0..n (preprocessing.yaml tours.purpose_ids)")
    ap.add_argument("--asim-day-start-hour", type=float, default=0.0,
                    help="clock hour at which ASim period 1 starts (default 0 = midnight, "
                         "matching cross_border_model.py)")
    ap.add_argument("--expand-legacy", action="store_true",
                    help="also show each CT-RAMP file expanded to 48 periods the way "
                         "cross_border_model.py does, and diff it against each ASim file")
    ap.add_argument("--normalize-heatmaps", action="store_true",
                    help="rescale each purpose heatmap to sum to 1")
    ap.add_argument("--cdn", action="store_true",
                    help="load plotly.js from CDN instead of embedding (smaller file, needs internet)")
    ap.add_argument("-o", "--out", default="xborder_tour_scheduling.html")
    ap.add_argument("--summary-csv", help="also write the summary table to this CSV")
    a = ap.parse_args(argv)

    labels = a.labels or [os.path.splitext(os.path.basename(f))[0] for f in a.files]
    if len(labels) != len(a.files):
        ap.error("--labels must have one entry per file")
    ct_names = [s.strip() for s in a.ctramp_purposes.split(",")]
    as_names = [s.strip() for s in a.asim_purposes.split(",")]
    day0 = int(round(a.asim_day_start_hour * 60))

    frames, inputs = [], []
    for path, lab in zip(a.files, labels):
        raw_fmt = detect_format(pd.read_csv(path, nrows=5)) if a.format == "auto" else a.format
        names = ct_names if raw_fmt == "ctramp" else as_names
        frames.append(read_schedule(path, lab, raw_fmt, names, day0))
        inputs.append((lab, path, raw_fmt))

    diffs = []
    if a.expand_legacy:
        asim_frames = [f for f in frames if f["fmt"].iat[0] == "asim"]
        for f in [f for f in frames if f["fmt"].iat[0] == "ctramp"]:
            lab = f"{f['source'].iat[0]} → 48"
            ex = expand_ctramp_to_asim(f, lab, asim_purposes=as_names)
            frames.append(ex)
            for af in asim_frames:
                fig, stats = diff_figure(ex, af, lab, af["source"].iat[0])
                diffs.append((lab, af["source"].iat[0], fig, stats))

    d = pd.concat(frames, ignore_index=True)
    build_report(d, a.out, diffs, a.normalize_heatmaps, inputs, embed_js=not a.cdn)
    summ = summarize(d)
    if a.summary_csv:
        summ.to_csv(a.summary_csv, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summ[["source", "purpose", "prob_sum", "mean_entry", "mean_return",
                    "mean_duration_h", "share_same_period"]].to_string(index=False))
    for la, lb, _, stats in diffs:
        print(f"\n{lb} vs {la}:")
        print(stats.to_string(index=False))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
