"""Render the two documentation figures from the audited December benchmark."""

import csv
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ASSETS = Path(__file__).resolve().parents[1] / "docs/assets/benchmarks"
MODELS = ("linear", "logistic", "poisson")
SAMPLES = (1000, 10000, 100000, 1000000, 10000000)
LABELS = ("1k", "10k", "100k", "1M", "10M")
STYLES = {
    "scipy": ("SciPy", "#3D5AC4", "o", "-"),
    "statsmodels": ("statsmodels", "#047761", "s", (0, (4, 1.7))),
    "pyensmallen": ("ensmallen", "#873799", "^", (0, (1.3, 1.3))),
    "crabbymetrics": ("CrabbyMetrics", "#CB471B", "D", "-"),
}
INK, MUTED, ALERT = "#142A3B", "#485F70", "#AD301F"


def read_cells():
    cells = {}
    with (ASSETS / "cells.csv").open() as source:
        for row in csv.DictReader(source):
            key = row["model"], int(row["k"]), int(row["n"]), row["library"]
            kept = int(row["kept"])
            seconds = float(row["median_seconds"] or "nan")
            if key in cells or int(row["attempted"]) != 20 or not 0 <= kept <= 20:
                raise ValueError(f"Invalid cell: {key}")
            if kept and not (np.isfinite(seconds) and seconds > 0):
                raise ValueError(f"Missing or invalid time: {key}")
            if not kept and row["median_seconds"]:
                raise ValueError(f"Invalid median: {key}")
            cells[key] = (seconds, kept)
    if set(cells) != set(product(MODELS, (5, 20), SAMPLES, STYLES)):
        raise ValueError("Incomplete benchmark grid")
    return cells


def duration(seconds):
    if not np.isfinite(seconds):
        return "—"
    if seconds < .001:
        return f"{seconds * 1e6:.0f} µs"
    if seconds < 1:
        ms = seconds * 1000
        decimals = 2 if ms < 10 else 1 if ms < 100 else 0
        return f"{ms:.{decimals}f} ms"
    return f"{seconds:.2f} s"


def panels(fig, cells, bottoms, height):
    for k, bottom in zip((5, 20), bottoms):
        fig.text(.026, bottom + height / 2, f"k = {k}", ha="center", va="center",
                 rotation=90, weight="bold", fontsize=16)
        for column, model in enumerate(MODELS):
            ax = fig.add_axes([.128 + column * .289, bottom, .268, height])
            if k == 5:
                ax.set_title(model.capitalize(), fontsize=16, weight="bold", pad=10)
            ax.tick_params(length=0, pad=6, labelsize=11)
            ax.spines[:].set_visible(False)
            records = [[cells[model, k, n, lib] for n in SAMPLES] for lib in STYLES]
            seconds, counts = np.asarray(records).transpose(2, 0, 1)
            yield ax, f"{model}-{k}", column == 0, seconds, counts.astype(int)


def runtime_grid(cells):
    fig = plt.figure(figsize=(15, 10.8))
    fig.text(.025, .947, "How long does a regression take?", fontsize=23, weight="bold")
    fig.text(.025, .908, "Median time per fit by sample size. Both axes use log scales.",
             fontsize=13, color=MUTED)
    styles = [
        dict(label=name, color=color, marker=marker, ls=line, lw=2.15,
             ms=6.5, markeredgecolor="white", markeredgewidth=.75)
        for name, color, marker, line in STYLES.values()
    ]
    fig.legend(handles=[Line2D([], [], **s) for s in styles], ncol=4, frameon=False,
               loc="center right", bbox_to_anchor=(.985, .956), fontsize=11,
               handlelength=2, columnspacing=1.25, handletextpad=.5)
    for ax, panel, left, times, counts in panels(fig, cells, (.63, .218), .222):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(10**2.5, 10**7.5)
        ax.set_ylim(7.6e-5, 145)
        ax.set_xticks(SAMPLES, LABELS)
        ticks = 10. ** np.arange(-4, 3)
        labels = ["100 µs", "1 ms", "10 ms", "100 ms", "1 s", "10 s", "100 s"]
        ax.set_yticks(ticks, labels if left else [])
        ax.minorticks_off()
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE4E9", lw=.85)
        ax.grid(axis="x", color="#DCE4E9", lw=.7, alpha=.5)
        # Compare unrounded medians. Missing cells cannot win, exact ties share bold.
        best = np.fmin.reduce(times, axis=0)
        for i, (lib, style) in enumerate(zip(STYLES, styles)):
            ax.plot(SAMPLES, times[i], **style)
            thin = (counts[i] > 0) & (counts[i] < 10)
            ax.plot(np.array(SAMPLES)[thin], times[i, thin], marker=style["marker"],
                    ms=6.5, mfc="white", mec=style["color"], mew=1.6, ls="none", zorder=4)
            y = -.225 - i * .093
            if left:
                ax.text(-.025, y, style["label"], transform=ax.transAxes,
                        ha="right", va="center", color=style["color"], fontsize=10.8)
            for j, n in enumerate(SAMPLES):
                t = times[i, j]
                fastest = t == best[j]
                partial = counts[i, j] < 20
                ax.text(n, y, duration(t), transform=ax.get_xaxis_transform(),
                        gid=f"time-{panel}-{n}-{lib}", ha="center", va="center",
                        color=ALERT if partial else INK if fastest else MUTED,
                        fontsize=10.3, weight="bold" if fastest else "normal",
                        bbox=dict(fc="#FFF0EB", ec="none", pad=1.7) if partial else None)
    fig.add_artist(Line2D([.025, .975], [.081, .081], color="#CCD9E1"))
    fig.text(.025, .048, "Bold marks the fastest median in each column.", weight="bold", fontsize=12)
    fig.text(.45, .048, "Red marks results with fewer than 20 usable fits.", color=ALERT, fontsize=12)
    fig.text(.025, .019, "Hollow markers have fewer than 10 usable fits. A dash means no fit passed the checks.",
             color=MUTED, fontsize=11)
    return fig


def pass_grid(cells):
    fig = plt.figure(figsize=(15, 7.9))
    fig.text(.025, .928, "How often did a fit pass the checks?", fontsize=23, weight="bold")
    fig.text(.025, .871, "Share of 20 simulated datasets per setting. Each tile shows the percentage and number of fits used for the median.",
             fontsize=13, color=MUTED)
    # Keep perfect cells neutral so even a single exclusion stands out.
    for ax, panel, left, _, counts in panels(fig, cells, (.514, .111), .266):
        ax.set(xlim=(0, 5), ylim=(4, 0))
        ax.set_xticks(np.arange(5) + .5, LABELS)
        names = [s[0] for s in STYLES.values()]
        ax.set_yticks(np.arange(4) + .5, names if left else [])
        for i, lib in enumerate(STYLES):
            for j, n in enumerate(SAMPLES):
                kept = counts[i, j]
                share = kept / 20
                fill = "#EAF1F5" if kept == 20 else plt.cm.OrRd(.18 + .78 * (1 - share))
                ax.add_patch(Rectangle((j, i), 1, 1, fc=fill, ec="white", lw=2))
                dark = kept <= 9
                ax.text(j + .5, i + .405, f"{share:.0%}", gid=f"rate-{panel}-{n}-{lib}",
                        ha="center", va="center", fontsize=13, color="white" if dark else INK)
                ax.text(j + .5, i + .76, f"{kept} / 20", gid=f"count-{panel}-{n}-{lib}",
                        ha="center", va="center", fontsize=9,
                        color="white" if dark else MUTED if kept == 20 else INK)
    fig.text(.025, .022, "Sample size runs from 1,000 to 10 million rows. Darker red means more fits were excluded.",
             color=MUTED, fontsize=11.5)
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "text.color": INK,
                         "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "svg.hashsalt": "pyensmallen", "svg.fonttype": "none"})
    data = read_cells()
    for filename, draw in [("runtime-grid.svg", runtime_grid), ("fit-rates.svg", pass_grid)]:
        path = ASSETS / filename
        fig = draw(data)
        fig.savefig(path, metadata={"Date": None})
        plt.close(fig)
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
