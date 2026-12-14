"""Generate thesis figures from the packaged result CSVs.

Visualization only: reads finished result files under ``results/`` and writes
PDF figures into ``generated_results/figures/``. No experiment logic or model
fitting is run.

Run from the repository root:
    .venv/bin/python ml/thesis_figures.py
"""
from pathlib import Path

import matplotlib
from matplotlib.patches import FancyBboxPatch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path("results")
OUT = Path("generated_results/figures")

STYLE = {
    "figure.figsize": (7.0, 4.2),
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "savefig.bbox": "tight",
}
BLUE = "#2b5f8a"
ORANGE = "#c96a2b"
GRAY = "#7a7a7a"
GREEN = "#3a7d44"
RED = "#a33b3b"
LIGHT_BLUE = "#eaf1f7"
LIGHT_ORANGE = "#f8eee7"
LIGHT_GREEN = "#eaf3ec"
LIGHT_GRAY = "#f2f2f2"


def save(fig: plt.Figure, name: str) -> None:
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def diagram_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str = LIGHT_BLUE,
    edgecolor: str = BLUE,
    fontsize: float = 8.5,
    linewidth: float = 1.1,
) -> None:
    """Draw one consistently styled box in axes coordinates."""
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        linespacing=1.25,
    )


def diagram_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = GRAY,
    linewidth: float = 1.2,
) -> None:
    """Draw a simple directional connector in axes coordinates."""
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "->",
            "color": color,
            "lw": linewidth,
            "shrinkA": 2,
            "shrinkB": 2,
        },
    )


def fig_public_timeline() -> None:
    """Public information boundary and the two return estimands."""
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.axis("off")

    trade_x, filing_x, entry_x, exit_x = 0.23, 0.43, 0.66, 0.90
    ax.axvspan(0.02, filing_x, ymin=0.12, ymax=0.88, color=LIGHT_GRAY, zorder=0)
    ax.axvspan(filing_x, entry_x, ymin=0.12, ymax=0.88, color=LIGHT_ORANGE, zorder=0)
    ax.axvspan(entry_x, 0.97, ymin=0.12, ymax=0.88, color=LIGHT_GREEN, zorder=0)

    ax.text(
        (0.02 + filing_x) / 2,
        0.95,
        "Disclosure not yet public",
        ha="center",
        fontsize=8.7,
        color=GRAY,
    )
    ax.text(
        (filing_x + entry_x) / 2,
        0.95,
        "Public decision period",
        ha="center",
        fontsize=8.7,
        color="#8a4d25",
    )
    ax.text(
        (entry_x + 0.97) / 2,
        0.95,
        "Future outcome, unknown at prediction",
        ha="center",
        fontsize=8.7,
        color=GREEN,
    )

    for x, label in [
        (trade_x, "Trade date"),
        (filing_x, "Disclosure date\nPrediction origin"),
        (entry_x, "Research entry close\nFirst eligible session"),
        (exit_x, "Exit and label\n20 sessions later"),
    ]:
        ax.plot([x, x], [0.17, 0.74], color=GRAY, lw=0.8, ls=":")
        ax.scatter([x], [0.72], s=28, color=BLUE, zorder=3)
        ax.text(x, 0.77, label, ha="center", va="bottom", fontsize=8.3)

    ax.text(0.02, 0.56, "Trade date\nreturn estimand", ha="left", va="center",
            fontsize=9.0, fontweight="bold")
    ax.plot([trade_x, 0.53], [0.56, 0.56], color=ORANGE, lw=5, solid_capstyle="round")
    ax.text(
        (trade_x + 0.53) / 2,
        0.49,
        "Return window starts at the disclosed trade date",
        ha="center",
        fontsize=8.2,
        color="#8a4d25",
    )

    ax.text(0.02, 0.27, "Public disclosure\nlabel in this thesis", ha="left",
            va="center", fontsize=9.0, fontweight="bold")
    ax.plot([entry_x, exit_x], [0.27, 0.27], color=GREEN, lw=5,
            solid_capstyle="round")
    ax.text(
        (entry_x + exit_x) / 2,
        0.20,
        "Return window starts only after the filing is public",
        ha="center",
        fontsize=8.2,
        color=GREEN,
    )
    ax.annotate(
        "Reporting delay varies by disclosure",
        xy=((trade_x + filing_x) / 2, 0.66),
        xytext=((trade_x + filing_x) / 2, 0.38),
        ha="center",
        fontsize=8.2,
        arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.8},
    )
    ax.text(
        0.5,
        0.06,
        "The portfolio uses the following stock close as its conservative "
        "execution rule. The diagram does not assume a return decay path.",
        ha="center",
        fontsize=8.0,
        color=GRAY,
        style="italic",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "fig_public_timeline.pdf")


def fig_temporal_protocol() -> None:
    """Primary fixed protocol and separate nested selection sensitivity."""
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    ax.axis("off")

    ax.text(0.03, 0.93, "A. Fixed primary comparison", fontsize=10.5,
            fontweight="bold", color=BLUE)
    diagram_box(
        ax,
        0.06,
        0.62,
        0.26,
        0.20,
        "Years through Y minus 2\nFit the fixed model",
        facecolor=LIGHT_BLUE,
        edgecolor=BLUE,
        fontsize=9.0,
    )
    diagram_box(
        ax,
        0.38,
        0.62,
        0.22,
        0.20,
        "Year Y minus 1\nSet q90 and q95\nportfolio thresholds",
        facecolor=LIGHT_ORANGE,
        edgecolor=ORANGE,
        fontsize=9.0,
    )
    diagram_box(
        ax,
        0.66,
        0.62,
        0.26,
        0.20,
        "Year Y\nScore and evaluate once\nNo test based selection",
        facecolor=LIGHT_GREEN,
        edgecolor=GREEN,
        fontsize=9.0,
    )
    diagram_arrow(ax, (0.32, 0.72), (0.38, 0.72))
    diagram_arrow(ax, (0.60, 0.72), (0.66, 0.72))
    ax.text(
        0.49,
        0.56,
        "The fixed top decile is a research ranking metric. "
        "Validation thresholds govern the deployable rule and portfolio.",
        ha="center",
        fontsize=8.1,
        color=GRAY,
    )

    ax.text(0.03, 0.44, "B. Nested model selection sensitivity", fontsize=10.5,
            fontweight="bold", color=BLUE)
    stages = [
        (0.04, 0.16, 0.20, "Inner walk forward\nfolds using years\nstrictly before Y"),
        (0.29, 0.16, 0.20, "Aggregate validation\nmetrics and choose\none complete setup"),
        (0.54, 0.16, 0.18, "Refit the winner\non all rows\nbefore Y"),
        (0.77, 0.16, 0.19, "Outer year Y\nScore once and\nreport the result"),
    ]
    for index, (x, y, width, label) in enumerate(stages):
        face = LIGHT_GREEN if index == len(stages) - 1 else LIGHT_BLUE
        edge = GREEN if index == len(stages) - 1 else BLUE
        diagram_box(ax, x, y, width, 0.20, label, facecolor=face, edgecolor=edge,
                    fontsize=8.7)
        if index:
            prev_x, _, prev_width, _ = stages[index - 1]
            diagram_arrow(ax, (prev_x + prev_width, 0.26), (x, 0.26))

    ax.text(
        0.5,
        0.06,
        "Both protocols preserve chronological order. The years remain "
        "retrospective development evidence because candidate ideas were "
        "developed after inspecting them.",
        ha="center",
        fontsize=8.0,
        color=GRAY,
        style="italic",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "fig_temporal_protocol.pdf")


def fig_canonical_data_flow() -> None:
    """Canonical data flow from sources to the audited model frame."""
    fig, ax = plt.subplots(figsize=(10.0, 7.0))
    ax.axis("off")

    ax.text(0.5, 0.96, "Disclosure sources", ha="center", fontsize=10.5,
            fontweight="bold", color=BLUE)
    source_boxes = [
        (0.04, "Historical purchase\nsnapshot through 2023\n15,546 source rows"),
        (0.36, "House filing index\nand PTR PDFs\n2024 onward"),
        (0.68, "Senate disclosure\nreports\n2024 onward"),
    ]
    for x, label in source_boxes:
        diagram_box(ax, x, 0.79, 0.27, 0.12, label, fontsize=8.6)

    diagram_box(
        ax,
        0.22,
        0.62,
        0.56,
        0.10,
        "Parse and normalize transactions\nRetain chamber, document identity, raw text, dates, and amount",
        fontsize=8.9,
    )
    source_targets = [0.34, 0.50, 0.66]
    for (x, _), target_x in zip(source_boxes, source_targets, strict=True):
        diagram_arrow(ax, (x + 0.135, 0.786), (target_x, 0.724))

    diagram_box(
        ax,
        0.22,
        0.44,
        0.56,
        0.11,
        "Resolve the security and require exact stock and SPY sessions\n"
        "Unresolved purchases remain recorded with an explicit reason",
        facecolor=LIGHT_ORANGE,
        edgecolor=ORANGE,
        fontsize=8.8,
    )
    diagram_arrow(ax, (0.50, 0.616), (0.50, 0.554))
    diagram_box(
        ax,
        0.01,
        0.45,
        0.17,
        0.09,
        "Daily stock and\nSPY prices",
        facecolor=LIGHT_GRAY,
        edgecolor=GRAY,
        fontsize=8.3,
    )
    diagram_arrow(ax, (0.184, 0.495), (0.216, 0.495))
    diagram_box(
        ax,
        0.82,
        0.43,
        0.17,
        0.13,
        "2,049 historical\npurchases lack usable\nstock price history\nand remain unlabeled",
        facecolor="#f8eaea",
        edgecolor=RED,
        fontsize=8.1,
    )
    diagram_arrow(ax, (0.784, 0.495), (0.816, 0.495), color=RED)

    diagram_box(
        ax,
        0.22,
        0.28,
        0.56,
        0.09,
        "Extended integrity audit\nLineage, dates, sessions, returns, labels, and point in time history: 0 errors",
        facecolor=LIGHT_GREEN,
        edgecolor=GREEN,
        fontsize=8.6,
    )
    diagram_arrow(ax, (0.50, 0.436), (0.50, 0.374))

    diagram_box(
        ax,
        0.18,
        0.11,
        0.64,
        0.11,
        "Combine 12,843 historical and 4,648 live labeled events\n"
        "Recompute history features across the source boundary",
        facecolor=LIGHT_BLUE,
        edgecolor=BLUE,
        fontsize=8.8,
    )
    diagram_arrow(ax, (0.50, 0.276), (0.50, 0.224))
    diagram_box(
        ax,
        0.01,
        0.11,
        0.14,
        0.11,
        "Official Cboe VIX\nCommittee and\nsector records",
        facecolor=LIGHT_GRAY,
        edgecolor=GRAY,
        fontsize=8.0,
    )
    diagram_arrow(ax, (0.154, 0.165), (0.176, 0.165))

    diagram_box(
        ax,
        0.27,
        0.015,
        0.46,
        0.060,
        "Canonical model frame: 17,491 labeled purchase events",
        facecolor=LIGHT_GREEN,
        edgecolor=GREEN,
        fontsize=9.2,
        linewidth=1.4,
    )
    diagram_arrow(ax, (0.50, 0.106), (0.50, 0.079))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "fig_canonical_data_flow.pdf")


def fig_gnb_scoring() -> None:
    """Conceptual construction of the Gaussian Naive Bayes rank score."""
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.axis("off")

    stages = [
        (
            0.02,
            0.55,
            0.17,
            "Public event features\nTrade size, delay,\nmomentum, history,\ncommittee, VIX",
        ),
        (
            0.23,
            0.55,
            0.17,
            "Prepare the matrix\nStandardize numeric\nfeatures using only\ntraining statistics",
        ),
        (
            0.44,
            0.55,
            0.17,
            "Fit each feature\nseparately within\nbeat SPY and\ndid not beat SPY",
        ),
        (
            0.65,
            0.55,
            0.15,
            "Add class prior\nand feature log\nlikelihood\ncontributions",
        ),
        (
            0.84,
            0.55,
            0.14,
            "One scalar score\nfor each public\ndisclosure",
        ),
    ]
    for index, (x, y, width, label) in enumerate(stages):
        face = LIGHT_GREEN if index == len(stages) - 1 else LIGHT_BLUE
        edge = GREEN if index == len(stages) - 1 else BLUE
        diagram_box(ax, x, y, width, 0.27, label, facecolor=face, edgecolor=edge,
                    fontsize=8.4)
        if index:
            px, _, pwidth, _ = stages[index - 1]
            diagram_arrow(ax, (px + pwidth, 0.685), (x, 0.685))

    ax.text(
        0.575,
        0.38,
        r"$\log P(y=c) + \sum_j \log p(x_j \mid y=c)$",
        ha="center",
        fontsize=12,
        color=BLUE,
    )
    diagram_box(
        ax,
        0.73,
        0.13,
        0.23,
        0.12,
        "Sort disclosures\nfrom lower to higher score",
        facecolor=LIGHT_ORANGE,
        edgecolor=ORANGE,
        fontsize=8.8,
    )
    diagram_box(
        ax,
        0.43,
        0.13,
        0.23,
        0.12,
        "Evaluate the highest\nscoring ten percent",
        facecolor=LIGHT_GREEN,
        edgecolor=GREEN,
        fontsize=8.8,
    )
    diagram_arrow(ax, (0.91, 0.55), (0.845, 0.25))
    diagram_arrow(ax, (0.73, 0.19), (0.66, 0.19))
    ax.text(
        0.5,
        0.04,
        "The score is used to rank disclosures. Its numeric value is not "
        "treated as a calibrated probability.",
        ha="center",
        fontsize=8.4,
        color=GRAY,
        style="italic",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "fig_gnb_scoring.pdf")


def fig_uncertainty_forest() -> None:
    """Valid duplicate cluster intervals for the deployable selection rule."""
    result_dir = RESULTS / "proposed_gnb_uncertainty_20260807"
    yearly = pd.read_csv(result_dir / "bootstrap_ci_per_year.csv")
    pooled = pd.read_csv(result_dir / "bootstrap_ci_pooled_equal_year.csv")
    yearly = yearly[
        yearly["selection_rule"] == "deployable_q90_validation"
    ].sort_values("test_year")
    pooled_row = pooled[
        (pooled["selection_rule"] == "deployable_q90_validation")
        & (pooled["scope"] == "full years 2020 to 2025")
    ].iloc[0]

    labels = [
        f"{int(row.test_year)}  (n={int(row.picks)})"
        for row in yearly.itertuples(index=False)
    ] + ["Equal year mean"]
    means = np.r_[
        yearly["mean_nextclose_excess"].to_numpy(dtype=float),
        float(pooled_row["equal_year_mean_nextclose"]),
    ] * 100
    lows = np.r_[
        yearly["cluster_ci_lo"].to_numpy(dtype=float),
        float(pooled_row["cluster_ci_lo"]),
    ] * 100
    highs = np.r_[
        yearly["cluster_ci_hi"].to_numpy(dtype=float),
        float(pooled_row["cluster_ci_hi"]),
    ] * 100
    y = np.arange(len(labels))[::-1]

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.axvline(0, color="black", lw=0.8)
    for index in range(len(labels) - 1):
        ax.errorbar(
            means[index],
            y[index],
            xerr=[[means[index] - lows[index]], [highs[index] - means[index]]],
            fmt="o",
            color=BLUE,
            ecolor=BLUE,
            capsize=3,
            markersize=5,
        )
    last = len(labels) - 1
    ax.errorbar(
        means[last],
        y[last],
        xerr=[[means[last] - lows[last]], [highs[last] - means[last]]],
        fmt="D",
        color=GREEN,
        ecolor=GREEN,
        capsize=4,
        markersize=6,
        linewidth=1.6,
    )
    ax.set_yticks(y, labels)
    ax.set_xlabel("Mean next close SPY excess per selected event (%)")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    fig.text(
        0.5,
        0.025,
        "Validation year q90 rule. Intervals use the valid duplicate cluster "
        "bootstrap and are conditional\non the fixed model and selections. "
        "The six complete test years receive equal weight in the pooled result.",
        ha="center",
        fontsize=8.0,
        color=GRAY,
    )
    fig.subplots_adjust(left=0.22, bottom=0.30)
    save(fig, "fig_uncertainty_forest.pdf")


def fig_month_decomposition() -> None:
    """Equal year filing month excess and beat SPY rate."""
    result_dir = RESULTS / "monthly_target_decomposition_canonical_20260727"
    stability = pd.read_csv(result_dir / "month_stability.csv")
    overall = pd.read_csv(result_dir / "month_overall.csv")[
        ["filed_month", "n_events"]
    ]
    data = stability.merge(overall, on="filed_month", validate="one_to_one")
    data = data.sort_values("filed_month")
    x = np.arange(len(data))
    excess = data["equal_year_mean_excess"].to_numpy(dtype=float) * 100
    beat_rate = data["equal_year_mean_win_rate"].to_numpy(dtype=float) * 100
    colors = np.where(excess >= 0, BLUE, RED)

    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(8.2, 5.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.2, 1.0], "hspace": 0.08},
    )
    top.bar(x, excess, color=colors, width=0.68)
    top.axhline(0, color="black", lw=0.7)
    top.set_ylabel("Mean SPY excess (%)")
    top.grid(axis="x", visible=False)

    bottom.plot(x, beat_rate, color=GREEN, marker="o", lw=1.4, ms=4.5)
    bottom.axhline(50, color=GRAY, lw=0.9, ls=":")
    bottom.set_ylabel("Events beating SPY (%)")
    bottom.set_xticks(
        x,
        [f"{month}\nn={int(count):,}" for month, count in
         zip(data["month"], data["n_events"])],
        fontsize=8.0,
    )
    bottom.set_xlabel("Filing month and number of usable purchase events")
    bottom.grid(axis="x", visible=False)
    fig.text(
        0.5,
        0.01,
        "Descriptive equal year averages over 2020 to 2025. "
        "The figure does not establish a stable seasonal trading rule.",
        ha="center",
        fontsize=8.0,
        color=GRAY,
    )
    fig.subplots_adjust(bottom=0.18)
    save(fig, "fig_month_decomposition.pdf")


def fig_month_decomposition_robustness() -> None:
    """Month results with the yearly median beside the equal year mean."""
    result_dir = RESULTS / "monthly_target_decomposition_canonical_20260727"
    by_year = pd.read_csv(result_dir / "month_by_year.csv")
    by_year = by_year[by_year["year"].between(2020, 2025)].copy()
    overall = pd.read_csv(result_dir / "month_overall.csv")[
        ["filed_month", "n_events"]
    ]

    all_years = (
        by_year.groupby(["filed_month", "month"], as_index=False)
        .agg(
            mean_excess=("mean_excess_return_20d", "mean"),
            median_year_excess=("mean_excess_return_20d", "median"),
            mean_beat_rate=("beat_spy_rate", "mean"),
            median_year_beat_rate=("beat_spy_rate", "median"),
        )
    )
    data = (
        all_years.merge(overall, on="filed_month", validate="one_to_one")
        .sort_values("filed_month")
    )

    x = np.arange(len(data))
    mean_excess = data["mean_excess"].to_numpy(dtype=float) * 100
    median_excess = data["median_year_excess"].to_numpy(dtype=float) * 100
    mean_beat = data["mean_beat_rate"].to_numpy(dtype=float) * 100
    median_beat = data["median_year_beat_rate"].to_numpy(dtype=float) * 100

    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(9.0, 6.1),
        sharex=True,
        gridspec_kw={"height_ratios": [1.2, 1.0], "hspace": 0.10},
    )
    top.bar(
        x,
        mean_excess,
        0.62,
        color=BLUE,
        label="mean, 2020 to 2025",
    )
    top.scatter(
        x,
        median_excess,
        color=GREEN,
        marker="D",
        s=24,
        zorder=4,
        label="median of six yearly means",
    )
    top.axhline(0, color="black", lw=0.7)
    top.set_ylabel("SPY excess (%)")
    top.grid(axis="x", visible=False)
    top.legend(
        ncol=2,
        fontsize=8.2,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        borderaxespad=0,
    )

    bottom.plot(
        x,
        mean_beat,
        color=BLUE,
        marker="o",
        lw=1.4,
        ms=4.0,
        label="mean, 2020 to 2025",
    )
    bottom.scatter(
        x,
        median_beat,
        color=GREEN,
        marker="D",
        s=22,
        zorder=4,
        label="median of six yearly rates",
    )
    bottom.axhline(50, color=GRAY, lw=0.9, ls=":")
    bottom.set_ylabel("Events beating SPY (%)")
    bottom.set_xticks(
        x,
        [
            f"{month}\nn={int(count):,}"
            for month, count in zip(data["month"], data["n_events"])
        ],
        fontsize=8.0,
    )
    bottom.set_xlabel("Filing month and number of usable purchase events")
    bottom.grid(axis="x", visible=False)
    fig.text(
        0.5,
        0.01,
        "Each month first receives one value per year. The median is the median "
        "of those six yearly values, not the median trade return.",
        ha="center",
        fontsize=8.0,
        color=GRAY,
    )
    fig.subplots_adjust(bottom=0.18)
    save(fig, "fig_month_decomposition_robustness.pdf")


def fig_pipeline() -> None:
    """Architecture diagram for the main ranking and portfolio pipeline."""
    fig, ax = plt.subplots(figsize=(11.0, 2.5))
    ax.axis("off")
    boxes = [
        (0.010, "Disclosure\nrecords\n(PTR filings)"),
        (0.175, "Point in time\nevent framing\npurchases,\n20 session label"),
        (0.340, "Feature\nenrichment\nhistory, committee,\nVIX, momentum"),
        (0.505, "ML model\nranking\ndesign matrix\n+ scores"),
        (0.670, "Validation year\nq90 and q95\nscore thresholds"),
        (0.835, "Fixed capital\nportfolio\ncosts, capacity,\nrisk metrics"),
    ]
    width, height, y0 = 0.145, 0.60, 0.30
    for x, label in boxes:
        ax.add_patch(
            plt.Rectangle((x, y0), width, height, fill=True, facecolor="#eef2f6",
                          edgecolor=BLUE, linewidth=1.2)
        )
        ax.text(x + width / 2, y0 + height / 2, label, ha="center", va="center",
                fontsize=8.2)
    for (x, _), (nx, _) in zip(boxes[:-1], boxes[1:]):
        ax.annotate("", xy=(nx, y0 + height / 2), xytext=(x + width, y0 + height / 2),
                    arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.2))

    ax.text(0.5, 0.045,
            "Strictly chronological: no feature, threshold, or selection step may "
            "read data dated after the prediction moment.",
            ha="center", fontsize=8.2, style="italic", color=GRAY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "fig_pipeline.pdf")


def fig_event_study() -> None:
    df = pd.read_csv(RESULTS / "top_decile_event_study" / "top_decile_event_study_curve.csv")
    fig, ax = plt.subplots()
    s = df["session"]
    ax.fill_between(s, df["p25_excess"] * 100, df["p75_excess"] * 100,
                    color=BLUE, alpha=0.15, label="interquartile range")
    ax.plot(s, df["mean_excess"] * 100, color=BLUE, lw=1.8, label="mean cumulative excess")
    ax.plot(s, df["median_excess"] * 100, color=ORANGE, lw=1.4, ls="--", label="median")
    ax.axvline(20, color=GRAY, lw=1.0, ls=":", label="20-session exit")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Trading sessions since entry")
    ax.set_ylabel("Cumulative SPY-excess return (%)")
    ax.legend(loc="upper left", fontsize=8.5)
    save(fig, "fig_event_study.pdf")


def fig_yearly_excess() -> None:
    df = pd.read_csv(
        RESULTS
        / "proposed_gnb_main_20260807"
        / "threshold_yearly.csv"
    )
    ctl = df[
        (df["model"] == "gaussian_nb")
        & (df["threshold_method"] == "previous_year")
        & (df["test_year"] <= 2025)
    ].sort_values("test_year")
    vals = ctl["test_top_decile_excess"] * 100
    fig, ax = plt.subplots()
    bars = ax.bar(ctl["test_year"].astype(str), vals, color=BLUE, width=0.6)
    mean = vals.mean()
    median = vals.median()
    ax.axhline(mean, color=ORANGE, lw=1.4, ls="--", label=f"mean {mean:.2f}%")
    ax.axhline(
        median,
        color=GRAY,
        lw=1.2,
        ls=":",
        label=f"yearly median {median:.2f}%",
    )
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center",
                fontsize=8.5)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Test year")
    ax.set_ylabel("Top decile SPY excess (%, per 20 sessions)")
    ax.legend(fontsize=8.5)
    save(fig, "fig_yearly_excess.pdf")


def fig_nested_selection() -> None:
    df = pd.read_csv(
        RESULTS
        / "nested_selection_2020_2025_20260730"
        / "ml_nested_walkforward_selection_selected.csv"
    )
    df = df.sort_values("outer_test_year")
    years = df["outer_test_year"].astype(str)
    fig, ax = plt.subplots()
    ax.bar(years, df["test_top_decile_excess"] * 100, color=BLUE, width=0.6,
           label="outer test top decile excess")
    mean = (df["test_top_decile_excess"] * 100).mean()
    ax.axhline(mean, color=ORANGE, lw=1.4, ls="--", label=f"mean {mean:.2f}%")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Outer test year (selection uses only earlier years)")
    ax.set_ylabel("Top decile SPY excess (%, per 20 sessions)")
    ax.set_title(
        "Nested selection: one logistic setup in 2020, focused MLP thereafter",
        fontsize=9.5,
    )
    ax.legend(fontsize=8.5)
    save(fig, "fig_nested_selection.pdf")


def fig_portfolio_yearly() -> None:
    df = pd.read_csv(
        RESULTS
        / "proposed_gnb_main_20260807"
        / "portfolio_yearly.csv"
    )
    df = df[
        (df["model"] == "gaussian_nb")
        & (df["threshold_method"] == "previous_year")
        & (df["test_year"] <= 2025)
    ].sort_values("test_year")
    x = np.arange(len(df))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(
        x - width / 2,
        df["portfolio_return"] * 100,
        width,
        color=BLUE,
        label="portfolio",
    )
    ax.bar(
        x + width / 2,
        df["spy_monthly_dca_return"] * 100,
        width,
        color=GRAY,
        label="monthly invested SPY",
    )
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x, df["test_year"].astype(str))
    ax.set_xlabel("Complete test year")
    ax.set_ylabel("Annual return (%)")
    ax.legend(fontsize=8.5)
    save(fig, "fig_portfolio_yearly.pdf")


def fig_portfolio_excess_robustness() -> None:
    """Annual portfolio excess with its six year mean and median."""
    df = pd.read_csv(
        RESULTS
        / "proposed_gnb_main_20260807"
        / "portfolio_yearly.csv"
    )
    data = df[
        (df["model"] == "gaussian_nb")
        & (df["threshold_method"] == "previous_year")
        & (df["test_year"].between(2020, 2025))
    ].sort_values("test_year")
    excess = data["excess_vs_monthly_spy"].to_numpy(dtype=float) * 100
    years = data["test_year"].astype(str)
    mean = float(np.mean(excess))
    median = float(np.median(excess))

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    colors = np.where(excess >= 0, BLUE, RED)
    bars = ax.bar(years, excess, color=colors, width=0.62)
    ax.axhline(0, color="black", lw=0.7)
    ax.axhline(
        mean,
        color=ORANGE,
        lw=1.4,
        ls="--",
        label=f"mean, 2020 to 2025: {mean:.2f} percentage points",
    )
    ax.axhline(
        median,
        color=GRAY,
        lw=1.2,
        ls=":",
        label=f"yearly median: {median:.2f} percentage points",
    )
    for bar, value in zip(bars, excess):
        offset = 0.8 if value >= 0 else -1.8
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            f"{value:.1f}",
            ha="center",
            fontsize=8.5,
        )
    ax.set_xlabel("Complete test year")
    ax.set_ylabel("Portfolio excess over monthly invested SPY (percentage points)")
    ax.legend(fontsize=8.2)
    save(fig, "fig_portfolio_excess_robustness.pdf")


def fig_notional_sensitivity() -> None:
    df = pd.read_csv(
        RESULTS
        / "proposed_gnb_notional_sizing_20260807"
        / "notional_sizing_finance_statistics.csv"
    ).sort_values("q90_notional")
    x = df["q90_notional"].to_numpy(dtype=float)
    mean = df["mean_excess"].to_numpy(dtype=float) * 100
    low = df["confidence_95_low_unadjusted"].to_numpy(dtype=float) * 100
    high = df["confidence_95_high_unadjusted"].to_numpy(dtype=float) * 100

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.fill_between(
        x,
        low,
        high,
        color=BLUE,
        alpha=0.14,
        label="unadjusted 95% interval",
    )
    ax.plot(x, mean, color=BLUE, marker="o", ms=3.2, lw=1.4, label="mean excess")
    ax.axvline(500, color=ORANGE, ls="--", lw=1.3, label="headline q90 ticket")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("q90 ticket size (EUR); q95 ticket is twice this value")
    ax.set_ylabel("Mean annual excess versus monthly SPY (percentage points)")

    capture = ax.twinx()
    capture.plot(
        x,
        df["mean_captured_signal_share"] * 100,
        color=GREEN,
        ls=":",
        lw=1.4,
        label="captured signals",
    )
    capture.set_ylabel("Captured qualifying signals (%)", color=GREEN)
    capture.tick_params(axis="y", colors=GREEN)
    capture.grid(False)

    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = capture.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, fontsize=8.0, loc="upper left")
    save(fig, "fig_notional_sensitivity.pdf")


def fig_seed_robustness() -> None:
    df = pd.read_csv(
        RESULTS
        / "proposed_gnb_mlp_seed_20260807"
        / "mlp_seed_robustness_per_seed.csv"
    )
    fig, ax = plt.subplots()
    rng = np.random.default_rng(0)  # jitter for display only
    for year, grp in df.groupby("validation_year"):
        x = np.full(len(grp), float(year)) + rng.uniform(-0.13, 0.13, len(grp))
        default = grp["is_nested_default_seed"].astype(bool)
        ax.scatter(x[~default], grp.loc[~default, "mlp_auc"], s=14, color=BLUE,
                   alpha=0.7, label="_")
        ax.scatter(x[default], grp.loc[default, "mlp_auc"], s=34, color=RED,
                   zorder=3, label="_")
        gnb = grp["gnb_auc"].iloc[0]
        ax.hlines(gnb, float(year) - 0.28, float(year) + 0.28, color=GREEN,
                  lw=2.0, label="_")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=BLUE, label="MLP, seeds 0 to 9"),
        plt.Line2D([], [], marker="o", ls="", color=RED, label="MLP, seed 42 (nested default)"),
        plt.Line2D([], [], color=GREEN, lw=2.0, label="plain GNB (deterministic)"),
    ]
    ax.axhline(0.5, color="black", lw=0.6, ls=":")
    ax.set_xlabel("Validation year")
    ax.set_ylabel("Validation AUC")
    ax.legend(handles=handles, fontsize=8.5, loc="lower left")
    save(fig, "fig_seed_robustness.pdf")


def fig_cost_capacity() -> None:
    df = pd.read_csv(
        RESULTS / "proposed_gnb_cost_capacity_20260807" / "sweep_summary.csv"
    )
    pivot = df.pivot(index="capacity", columns="cost", values="mean_sharpe")
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    im = ax.imshow(pivot.to_numpy(), cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, fontsize=9)
    ax.set_yticks(range(len(pivot.index)), pivot.index, fontsize=9)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.3f}", ha="center", va="center",
                    fontsize=9)
    ax.set_xlabel("Transaction cost cell")
    ax.set_ylabel("Capacity mode")
    fig.colorbar(im, ax=ax, label="Mean Sharpe ratio", shrink=0.85)
    ax.grid(False)
    save(fig, "fig_cost_capacity.pdf")


def fig_capital_scaling() -> None:
    df = pd.read_csv(
        RESULTS / "proposed_gnb_capital_scaling_20260807" / "capital_scaling_summary.csv"
    )
    fig, ax = plt.subplots()
    colors = {"baseline": BLUE, "queue": ORANGE}
    for mode, grp in df.groupby("capacity_mode"):
        grp = grp.sort_values("capital_order")
        x = np.arange(len(grp))
        ax.plot(x, grp["mean_absolute_profit_eur"], marker="o", ms=4.5,
                lw=1.6, color=colors.get(mode, GRAY), label=mode)
    labels = (
        df.sort_values("capital_order")
        .drop_duplicates("capital_order")["capital_label"]
        .tolist()
    )
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_xlabel("Book capital")
    ax.set_ylabel("Mean absolute profit per year (EUR)")
    ax.legend(title="capacity mode", fontsize=8.5, title_fontsize=8.5)
    save(fig, "fig_capital_scaling.pdf")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    fig_public_timeline()
    fig_temporal_protocol()
    fig_canonical_data_flow()
    fig_gnb_scoring()
    fig_uncertainty_forest()
    fig_month_decomposition()
    fig_month_decomposition_robustness()
    fig_pipeline()
    fig_yearly_excess()
    fig_nested_selection()
    fig_portfolio_yearly()
    fig_portfolio_excess_robustness()
    fig_notional_sensitivity()
    fig_seed_robustness()
    fig_cost_capacity()
    fig_capital_scaling()


if __name__ == "__main__":
    main()
