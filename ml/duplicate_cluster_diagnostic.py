"""Duplicate/cluster structure of the labeled events.

Raw event counts overstate the number of independent observations: rows can
share politician+ticker+filed-date (one filing split into several transaction
rows) or ticker+filed-date (identical 20-session return paths across filers).
This read-only diagnostic quantifies both cluster levels and reports a
field-level sensitivity: the overall mean excess return and label rate after
collapsing each cluster to a single row (cluster mean).

Scope note: this is the LABELED FIELD, not the top-decile selection metric —
collapsing inside the model.s selected decile requires scores and is handled by
the retained clustered-bootstrap analysis. No model is trained here.

Run from the repository root:
    PYTHONPATH=ml .venv/bin/python ml/duplicate_cluster_diagnostic.py
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

CLUSTER_LEVELS = {
    "politician_ticker_date": ["name", "ticker_normalized", "filed_date"],
    "ticker_date": ["ticker_normalized", "filed_date"],
}


def cluster_stats(events: pd.DataFrame, keys: list[str]) -> dict[str, float]:
    sizes = events.groupby(keys, dropna=False).size()
    multi = sizes[sizes > 1]
    return {
        "rows": int(len(events)),
        "clusters": int(len(sizes)),
        "multi_row_clusters": int(len(multi)),
        "rows_in_multi_row_clusters": int(multi.sum()),
        "share_rows_in_multi_row_clusters": float(multi.sum() / len(events)),
        "max_cluster_size": int(sizes.max()),
        "mean_cluster_size": float(sizes.mean()),
        "p95_cluster_size": float(sizes.quantile(0.95)),
    }


def collapse_sensitivity(events: pd.DataFrame, keys: list[str]) -> dict[str, float]:
    """Field-level mean excess / label rate, raw vs one-row-per-cluster."""
    ex = pd.to_numeric(events["excess_return_20d"], errors="coerce")
    label = pd.to_numeric(events["label_excess_20d"], errors="coerce")
    collapsed = (
        events.assign(_ex=ex, _label=label)
        .groupby(keys, dropna=False)[["_ex", "_label"]]
        .mean()
    )
    return {
        "raw_rows": int(len(events)),
        "raw_mean_excess": float(ex.mean()),
        "raw_label_rate": float(label.mean()),
        "collapsed_rows": int(len(collapsed)),
        "collapsed_mean_excess": float(collapsed["_ex"].mean()),
        "collapsed_label_rate": float(collapsed["_label"].mean()),
    }


def yearly_multi_share(events: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for year, grp in events.groupby("year"):
        sizes = grp.groupby(keys, dropna=False).size()
        rows.append(
            {
                "year": int(year),
                "rows": int(len(grp)),
                "clusters": int(len(sizes)),
                "share_rows_in_multi_row_clusters": float(
                    sizes[sizes > 1].sum() / len(grp)
                ),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    parser.add_argument("--live-table", default="ml_live_events_spyclean")
    parser.add_argument(
        "--output-dir",
        default="generated_results/duplicate_clusters",
    )
    args = parser.parse_args(argv)

    from ml_core.datasets import load_combined_events

    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty result directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    events = load_combined_events(
        SimpleNamespace(
            db_path=args.db_path,
            historical_table=args.historical_table,
            live_table=args.live_table,
        )
    )

    stats_rows, sens_rows, yearly_frames = [], [], []
    for level, keys in CLUSTER_LEVELS.items():
        stats_rows.append({"level": level, **cluster_stats(events, keys)})
        sens_rows.append({"level": level, **collapse_sensitivity(events, keys)})
        yearly = yearly_multi_share(events, keys)
        yearly.insert(0, "level", level)
        yearly_frames.append(yearly)

    stats = pd.DataFrame(stats_rows)
    sens = pd.DataFrame(sens_rows)
    yearly = pd.concat(yearly_frames, ignore_index=True)

    stats.to_csv(out / "cluster_stats.csv", index=False)
    sens.to_csv(out / "collapse_sensitivity.csv", index=False)
    yearly.to_csv(out / "yearly_multi_share.csv", index=False)

    html = f"""<html><head><title>Duplicate/cluster diagnostic</title></head><body>
<h1>Duplicate/cluster structure of the labeled events</h1>
<p><b>Setup:</b> combined historical+live labeled purchase events
({len(events):,} rows, {int(events['year'].min())}&ndash;{int(events['year'].max())});
read-only, no model. <b>Question:</b> how many rows are duplicates at the
politician+ticker+date level, or share an identical return path
(ticker+date), and does collapsing them move the field-level mean?</p>
<h2>Cluster statistics</h2>{stats.to_html(index=False)}
<h2>Collapse sensitivity (field level, NOT the top-decile metric)</h2>
{sens.to_html(index=False)}
<p>Reading: 'collapsed' keeps one row per cluster (cluster mean). If the
collapsed mean excess and label rate are close to raw, duplicate weighting
does not distort the field-level averages; the top-decile analogue requires
scores and is covered by the retained clustered-bootstrap analysis.</p>
<h2>Per-year share of rows in multi-row clusters</h2>
{yearly.to_html(index=False)}
<p><b>Caveats:</b> retrospective development data; filed_date is the
disclosure date (date-level convention); politician key is the normalized
name column of the combined table.</p>
</body></html>"""
    (out / "duplicate_clusters.html").write_text(html, encoding="utf-8")

    print(stats.to_string(index=False))
    print(sens.to_string(index=False))
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
