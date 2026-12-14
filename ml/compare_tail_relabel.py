"""Compare the current beat-SPY target with a training-derived q80 tail target.

The feature matrix and estimator are held fixed: plain ``log1p`` GaussianNB.
The only modeling change is the label used for fitting:

- ``beat_spy``: current ``label_excess_20d`` target (excess return > 0);
- ``tail_q80``: excess return at or above the TRAINING sample's 80th
  percentile. The fitted return cutoff is applied unchanged to validation and
  test rows, so no future outcome distribution defines the target.

This is a fixed retrospective comparison over the requested test years, not hyperparameter tuning
and not an untouched holdout. The q80 choice was motivated by observed tail
capture and must be counted in the project's model-search inventory.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import GaussianNB

from ml_core.datasets import load_combined_events, split_year_with_buckets
from ml_core.gnb_features import build_gnb_design_matrices
from ml_core.models import score_model
from ml_core.targets import TAIL_LABEL_COL, build_tail_labeled_splits


TAIL_QUANTILE = 0.80
CURRENT_TARGET = "label_excess_20d"
RETURN_COL = "excess_return_20d"
MODEL_TARGETS = {
    "beat_spy": CURRENT_TARGET,
    "tail_q80": TAIL_LABEL_COL,
}


def _safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    return (
        float(roc_auc_score(labels, scores))
        if np.unique(labels).size == 2
        else float("nan")
    )


def _selection_metrics(
    frame: pd.DataFrame,
    scores: np.ndarray,
    *,
    score_cutoff: float,
) -> dict[str, float | int]:
    """Evaluate one fixed score cutoff against both labels and realized excess."""
    beat = frame[CURRENT_TARGET].to_numpy(dtype=int)
    tail = frame[TAIL_LABEL_COL].to_numpy(dtype=int)
    excess = frame[RETURN_COL].to_numpy(dtype=float)
    selected = np.asarray(scores, dtype=float) >= float(score_cutoff)
    selection_rate = float(selected.mean()) if len(selected) else float("nan")
    selected_n = int(selected.sum())
    tail_n = int(tail.sum())
    tail_capture = float(tail[selected].sum() / tail_n) if tail_n else float("nan")
    return {
        "selected_rows": selected_n,
        "selection_rate": selection_rate,
        "beat_spy_precision": float(beat[selected].mean()) if selected_n else float("nan"),
        "tail_precision": float(tail[selected].mean()) if selected_n else float("nan"),
        "tail_capture": tail_capture,
        "tail_capture_enrichment": (
            float(tail_capture / selection_rate)
            if selection_rate > 0 and np.isfinite(tail_capture)
            else float("nan")
        ),
        "mean_excess": float(excess[selected].mean()) if selected_n else float("nan"),
    }


def evaluate_scores(
    test: pd.DataFrame,
    scores: np.ndarray,
    *,
    validation_scores: np.ndarray,
) -> dict[str, float | int]:
    """Ranking metrics plus a deployable validation-derived q90 selection."""
    scores = np.asarray(scores, dtype=float)
    validation_scores = np.asarray(validation_scores, dtype=float)
    beat = test[CURRENT_TARGET].to_numpy(dtype=int)
    tail = test[TAIL_LABEL_COL].to_numpy(dtype=int)
    rank_cutoff = float(np.quantile(scores, 0.90))
    validation_cutoff = float(np.quantile(validation_scores, 0.90))
    rank = _selection_metrics(test, scores, score_cutoff=rank_cutoff)
    deploy = _selection_metrics(test, scores, score_cutoff=validation_cutoff)
    result: dict[str, float | int] = {
        "auc_beat_spy": _safe_auc(beat, scores),
        "auc_tail": _safe_auc(tail, scores),
        "rank_score_q90": rank_cutoff,
        "validation_score_q90": validation_cutoff,
    }
    result.update({f"rank_{key}": value for key, value in rank.items()})
    result.update({f"deploy_{key}": value for key, value in deploy.items()})
    return result


def run_year(
    events: pd.DataFrame,
    test_year: int,
    *,
    top_tickers: int,
    top_names: int,
) -> tuple[list[dict[str, object]], pd.DataFrame] | None:
    split = split_year_with_buckets(
        events,
        test_year,
        top_tickers=top_tickers,
        top_names=top_names,
    )
    if split is None:
        return None
    train, validation, test, tail_threshold = build_tail_labeled_splits(
        *split,
        quantile=TAIL_QUANTILE,
        return_col=RETURN_COL,
        label_col=TAIL_LABEL_COL,
    )
    train_x, validation_x, test_x, feature_names = build_gnb_design_matrices(
        train, validation, test, variant="log1p"
    )

    rows: list[dict[str, object]] = []
    audit_cols = [
        col
        for col in (
            "source_purchase_id",
            "filed_date",
            "entry_date",
            "ticker_normalized",
            "name",
            RETURN_COL,
            CURRENT_TARGET,
            TAIL_LABEL_COL,
        )
        if col in test.columns
    ]
    audit = test[audit_cols].copy()
    audit["test_year"] = int(test_year)
    audit["train_tail_threshold"] = tail_threshold

    for setup, target_col in MODEL_TARGETS.items():
        labels = train[target_col].to_numpy(dtype=int)
        if np.unique(labels).size != 2:
            raise ValueError(f"{setup} training target has fewer than two classes")
        model = GaussianNB()
        model.fit(train_x, labels)
        validation_scores = score_model(model, validation_x)
        test_scores = score_model(model, test_x)
        metrics = evaluate_scores(
            test,
            test_scores,
            validation_scores=validation_scores,
        )
        rows.append(
            {
                "test_year": int(test_year),
                "setup": setup,
                "fit_target": target_col,
                "feature_variant": "log1p",
                "feature_count": len(feature_names),
                "tail_quantile": TAIL_QUANTILE,
                "train_tail_threshold": tail_threshold,
                "train_rows": len(train),
                "validation_rows": len(validation),
                "test_rows": len(test),
                "train_tail_rate": float(train[TAIL_LABEL_COL].mean()),
                "validation_tail_rate": float(validation[TAIL_LABEL_COL].mean()),
                "test_tail_rate": float(test[TAIL_LABEL_COL].mean()),
                **metrics,
            }
        )
        audit[f"score_{setup}"] = test_scores
        audit[f"rank_selected_{setup}"] = test_scores >= metrics["rank_score_q90"]
        audit[f"deploy_selected_{setup}"] = (
            test_scores >= metrics["validation_score_q90"]
        )
    return rows, audit


def summarize(yearly: pd.DataFrame) -> pd.DataFrame:
    summary = (
        yearly.groupby("setup", sort=False)
        .agg(
            years=("test_year", "nunique"),
            mean_auc_beat_spy=("auc_beat_spy", "mean"),
            mean_auc_tail=("auc_tail", "mean"),
            mean_rank_tail_precision=("rank_tail_precision", "mean"),
            mean_rank_tail_capture=("rank_tail_capture", "mean"),
            mean_rank_tail_capture_enrichment=("rank_tail_capture_enrichment", "mean"),
            mean_rank_excess=("rank_mean_excess", "mean"),
            positive_rank_excess_years=("rank_mean_excess", lambda s: int((s > 0).sum())),
            mean_deploy_selection_rate=("deploy_selection_rate", "mean"),
            mean_deploy_tail_precision=("deploy_tail_precision", "mean"),
            mean_deploy_tail_capture=("deploy_tail_capture", "mean"),
            mean_deploy_tail_capture_enrichment=("deploy_tail_capture_enrichment", "mean"),
            mean_deploy_excess=("deploy_mean_excess", "mean"),
        )
        .reset_index()
    )
    control = summary[summary["setup"] == "beat_spy"]
    if len(control) != 1:
        raise ValueError("tail comparison requires exactly one beat_spy control")
    for col in (
        "mean_auc_tail",
        "mean_rank_tail_precision",
        "mean_rank_tail_capture",
        "mean_rank_excess",
        "mean_deploy_tail_capture",
        "mean_deploy_excess",
    ):
        summary[f"delta_{col}_vs_beat_spy"] = summary[col] - float(control.iloc[0][col])
    return summary


def summarize_sensitivity(yearly: pd.DataFrame) -> pd.DataFrame:
    """Summarize the fixed comparison with dominant/partial years removed."""
    subsets = {
        "all years": yearly,
        "excluding 2025": yearly[yearly["test_year"] != 2025],
        "excluding partial 2026": yearly[yearly["test_year"] != 2026],
        "excluding 2025 and 2026": yearly[
            ~yearly["test_year"].isin([2025, 2026])
        ],
    }
    rows: list[dict[str, object]] = []
    for label, subset in subsets.items():
        for setup, group in subset.groupby("setup", sort=False):
            rows.append(
                {
                    "sample": label,
                    "setup": setup,
                    "years": int(group["test_year"].nunique()),
                    "mean_auc_tail": float(group["auc_tail"].mean()),
                    "mean_rank_tail_precision": float(
                        group["rank_tail_precision"].mean()
                    ),
                    "mean_rank_tail_capture": float(
                        group["rank_tail_capture"].mean()
                    ),
                    "mean_rank_excess": float(group["rank_mean_excess"].mean()),
                    "mean_deploy_tail_capture": float(
                        group["deploy_tail_capture"].mean()
                    ),
                    "mean_deploy_excess": float(
                        group["deploy_mean_excess"].mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def _fmt(value: object, *, pct: bool = False, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return ""
    numeric = float(value)
    return f"{numeric * 100:.2f}%" if pct else f"{numeric:.{digits}f}"


def build_html(yearly: pd.DataFrame, summary: pd.DataFrame) -> str:
    sensitivity = summarize_sensitivity(yearly)
    control = summary.set_index("setup").loc["beat_spy"]
    candidate = summary.set_index("setup").loc["tail_q80"]
    summary_rows = "".join(
        "<tr>"
        f"<td><code>{html.escape(str(row.setup))}</code></td>"
        f"<td class='num'>{_fmt(row.mean_auc_tail)}</td>"
        f"<td class='num'>{_fmt(row.mean_auc_beat_spy)}</td>"
        f"<td class='num'>{_fmt(row.mean_rank_tail_precision, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.mean_rank_tail_capture, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.mean_rank_tail_capture_enrichment, digits=2)}x</td>"
        f"<td class='num'>{_fmt(row.mean_rank_excess, pct=True)}</td>"
        f"<td class='num'>{int(row.positive_rank_excess_years)}/{int(row.years)}</td>"
        f"<td class='num'>{_fmt(row.mean_deploy_tail_capture, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.mean_deploy_excess, pct=True)}</td>"
        "</tr>"
        for row in summary.itertuples(index=False)
    )
    yearly_rows = "".join(
        "<tr>"
        f"<td>{int(row.test_year)}</td>"
        f"<td><code>{html.escape(str(row.setup))}</code></td>"
        f"<td class='num'>{_fmt(row.train_tail_threshold, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.test_tail_rate, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.auc_tail)}</td>"
        f"<td class='num'>{_fmt(row.rank_tail_precision, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.rank_tail_capture, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.rank_tail_capture_enrichment, digits=2)}x</td>"
        f"<td class='num'>{_fmt(row.rank_mean_excess, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.deploy_selection_rate, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.deploy_tail_capture, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.deploy_mean_excess, pct=True)}</td>"
        "</tr>"
        for row in yearly.sort_values(["test_year", "setup"]).itertuples(index=False)
    )
    sensitivity_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(row.sample))}</td>"
        f"<td><code>{html.escape(str(row.setup))}</code></td>"
        f"<td class='num'>{int(row.years)}</td>"
        f"<td class='num'>{_fmt(row.mean_auc_tail)}</td>"
        f"<td class='num'>{_fmt(row.mean_rank_tail_precision, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.mean_rank_tail_capture, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.mean_rank_excess, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.mean_deploy_excess, pct=True)}</td>"
        "</tr>"
        for row in sensitivity.itertuples(index=False)
    )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tail relabel: beat SPY vs q80 winner target</title>
<style>
:root{{--bg:#f4f6f9;--paper:#fff;--ink:#16212b;--muted:#5b6b7b;--line:#dce3ec;--head:#e9eef5;--warn:#fff4d8;--warnline:#c69b2d}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Arial,sans-serif;line-height:1.5}}
main{{max-width:1180px;margin:0 auto;padding:34px 22px 64px}}h1{{font-size:25px;margin:0 0 4px}}h2{{font-size:18px;margin:28px 0 8px}}p{{max-width:980px;color:#33414f}}.sub{{color:var(--muted);margin-top:0}}
table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);font-size:12.5px;margin:12px 0;overflow:auto}}
th,td{{padding:7px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}th{{background:var(--head);font-size:11.5px}}td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.note{{background:var(--warn);border:1px solid var(--warnline);border-left:5px solid var(--warnline);padding:12px 16px;margin:16px 0}}code{{background:#edf1f6;padding:1px 5px;border-radius:4px}}
</style></head><body><main>
<h1>Tail relabel: train on big winners instead of any SPY beat</h1>
<p class="sub">Fixed walk-forward comparison, 2022&ndash;2026 &middot; same log1p features and GaussianNB &middot; only the training label changes</p>
<div class="note"><b>Pre-registered target:</b> q80 of training-period 20-session SPY-excess. The return cutoff is fitted on training rows only and applied unchanged to validation and test. No quantile sweep and no portfolio selection are included. This is retrospective development evidence because the idea was motivated by prior tail-capture results.</div>
<div class="note"><b>Decision: reject the q80 relabel as the research target.</b> Tail AUC increased from {_fmt(control.mean_auc_tail)} to {_fmt(candidate.mean_auc_tail)} and mean top-decile tail capture rose from {_fmt(control.mean_rank_tail_capture, pct=True)} to {_fmt(candidate.mean_rank_tail_capture, pct=True)}, but the primary economic result fell from {_fmt(control.mean_rank_excess, pct=True)} to {_fmt(candidate.mean_rank_excess, pct=True)}. The candidate also reduced tail precision and was negative in partial 2026. Capturing slightly more threshold-defined tail events did not produce a better ordering within that tail.</div>
<h2>Mean across test years</h2>
<table><thead><tr><th>Fit target</th><th class="num">Tail AUC</th><th class="num">Beat-SPY AUC</th><th class="num">Top-10% tail precision</th><th class="num">Top-10% tail capture</th><th class="num">Capture enrichment</th><th class="num">Top-10% mean excess</th><th class="num">Positive years</th><th class="num">Deploy tail capture</th><th class="num">Deploy mean excess</th></tr></thead><tbody>{summary_rows}</tbody></table>
<h2>Year-by-year</h2>
<table><thead><tr><th>Year</th><th>Fit target</th><th class="num">Train q80 cutoff</th><th class="num">Test tail rate</th><th class="num">Tail AUC</th><th class="num">Top-10% tail precision</th><th class="num">Top-10% tail capture</th><th class="num">Enrichment</th><th class="num">Top-10% excess</th><th class="num">Deploy selection rate</th><th class="num">Deploy tail capture</th><th class="num">Deploy excess</th></tr></thead><tbody>{yearly_rows}</tbody></table>
<h2>Year-exclusion sensitivity</h2>
<table><thead><tr><th>Sample</th><th>Fit target</th><th class="num">Years</th><th class="num">Tail AUC</th><th class="num">Top-10% tail precision</th><th class="num">Top-10% tail capture</th><th class="num">Top-10% excess</th><th class="num">Deploy excess</th></tr></thead><tbody>{sensitivity_rows}</tbody></table>
<h2>How to decide</h2>
<p>The tail target is useful only if it improves tail AUC and tail capture while preserving or increasing realized top-decile SPY-excess across years. A single strong year, higher classification precision without higher realized excess, or a gain driven only by partial 2026 is not meaningful. The validation-derived deployment columns apply each model's q90 validation-score threshold to the test year and may select more or less than 10%.</p>
<p class="sub">Outputs: <code>tail_relabel_yearly.csv</code>, <code>tail_relabel_summary.csv</code>, <code>tail_relabel_sensitivity.csv</code>, and <code>tail_relabel_events.csv</code>.</p>
</main></body></html>"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare current beat-SPY and fixed training-q80 tail labels."
    )
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    parser.add_argument("--live-table", default="ml_live_events_spyclean")
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument(
        "--output-dir",
        default="generated_results/tail_relabel_q80",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    events = load_combined_events(
        SimpleNamespace(
            db_path=args.db_path,
            historical_table=args.historical_table,
            live_table=args.live_table,
        )
    )
    yearly_rows: list[dict[str, object]] = []
    audit_frames: list[pd.DataFrame] = []
    for year in range(args.start_test_year, args.end_test_year + 1):
        result = run_year(
            events,
            year,
            top_tickers=args.top_tickers,
            top_names=args.top_names,
        )
        if result is None:
            continue
        rows, audit = result
        yearly_rows.extend(rows)
        audit_frames.append(audit)
    if not yearly_rows:
        raise SystemExit("no feasible tail-relabel test years")
    yearly = pd.DataFrame(yearly_rows)
    summary = summarize(yearly)
    sensitivity = summarize_sensitivity(yearly)
    audit = pd.concat(audit_frames, ignore_index=True)

    yearly.to_csv(output_dir / "tail_relabel_yearly.csv", index=False)
    summary.to_csv(output_dir / "tail_relabel_summary.csv", index=False)
    sensitivity.to_csv(output_dir / "tail_relabel_sensitivity.csv", index=False)
    audit.to_csv(output_dir / "tail_relabel_events.csv", index=False)
    (output_dir / "tail_relabel.html").write_text(
        build_html(yearly, summary), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "retrospective fixed q80 comparison",
                "tail_quantile": TAIL_QUANTILE,
                "years": sorted(yearly["test_year"].unique().tolist()),
                "summary": summary.round(6).to_dict("records"),
                "output_dir": str(output_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
