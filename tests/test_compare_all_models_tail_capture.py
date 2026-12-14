import pandas as pd
import pytest

from compare_all_models_tail_capture import render_html, summarize


def _yearly_rows() -> pd.DataFrame:
    rows = []
    for model, recalls, excesses in (
        ("gaussian_nb", (0.10, 0.20), (0.01, 0.03)),
        ("gaussian_nb_log1p", (0.12, 0.14), (0.02, -0.01)),
    ):
        for offset, (recall, excess) in enumerate(
            zip(recalls, excesses, strict=True)
        ):
            rows.append(
                {
                    "test_year": 2020 + offset,
                    "model": model,
                    "test_events": 100,
                    "auc": 0.52 + offset / 100,
                    "top_decile_beat_spy_precision": 0.55,
                    "top_decile_excess": excess,
                    "selected_count": 10,
                    "actual_tail_count": 10,
                    "overlap_count": int(round(recall * 10)),
                    "selected_share": 0.10,
                    "tail_recall": recall,
                    "capture_lift": recall / 0.10,
                }
            )
    return pd.DataFrame(rows)


def test_summarize_uses_equal_year_and_pooled_tail_capture():
    summary = summarize(_yearly_rows()).set_index("model")

    gnb = summary.loc["gaussian_nb"]
    assert gnb["mean_tail_capture"] == pytest.approx(0.15)
    assert gnb["median_tail_capture"] == pytest.approx(0.15)
    assert gnb["pooled_tail_capture"] == pytest.approx(0.15)
    assert gnb["mean_capture_lift"] == pytest.approx(1.5)
    assert gnb["positive_top_decile_excess_years"] == 2


def test_render_html_defines_tail_capture_and_keeps_portfolio_out():
    yearly = _yearly_rows()
    report = render_html(yearly, summarize(yearly))

    assert "Tail capture in plain language" in report
    assert "random ten-percent selection" in report
    assert "Beat-SPY precision" in report
    assert "does not measure portfolio return" in report
