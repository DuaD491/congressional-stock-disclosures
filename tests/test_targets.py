"""Tests for leakage-safe return-tail target construction."""

import pandas as pd
import pytest

from ml_core.targets import (
    TAIL_LABEL_COL,
    attach_tail_label,
    build_tail_labeled_splits,
    fit_tail_threshold,
)


def _frame(values):
    return pd.DataFrame({"excess_return_20d": values})


def test_tail_threshold_is_fitted_on_training_rows_only():
    train = _frame([0.00, 0.01, 0.02, 0.03, 0.10])
    validation = _frame([-5.0, 5.0])
    test = _frame([-10.0, 10.0])

    train_l, validation_l, test_l, threshold = build_tail_labeled_splits(
        train,
        validation,
        test,
        quantile=0.80,
    )

    assert threshold == pytest.approx(0.044)
    assert train_l[TAIL_LABEL_COL].tolist() == [0, 0, 0, 0, 1]
    assert validation_l[TAIL_LABEL_COL].tolist() == [0, 1]
    assert test_l[TAIL_LABEL_COL].tolist() == [0, 1]

    # Changing only future returns cannot change the fitted threshold.
    _, _, _, changed_threshold = build_tail_labeled_splits(
        train,
        _frame([-500.0, 500.0]),
        _frame([-1000.0, 1000.0]),
        quantile=0.80,
    )
    assert changed_threshold == pytest.approx(threshold)


def test_tail_label_uses_fixed_threshold_inclusively():
    labeled = attach_tail_label(_frame([0.049, 0.050, 0.051]), threshold=0.050)
    assert labeled[TAIL_LABEL_COL].tolist() == [0, 1, 1]


@pytest.mark.parametrize("quantile", [0.0, 1.0, -0.1, 1.1])
def test_tail_quantile_must_be_strictly_inside_unit_interval(quantile):
    with pytest.raises(ValueError, match="strictly between"):
        fit_tail_threshold(_frame([0.0, 0.1]), quantile=quantile)


def test_tail_label_rejects_nonfinite_outcomes():
    with pytest.raises(ValueError, match="finite excess returns"):
        attach_tail_label(_frame([0.01, None]), threshold=0.05)
