# Congressional Stock Disclosure Ranking

Research code for my bachelor’s thesis in Information Engineering at the
Technical University of Munich, graded 1.0.

The project studies whether U.S. congressional stock purchase disclosures
can help rank stocks by expected outperformance over the next 20 trading
sessions. The thesis used 17,491 labeled purchases and evaluated the models
chronologically from 2020 through 2025.

## What to look at

| Area | Implementation |
|---|---|
| Disclosure parsing and market data | [Ingestion package](congress_ptr/) |
| Features built from information available at filing | [Point-in-time features](ml/ml_core/point_in_time.py) |
| Chronological model evaluation | [Dataset and splits](ml/ml_core/datasets.py), [model comparison](ml/compare_all_models_threshold_portfolios.py) |
| Cash, order fills, exits and costs | [Portfolio simulator](ml/ml_core/portfolio.py) |
| Thesis model and threshold results | [Aggregate results](results/proposed_gnb_main_20260807/threshold_summary.csv), [yearly results](results/proposed_gnb_main_20260807/threshold_yearly.csv) |

For the thesis dataset and retrospective ranking, the top decile of
Gaussian Naive Bayes scores averaged 2.51 percentage points of excess
return versus SPY over the next 20 trading sessions, with the six years
weighted equally. The aggregate table stores returns as fractions, so
0.0251 corresponds to 2.51 percentage points.

## Run the regression tests

From the repository root with Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
PYTHONPATH=ml .venv/bin/python -m pytest tests -q
```

This copy was verified locally with 386 passing tests and two skips.
Full replays require the frozen input database documented in the thesis
submission. The portfolio copy contains source code and aggregate outputs.

## Related paper

Vlad Dumitrescu, Ahmad Hafez, and Amr Alanwar,
*Ranking U.S. Congressional Stock Purchases at Disclosure for Market
Outperformance*. Accepted as a full paper at IEEE SSCI 2027, CIFEr Symposium.
The conference paper uses a later research snapshot.
