"""Tests for the thin-history alias grouping and cause classification."""
import pandas as pd

from thin_history_diagnosis import build_alias_groups, classify_rows


def test_alias_groups_bridge_middle_names_and_manual_overrides():
    names_by_key = {
        "allen peter stauber": {"Hon. Peter Allen Stauber"},
        "pete stauber": {"Pete Stauber"},               # nickname: bridged by manual override
        "pat roberts": {"Roberts, Pat", "Hon. Pat Roberts"},
        "ashley moody": {"Moody Ashley B."},            # no alias anywhere
    }
    groups = build_alias_groups(names_by_key)
    assert groups["allen peter stauber"] == groups["pete stauber"]   # via EXTRA_WIKIDATA_OVERRIDES
    assert groups["ashley moody"] != groups["pat roberts"]


def test_classify_rows_causes():
    # Combined events: history for "Pete Stauber" in 2020-2021; a scored 2022 row
    # under "Peter Allen Stauber" (alias) -> identity_mismatch_fixable.
    # "New Person" appears 2022 and again 2023 -> correctly_thin at their first row.
    # "One Off" appears once -> single_appearance.
    events = pd.DataFrame(
        {
            "name": ["Pete Stauber", "Pete Stauber", "Hon. Peter Allen Stauber", "New Person", "New Person", "One Off"],
            "filed_date": pd.to_datetime(
                ["2020-05-01", "2021-06-01", "2022-03-01", "2022-04-01", "2023-05-01", "2022-07-01"]
            ),
        }
    )
    scored = pd.DataFrame(
        {
            "name": ["Hon. Peter Allen Stauber", "New Person", "One Off", "Pete Stauber"],
            "filed_date": pd.to_datetime(["2022-03-01", "2022-04-01", "2022-07-01", "2021-06-01"]),
            "politician_skill_score_disclosure": [0.5, 0.5, 0.5, 0.62],
            "politician_prior_known_trades_disclosure": [0, 0, 0, 3],
            "committee_sector_match_count": [0, 0, 1, 2],
            "active_committee_count_trade_date": [0, 2, 3, 2],
            "winner": [True, True, False, True],
            "selected": [False, False, False, True],
            "excess": [0.1, 0.05, -0.02, 0.08],
        }
    )
    out, pairs = classify_rows(scored, events)
    causes = out.set_index("name")["neutral_cause"]
    assert causes["Hon. Peter Allen Stauber"] == "identity_mismatch_fixable"
    assert causes["New Person"] == "correctly_thin_point_in_time"
    assert causes["One Off"] == "single_appearance"
    assert causes["Pete Stauber"] == "informative"       # skill not neutral
    assert (pairs["n_keys"] >= 2).all()


def test_committee_coverage_proxy_is_limited_to_scored_window():
    events = pd.DataFrame(
        {
            "name": ["Earlier Member", "Earlier Member"],
            "filed_date": pd.to_datetime(["2020-01-01", "2022-01-01"]),
        }
    )
    scored = pd.DataFrame(
        {
            "name": ["Earlier Member"],
            "filed_date": pd.to_datetime(["2022-01-01"]),
            "politician_skill_score_disclosure": [0.5],
            "politician_prior_known_trades_disclosure": [0],
            "committee_sector_match_count": [0],
            "active_committee_count_trade_date": [0],
            "winner": [True],
            "selected": [False],
            "excess": [0.05],
        }
    )

    out, pairs = classify_rows(scored, events)

    # This diagnostic intentionally measures committee evidence only within
    # the scored input. Documentation treats False as a conservative proxy,
    # not proof that no historical committee membership exists.
    assert not bool(out.loc[0, "politician_ever_has_committee_data"])
    assert pairs.empty
    assert pairs.columns.tolist() == ["alias_group", "n_keys", "keys", "raw_names"]
