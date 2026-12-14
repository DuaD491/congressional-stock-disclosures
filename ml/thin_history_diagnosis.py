"""Exact diagnosis of the thin-history / silent-features problem.

The missed-winners analysis showed winners get missed when the politician
history features are silent (neutral 0.5 skill, zero prior counts, no
committee match). This module decomposes WHY they are silent, row by row, and
splits the problem into fixable vs structural:

  identity_mismatch   the politician HAS earlier rows in the data, but under a
                      differently-normalized name key (nicknames, middle
                      names, ordering). FIXABLE: the repo's committee pipeline
                      already resolves these via ``name_variants`` + manual
                      Wikidata overrides — that machinery is simply not wired
                      into the history features' ``politician_name_key``.
  correctly_thin      no earlier rows exist at prediction time, but the same
                      key accrues rows later. NOT A BUG: point-in-time
                      semantics are behaving exactly as they must.
  single_appearance   the key never appears again; a genuinely new or
                      one-off discloser. STRUCTURAL: no fix can create
                      history that does not exist.
  prior_rows_exist    earlier rows exist under the SAME key yet skill is
                      still neutral (priors unlabeled, or their 20-session
                      exits postdate the filing). Semantics, not coverage.

For committee silence, rows with zero active committees at the trade date are
split by whether the politician EVER has committee data in the frame (if
never: likely a resolution/coverage gap; if sometimes: an informative zero).

Outputs quantify each class among missed winners, captured winners, and all
scored rows, estimate the RECOVERY UPPER BOUND (missed winners whose skill
features would become informative if alias groups were merged), and emit the
alias-pair list for manual review. Diagnosis only — wiring the fix into
``point_in_time`` is a modeling change requiring validation-only evaluation.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from audit_committee_identity_matches import name_variants
from committee_sector_features import manual_ids_for_name
from ml_core.datasets import load_combined_events
from ml_core.point_in_time import politician_name_key
from missed_winners_analysis import score_all_test_years

NEUTRAL = 0.5
ALIAS_REVIEW_COLS = ["alias_group", "n_keys", "keys", "raw_names"]


def build_alias_groups(names_by_key: dict[str, set[str]]) -> dict[str, int]:
    """Union-find over identity keys: two keys join one group when any of
    their raw names share a ``name_variants`` form or a manual Wikidata id."""
    keys = list(names_by_key)
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    variant_owner: dict[str, str] = {}
    id_owner: dict[str, str] = {}
    for key in keys:
        for raw in names_by_key[key]:
            for v in name_variants(raw):
                if v in variant_owner:
                    union(key, variant_owner[v])
                else:
                    variant_owner[v] = key
            for qid in manual_ids_for_name(raw):
                if qid in id_owner:
                    union(key, id_owner[qid])
                else:
                    id_owner[qid] = key
    roots = {}
    out = {}
    for k in keys:
        r = find(k)
        out[k] = roots.setdefault(r, len(roots))
    return out


def classify_rows(scored: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach silence flags + cause class to every scored row.

    History timelines come from the FULL combined event frame (all years), so
    "accrues rows later" is observable; prior-row counts for causes use
    filed_date strictly earlier than the row's filed_date (a diagnosis proxy
    for the exact skill-pool semantics, which additionally require the prior
    trade's exit to precede the filing)."""
    events = events.copy()
    events["pol_key"] = events["name"].map(politician_name_key)
    events["filed_date"] = pd.to_datetime(events["filed_date"])
    names_by_key = defaultdict(set)
    for name, key in zip(events["name"], events["pol_key"]):
        if isinstance(key, str):
            names_by_key[key].add(str(name))
    groups = build_alias_groups(dict(names_by_key))
    events["alias_group"] = events["pol_key"].map(groups)

    key_dates = events.groupby("pol_key")["filed_date"].apply(lambda s: np.sort(s.to_numpy()))
    group_dates = events.groupby("alias_group")["filed_date"].apply(lambda s: np.sort(s.to_numpy()))

    scored = scored.copy()
    scored["pol_key"] = scored["name"].map(politician_name_key)
    scored["alias_group"] = scored["pol_key"].map(groups)
    scored["filed_date"] = pd.to_datetime(scored["filed_date"])
    scored["skill_neutral"] = pd.to_numeric(scored["politician_skill_score_disclosure"], errors="coerce").eq(NEUTRAL)
    scored["prior_count_zero"] = pd.to_numeric(scored["politician_prior_known_trades_disclosure"], errors="coerce").eq(0)
    scored["no_committee_match"] = pd.to_numeric(scored["committee_sector_match_count"], errors="coerce").eq(0)
    scored["no_committee_data"] = pd.to_numeric(scored["active_committee_count_trade_date"], errors="coerce").eq(0)

    # This is deliberately a scored-window diagnostic, not a full committee
    # history audit: it asks whether the politician has any committee-bearing
    # row among the evaluated 2022-2026 events. A False value is therefore a
    # conservative coverage-gap proxy, not proof that no historical membership
    # exists anywhere in the underlying committee source.
    ever_committee = (
        scored.groupby("pol_key")["active_committee_count_trade_date"]
        .apply(lambda s: (pd.to_numeric(s, errors="coerce") > 0).any())
    )
    scored["politician_ever_has_committee_data"] = scored["pol_key"].map(ever_committee)

    def cause(row):
        if not row["skill_neutral"]:
            return "informative"
        kd = key_dates.get(row["pol_key"], np.array([], dtype="datetime64[ns]"))
        n_prior_key = int(np.searchsorted(kd, np.datetime64(row["filed_date"])))
        if n_prior_key > 0:
            return "prior_rows_exist_but_neutral"
        gd = group_dates.get(row["alias_group"], np.array([], dtype="datetime64[ns]"))
        n_prior_group = int(np.searchsorted(gd, np.datetime64(row["filed_date"])))
        if n_prior_group > 0:
            return "identity_mismatch_fixable"
        n_later_key = int(len(kd)) - int(np.searchsorted(kd, np.datetime64(row["filed_date"]), side="right"))
        if n_later_key > 0:
            return "correctly_thin_point_in_time"
        return "single_appearance"

    scored["neutral_cause"] = scored.apply(cause, axis=1)

    # Alias-pair review list: groups spanning >1 key.
    pairs = []
    by_group = defaultdict(list)
    for key, g in groups.items():
        by_group[g].append(key)
    for g, keys in by_group.items():
        if len(keys) > 1:
            all_names = sorted({n for k in keys for n in names_by_key[k]})
            pairs.append({"alias_group": g, "n_keys": len(keys), "keys": " | ".join(sorted(keys)),
                          "raw_names": " | ".join(all_names)})
    return scored, pd.DataFrame(pairs, columns=ALIAS_REVIEW_COLS)


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    subsets = {
        "all_test_rows": scored,
        "captured_winners": scored[scored["winner"] & scored["selected"]],
        "missed_winners": scored[scored["winner"] & ~scored["selected"]],
    }
    for name, g in subsets.items():
        n = len(g)
        if n == 0:
            continue
        causes = g["neutral_cause"].value_counts()
        rows.append(
            {
                "subset": name,
                "n": n,
                "skill_neutral": float(g["skill_neutral"].mean()),
                "prior_count_zero": float(g["prior_count_zero"].mean()),
                "no_committee_match": float(g["no_committee_match"].mean()),
                "no_committee_data_at_trade": float(g["no_committee_data"].mean()),
                "committee_silence_is_coverage_gap": float(
                    (g["no_committee_data"] & ~g["politician_ever_has_committee_data"].fillna(False)).mean()
                ),
                **{f"cause_{c}": int(causes.get(c, 0)) for c in (
                    "identity_mismatch_fixable", "correctly_thin_point_in_time",
                    "single_appearance", "prior_rows_exist_but_neutral")},
            }
        )
    return pd.DataFrame(rows)


def build_html(summary: pd.DataFrame, pairs: pd.DataFrame, scored: pd.DataFrame, *, recovery: dict) -> str:
    def pct(v, d=1):
        return "" if pd.isna(v) else f"{v*100:.{d}f}%"

    srows = "".join(
        f"<tr><td>{r.subset}</td><td class='num'>{r.n}</td><td class='num'>{pct(r.skill_neutral)}</td>"
        f"<td class='num'>{pct(r.prior_count_zero)}</td><td class='num'>{pct(r.no_committee_match)}</td>"
        f"<td class='num'>{pct(r.no_committee_data_at_trade)}</td><td class='num'>{pct(r.committee_silence_is_coverage_gap)}</td>"
        f"<td class='num'>{r.cause_identity_mismatch_fixable}</td><td class='num'>{r.cause_correctly_thin_point_in_time}</td>"
        f"<td class='num'>{r.cause_single_appearance}</td><td class='num'>{r.cause_prior_rows_exist_but_neutral}</td></tr>"
        for r in summary.itertuples(index=False)
    )
    if pairs.empty:
        prows = "<tr><td colspan='3'>No multi-key alias groups detected.</td></tr>"
    else:
        prows = "".join(
            f"<tr><td class='num'>{r.n_keys}</td><td>{r.keys}</td><td>{r.raw_names}</td></tr>"
            for r in pairs.sort_values("n_keys", ascending=False).head(40).itertuples(index=False)
        )
    mw = scored[scored["winner"] & ~scored["selected"]]
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thin-history diagnosis — fixable or structural?</title>
<style>
:root{{--bg:#f4f6f9;--paper:#fff;--ink:#16212b;--muted:#5b6b7b;--line:#dce3ec;--head:#eef2f7;--warnbg:#fdf3df;--warnln:#caa53d;--warnink:#5c4a18;--good:#e1f5ee;--goodln:#0f6e56}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Roboto,Arial,sans-serif;line-height:1.5}}
main{{max-width:1120px;margin:0 auto;padding:34px 22px 64px}}h1{{font-size:24px;margin:0 0 4px}}.sub{{color:var(--muted);margin:0 0 16px}}
h2{{font-size:18px;margin:26px 0 6px;padding-bottom:5px;border-bottom:2px solid var(--line)}}p{{color:#33414f;max-width:960px}}
table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:12.5px;margin:12px 0}}
th,td{{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left}}th{{background:var(--head);font-weight:700;font-size:11.5px}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.warn{{background:var(--warnbg);border:1px solid var(--warnln);border-left:5px solid var(--warnln);border-radius:8px;padding:12px 16px;margin:16px 0;color:var(--warnink)}}
.good{{background:var(--good);border:1px solid var(--goodln);border-left:5px solid var(--goodln);border-radius:8px;padding:12px 16px;margin:16px 0;color:#04342c}}
code{{background:#eef2f7;border:1px solid var(--line);border-radius:5px;padding:1px 5px;font-size:11.5px}}
</style></head><body><main>
<h1>Why the history features go silent — and what is fixable</h1>
<p class="sub">Every scored test row 2022&ndash;2026, silence flags + cause classes &middot; alias detection via the committee pipeline's own <code>name_variants</code> + manual Wikidata overrides</p>
<h2>The precise gap</h2>
<p>The history features (<code>politician_skill_score_*</code>, <code>politician_prior_known_trades_*</code>) match politicians with a plain sorted-token key (<code>politician_name_key</code>), which can break on nicknames and middle names ("Pete Stauber" &ne; "Peter Allen Stauber"). The committee features already contain broader <code>name_variants</code> + manual Wikidata overrides. This diagnostic tests the resulting upper bound; in the current combined event frame it finds <b>zero multi-key alias groups and zero alias-fixable missed winners</b>, so no history-key change is proposed.</p>
<h2>Decomposition (cause counts are among skill-neutral rows in each subset)</h2>
<table><thead><tr><th>Subset</th><th class="num">n</th><th class="num">Skill neutral</th><th class="num">Prior count 0</th>
<th class="num">No committee match</th><th class="num">No committee data at trade</th><th class="num">&hellip;of which coverage gap</th>
<th class="num">Identity mismatch (FIXABLE)</th><th class="num">Correctly thin (point-in-time)</th><th class="num">Single appearance (structural)</th><th class="num">Priors exist, still neutral</th></tr></thead>
<tbody>{srows}</tbody></table>
<div class="good"><b>Recovery upper bound.</b> Of the {recovery['missed_winners']} missed winners, {recovery['mw_skill_neutral']} have neutral skill; merging the alias groups would give <b>{recovery['mw_fixable']}</b> of them ({pct(recovery['mw_fixable_share'])} of neutral-skill missed winners, {pct(recovery['mw_fixable_of_all'])} of all missed winners) at least one earlier disclosure to compute history from. This is an UPPER bound on what identity fixing alone can recover — whether informative history changes their scores enough to enter the top decile requires re-running the model, a validation-only follow-up.</div>
<h2>Alias groups spanning multiple keys (manual review, top 40)</h2>
<table><thead><tr><th class="num">Keys</th><th>Identity keys bridged</th><th>Raw names</th></tr></thead><tbody>{prows}</tbody></table>
<div class="warn"><b>Read with care.</b> "Correctly thin" rows are NOT a data problem: point-in-time semantics must not know the future. "Single appearance" politicians cannot be fixed by any matching. Prior-row counts here use filed-date ordering (the exact skill pool additionally requires the prior trade's 20-session exit to precede the filing, so the fixable counts are a slight over-estimate). "Ever has committee data" is measured only inside the scored 2022&ndash;2026 event window; its coverage-gap rate is a conservative proxy, not a full-history committee audit. Wiring alias resolution into <code>point_in_time</code> changes features and therefore requires validation-only evaluation before any performance claim. Diagnosis on retrospective 2022&ndash;2026 data.</div>
<p class="sub">Source: <code>ml/thin_history_diagnosis.py</code>. Data: <code>thin_history_summary.csv</code>, <code>alias_groups_review.csv</code>, per-row causes in <code>thin_history_rows.csv</code>.</p>
</main></body></html>"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Diagnose thin-history feature silence: fixable vs structural.")
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    parser.add_argument("--live-table", default="ml_live_events_spyclean")
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--output-dir", default="generated_results/thin_history_diagnosis")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    events = load_combined_events(
        SimpleNamespace(db_path=args.db_path, historical_table=args.historical_table, live_table=args.live_table)
    )
    scored = score_all_test_years(
        events,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
    )
    scored, pairs = classify_rows(scored, events)
    summary = summarize(scored)

    mw = scored[scored["winner"] & ~scored["selected"]]
    mw_neutral = mw[mw["skill_neutral"]]
    recovery = {
        "missed_winners": int(len(mw)),
        "mw_skill_neutral": int(len(mw_neutral)),
        "mw_fixable": int((mw_neutral["neutral_cause"] == "identity_mismatch_fixable").sum()),
    }
    recovery["mw_fixable_share"] = recovery["mw_fixable"] / recovery["mw_skill_neutral"] if recovery["mw_skill_neutral"] else float("nan")
    recovery["mw_fixable_of_all"] = recovery["mw_fixable"] / recovery["missed_winners"] if recovery["missed_winners"] else float("nan")

    summary.to_csv(out / "thin_history_summary.csv", index=False)
    pairs.to_csv(out / "alias_groups_review.csv", index=False)
    keep = ["test_year", "ticker_normalized", "name", "filed_date", "score_percentile", "selected", "winner",
            "excess", "pol_key", "alias_group", "skill_neutral", "prior_count_zero", "no_committee_match",
            "no_committee_data", "politician_ever_has_committee_data", "neutral_cause"]
    scored[[c for c in keep if c in scored.columns]].to_csv(out / "thin_history_rows.csv", index=False)
    (out / "thin_history_diagnosis.html").write_text(
        build_html(summary, pairs, scored, recovery=recovery), encoding="utf-8"
    )

    print(json.dumps({
        "summary": summary.round(4).to_dict("records"),
        "alias_groups_multi_key": int(len(pairs)),
        "recovery": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in recovery.items()},
        "output_dir": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
