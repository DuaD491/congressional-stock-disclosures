"""Fetch per-company earnings-event dates from SEC EDGAR (official JSON API).

Downloads, for every distinct ticker in the ML event tables, the company's
filing history from the SEC submissions API and keeps the earnings-relevant
forms: 10-Q and 10-K (quarterly/annual reports — the cadence anchors) and 8-K
(with its item codes; item 2.02 = "Results of Operations and Financial
Condition", the earnings press-release filing). A filing date is point-in-time
BY CONSTRUCTION: it is the moment the information became public.

Sources (no third-party package; plain requests against sec.gov):
  https://www.sec.gov/files/company_tickers.json          ticker -> CIK map
  https://data.sec.gov/submissions/CIK##########.json      filing history
  (+ the older-page files listed under filings.files)

SEC fair-use rules: a descriptive User-Agent with a contact address is
REQUIRED (--identity), and requests are throttled to ~8/s. The full run over
~2,100 tickers takes roughly 10-25 minutes and is RESUME-SAFE: tickers already
present in the output CSV (or recorded as unmapped) are skipped, so the
command can simply be re-run after an interruption.

Outputs (data/processed/):
  edgar_earnings_events.csv   ticker, cik, form, filing_date, items, is_results_8k
  edgar_ticker_coverage.csv   per-ticker mapping/fetch status + event counts

This is INGESTION ONLY (no modeling). The attribution analysis that consumes
it is ml/earnings_attribution.py.
"""
import argparse
import json
import sqlite3
import time
from pathlib import Path

import pandas as pd
import requests

EARNINGS_FORMS = {"10-Q", "10-K", "8-K"}
MIN_DATE = "2014-01-01"
BASE_SLEEP = 0.13  # ~8 requests/second, under SEC's 10/s limit

MAP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"


def load_event_tickers(db_path: str) -> list[str]:
    con = sqlite3.connect(db_path)
    rows = con.execute(
        "SELECT DISTINCT ticker_normalized FROM ml_baseline_events "
        "UNION SELECT DISTINCT ticker_normalized FROM ml_live_events"
    ).fetchall()
    con.close()
    return sorted({str(r[0]).strip().upper() for r in rows if r[0]})


def _get(session: requests.Session, url: str, *, retries: int = 4) -> requests.Response | None:
    for attempt in range(retries):
        try:
            resp = session.get(url, timeout=30)
        except requests.RequestException:
            time.sleep(2.0 * (attempt + 1))
            continue
        if resp.status_code == 200:
            return resp
        if resp.status_code in (403, 429, 503):
            time.sleep(3.0 * (attempt + 1))
            continue
        return None
    return None


def build_ticker_cik_map(session: requests.Session) -> dict[str, int]:
    resp = _get(session, MAP_URL)
    if resp is None:
        raise SystemExit("could not download company_tickers.json — check network/identity")
    raw = resp.json()
    mapping: dict[str, int] = {}
    for entry in raw.values():
        mapping[str(entry["ticker"]).upper()] = int(entry["cik_str"])
    return mapping


def resolve_cik(ticker: str, mapping: dict[str, int]) -> int | None:
    """Direct match, then the usual class-share punctuation variants."""
    for candidate in (ticker, ticker.replace(".", "-"), ticker.replace("-", "."),
                      ticker.replace(".", ""), ticker.replace("-", "")):
        if candidate in mapping:
            return mapping[candidate]
    return None


def extract_events(payload: dict) -> list[dict]:
    """Earnings-relevant filings from one submissions JSON block (column arrays)."""
    out: list[dict] = []
    forms = payload.get("form", [])
    dates = payload.get("filingDate", [])
    items = payload.get("items", [""] * len(forms))
    for form, date, item in zip(forms, dates, items):
        base = str(form).split("/")[0]  # 10-K/A -> 10-K (amendments share the slot; flagged below)
        if base not in EARNINGS_FORMS or str(date) < MIN_DATE:
            continue
        out.append(
            {
                "form": str(form),
                "filing_date": str(date),
                "items": str(item or ""),
                "is_results_8k": int(base == "8-K" and "2.02" in str(item or "")),
            }
        )
    return out


def fetch_company_events(session: requests.Session, cik: int) -> list[dict] | None:
    resp = _get(session, SUBMISSIONS_URL.format(name=f"CIK{cik:010d}.json"))
    if resp is None:
        return None
    doc = resp.json()
    events = extract_events(doc.get("filings", {}).get("recent", {}))
    # Older filings live in additional paginated files; fetch any that could
    # still contain >= MIN_DATE rows (filterable via the listed date range).
    for extra in doc.get("filings", {}).get("files", []):
        if str(extra.get("filingTo", "9999")) < MIN_DATE:
            continue
        time.sleep(BASE_SLEEP)
        resp2 = _get(session, SUBMISSIONS_URL.format(name=extra["name"]))
        if resp2 is not None:
            events.extend(extract_events(resp2.json()))
    return events


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch EDGAR 10-Q/10-K/8-K filing dates for event tickers.")
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--identity", required=True,
                        help="Contact string for the SEC User-Agent header, e.g. 'name@email.com'.")
    parser.add_argument("--out-events", default="data/processed/edgar_earnings_events.csv")
    parser.add_argument("--out-coverage", default="data/processed/edgar_ticker_coverage.csv")
    parser.add_argument("--limit", type=int, default=0, help="Optional ticker cap for a smoke run.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    events_path = Path(args.out_events)
    coverage_path = Path(args.out_coverage)
    events_path.parent.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": f"america-thesis-research {args.identity}",
                            "Accept-Encoding": "gzip, deflate"})

    tickers = load_event_tickers(args.db_path)
    if args.limit:
        tickers = tickers[: args.limit]

    done: set[str] = set()
    if events_path.exists():
        done |= set(pd.read_csv(events_path, usecols=["ticker"])["ticker"].astype(str).unique())
    if coverage_path.exists():
        cov_prev = pd.read_csv(coverage_path)
        done |= set(cov_prev[cov_prev["status"] != "fetch_error"]["ticker"].astype(str))
    pending = [t for t in tickers if t not in done]
    print(f"tickers total={len(tickers)} done={len(tickers) - len(pending)} pending={len(pending)}")

    mapping = build_ticker_cik_map(session)
    ev_rows: list[dict] = []
    cov_rows: list[dict] = []
    started = time.time()
    for i, ticker in enumerate(pending, 1):
        cik = resolve_cik(ticker, mapping)
        if cik is None:
            cov_rows.append({"ticker": ticker, "cik": "", "status": "unmapped", "n_events": 0})
        else:
            time.sleep(BASE_SLEEP)
            events = fetch_company_events(session, cik)
            if events is None:
                cov_rows.append({"ticker": ticker, "cik": cik, "status": "fetch_error", "n_events": 0})
            else:
                for e in events:
                    ev_rows.append({"ticker": ticker, "cik": cik, **e})
                cov_rows.append({"ticker": ticker, "cik": cik, "status": "ok", "n_events": len(events)})
        if i % 25 == 0 or i == len(pending):
            # Flush incrementally so interruptions lose at most 25 tickers.
            if ev_rows:
                pd.DataFrame(ev_rows).to_csv(events_path, mode="a", index=False,
                                             header=not events_path.exists())
                ev_rows = []
            if cov_rows:
                pd.DataFrame(cov_rows).to_csv(coverage_path, mode="a", index=False,
                                              header=not coverage_path.exists())
                cov_rows = []
            rate = i / max(time.time() - started, 1e-9)
            print(f"  {i}/{len(pending)} tickers ({rate:.1f}/s)", flush=True)

    cov = pd.read_csv(coverage_path) if coverage_path.exists() else pd.DataFrame()
    if not cov.empty:
        print(json.dumps({
            "tickers": int(len(cov)),
            "ok": int((cov.status == "ok").sum()),
            "unmapped": int((cov.status == "unmapped").sum()),
            "fetch_error": int((cov.status == "fetch_error").sum()),
            "total_events": int(cov.n_events.sum()),
            "events_csv": str(events_path),
        }, indent=2))


if __name__ == "__main__":
    main()
