import argparse
import csv
import re
import subprocess
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml


DEFAULT_REPO = "/tmp/congress-legislators"
DEFAULT_START_DATE = "2019-01-03"
DEFAULT_OUTPUT = "data/processed/committee_memberships_us_congress_legislators_snapshots.csv"
YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build inferred committee membership intervals from the "
            "unitedstates/congress-legislators git history."
        )
    )
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=date.today().isoformat())
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--include-subcommittees",
        action="store_true",
        help="Include subcommittee memberships. Default is top-level committees only.",
    )
    return parser


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


def git_show_yaml(repo: Path, commit: str, path: str):
    content = git(repo, "show", f"{commit}:{path}")
    return yaml.load(content, Loader=YAML_LOADER)


def parse_commit_date(value: str) -> date:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).date()


def snapshot_commits(repo: Path, start: date, end: date) -> list[dict[str, str]]:
    log = git(
        repo,
        "log",
        "--reverse",
        "--format=%H%x09%cI%x09%s",
        "--",
        "committee-membership-current.yaml",
    )
    by_date: dict[date, dict[str, str]] = {}
    for line in log.splitlines():
        commit, committed_at, subject = line.split("\t", 2)
        commit_date = parse_commit_date(committed_at)
        if start <= commit_date <= end:
            by_date[commit_date] = {
                "commit": commit,
                "snapshot_date": commit_date.isoformat(),
                "commit_subject": subject,
            }
    return [by_date[key] for key in sorted(by_date)]


def clean_name(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def ascii_name(value: str) -> str:
    return clean_name(value).lower()


def committee_label(value: str) -> str:
    text = clean_name(value).upper()
    text = re.sub(r"^HOUSE COMMITTEE ON\s+", "", text)
    text = re.sub(r"^SENATE COMMITTEE ON\s+", "", text)
    text = re.sub(r"^HOUSE COMMITTEE\s+", "", text)
    text = re.sub(r"^SENATE COMMITTEE\s+", "", text)
    text = re.sub(r"^COMMITTEE ON\s+", "", text)
    return f"{text} (Committee)"


def congress_number(snapshot_date: date) -> str:
    year = snapshot_date.year
    if (snapshot_date.month, snapshot_date.day) < (1, 3):
        year -= 1
    number = ((year - 1789) // 2) + 1
    return f"{number}th Congress"


def build_legislator_index(repo: Path, commit: str = "HEAD") -> dict[str, dict[str, str]]:
    legislators = []
    for path in ("legislators-current.yaml", "legislators-historical.yaml"):
        data = git_show_yaml(repo, commit, path)
        legislators.extend(data or [])

    index = {}
    for legislator in legislators:
        ids = legislator.get("id") or {}
        bioguide = ids.get("bioguide")
        if not bioguide:
            continue
        name = legislator.get("name") or {}
        full_name = (
            name.get("official_full")
            or " ".join(part for part in [name.get("first"), name.get("middle"), name.get("last")] if part)
            or name.get("last")
            or ""
        )
        index[bioguide] = {
            "bioguide_id": bioguide,
            "wikidata_id": ids.get("wikidata") or "",
            "name": clean_name(full_name),
            "name_ascii": ascii_name(full_name),
        }
    return index


def build_committee_index(repo: Path, commit: str) -> dict[str, dict[str, str]]:
    committees = git_show_yaml(repo, commit, "committees-current.yaml") or []
    index = {}
    for committee in committees:
        chamber = "House" if committee.get("type") == "house" else "Senate"
        name = clean_name(committee.get("name") or "")
        top_ids = [committee.get("thomas_id"), committee.get("house_committee_id"), committee.get("senate_committee_id")]
        for committee_id in top_ids:
            if committee_id:
                index[committee_id] = {
                    "committee_id": committee_id,
                    "committee_name": name,
                    "position_english": committee_label(name),
                    "position_original": name,
                    "chamber": chamber,
                    "subcommittee": "No",
                }

        top_thomas_id = committee.get("thomas_id")
        for subcommittee in committee.get("subcommittees", []) or []:
            sub_name = clean_name(subcommittee.get("name") or "")
            full_name = f"{name} / {sub_name}"
            if top_thomas_id and subcommittee.get("thomas_id"):
                subcommittee_id = f"{top_thomas_id}{subcommittee.get('thomas_id')}"
                index[subcommittee_id] = {
                    "committee_id": subcommittee_id,
                    "committee_name": full_name,
                    "position_english": committee_label(full_name),
                    "position_original": full_name,
                    "chamber": chamber,
                    "subcommittee": "Yes",
                }
    return index


def role_english(member: dict[str, object]) -> str:
    title = clean_name(member.get("title") or "")
    if title:
        return title
    return "Member"


def party_short(member: dict[str, object]) -> str:
    party = clean_name(member.get("party") or "")
    if party == "majority":
        return "majority"
    if party == "minority":
        return "minority"
    return party


def snapshot_rows(
    repo: Path,
    snapshot: dict[str, str],
    start_date: date,
    end_date: date,
    include_subcommittees: bool,
    legislators: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    commit = snapshot["commit"]
    committees = build_committee_index(repo, commit)
    memberships = git_show_yaml(repo, commit, "committee-membership-current.yaml") or {}
    congress = congress_number(start_date)

    rows = []
    for committee_id, members in memberships.items():
        committee = committees.get(committee_id)
        if not committee:
            continue
        if committee["subcommittee"] == "Yes" and not include_subcommittees:
            continue
        for member in members or []:
            bioguide = member.get("bioguide")
            legislator = legislators.get(bioguide or "")
            if not legislator:
                continue
            rows.append(
                {
                    "source_row_id": f"congress-legislators:{commit}:{committee_id}:{bioguide}",
                    "name": legislator["name"],
                    "name_ascii": legislator["name_ascii"],
                    "chamber": committee["chamber"],
                    "country": f"USA ({committee['chamber']})",
                    "start_date": start_date.isoformat(),
                    "end_date": end_date.isoformat(),
                    "position_english": committee["position_english"],
                    "position_original": committee["position_original"],
                    "policy_area": "",
                    "subcommittee": committee["subcommittee"],
                    "role_english": role_english(member),
                    "role_original": role_english(member),
                    "party_short": party_short(member),
                    "party_english": "",
                    "leg_term_years": "",
                    "leg_term_ind": congress,
                    "wikidata_id": legislator["wikidata_id"],
                    "bioguide_id": legislator["bioguide_id"],
                    "committee_id": committee["committee_id"],
                    "source": "unitedstates/congress-legislators",
                    "snapshot_commit": commit,
                    "snapshot_date": snapshot["snapshot_date"],
                    "commit_subject": snapshot["commit_subject"],
                    "date_inference": "git_snapshot_interval",
                }
            )
    return rows


def fieldnames() -> list[str]:
    return [
        "source_row_id",
        "name",
        "name_ascii",
        "chamber",
        "country",
        "start_date",
        "end_date",
        "position_english",
        "position_original",
        "policy_area",
        "subcommittee",
        "role_english",
        "role_original",
        "party_short",
        "party_english",
        "leg_term_years",
        "leg_term_ind",
        "wikidata_id",
        "bioguide_id",
        "committee_id",
        "source",
        "snapshot_commit",
        "snapshot_date",
        "commit_subject",
        "date_inference",
    ]


def main() -> None:
    args = build_parser().parse_args()
    repo = Path(args.repo)
    start = date.fromisoformat(args.start_date)
    end = date.fromisoformat(args.end_date)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    snapshots = snapshot_commits(repo, start, end)
    legislators = build_legislator_index(repo)
    rows = []
    for index, snapshot in enumerate(snapshots):
        if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(snapshots):
            print(
                {
                    "snapshot_index": index + 1,
                    "snapshot_count": len(snapshots),
                    "snapshot_date": snapshot["snapshot_date"],
                },
                flush=True,
            )
        snapshot_start = date.fromisoformat(snapshot["snapshot_date"])
        if index + 1 < len(snapshots):
            next_start = date.fromisoformat(snapshots[index + 1]["snapshot_date"])
            snapshot_end = next_start - timedelta(days=1)
        else:
            snapshot_end = end
        if snapshot_end < snapshot_start:
            continue
        rows.extend(
            snapshot_rows(
                repo,
                snapshot,
                snapshot_start,
                snapshot_end,
                args.include_subcommittees,
                legislators,
            )
        )

    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames())
        writer.writeheader()
        writer.writerows(rows)

    print(
        {
            "snapshots": len(snapshots),
            "rows": len(rows),
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "include_subcommittees": args.include_subcommittees,
            "output": str(output),
        }
    )


if __name__ == "__main__":
    main()
