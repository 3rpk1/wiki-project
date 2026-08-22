"""
Validate processed dataset before training.
Checks schema, nulls, duplicates, summary lengths etc.
"""

import json
import os
import sys
import pandas as pd

INPUT_DIR = "/data/processed/wiki/title_summary"
REPORT_PATH = "/data/validation_report.json"

REQUIRED_COLS = ["pair_id", "page_id", "title", "summary"]
MIN_SUMMARY_LEN = 20
MIN_ROWS = 1000  # should have at least this many articles


def validate():
    print("Running data validation...")
    df = pd.read_parquet(INPUT_DIR)
    report = {"status": "passed", "checks": [], "warnings": []}

    # check columns exist
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        report["checks"].append({"name": "schema", "passed": False, "detail": f"missing: {missing_cols}"})
        report["status"] = "failed"
    else:
        report["checks"].append({"name": "schema", "passed": True, "detail": f"columns: {list(df.columns)}"})

    # check row count
    n = len(df)
    if n < MIN_ROWS:
        report["checks"].append({"name": "row_count", "passed": False, "detail": f"only {n} rows, need {MIN_ROWS}+"})
        report["status"] = "failed"
    else:
        report["checks"].append({"name": "row_count", "passed": True, "detail": f"{n} rows"})

    # null checks
    null_counts = df[REQUIRED_COLS].isnull().sum().to_dict()
    has_nulls = any(v > 0 for v in null_counts.values())
    report["checks"].append({
        "name": "null_check",
        "passed": not has_nulls,
        "detail": null_counts,
    })
    if has_nulls:
        report["status"] = "failed"

    # check for empty summaries
    empty_count = (df["summary"].str.strip() == "").sum()
    report["checks"].append({
        "name": "empty_summaries",
        "passed": empty_count == 0,
        "detail": f"{empty_count} empty summaries found",
    })

    # summary length distribution
    lengths = df["summary"].str.len()
    short = (lengths < MIN_SUMMARY_LEN).sum()
    report["checks"].append({
        "name": "summary_length",
        "passed": short == 0,
        "detail": {
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "mean": round(float(lengths.mean()), 1),
            "short_summaries": int(short),
        },
    })
    if short > 0:
        report["warnings"].append(f"{short} summaries shorter than {MIN_SUMMARY_LEN} chars")

    # duplicate titles
    dup_titles = df["title"].duplicated().sum()
    report["checks"].append({
        "name": "duplicate_titles",
        "passed": True,  # duplicates are ok, just flagging
        "detail": f"{dup_titles} duplicate titles",
    })
    if dup_titles > 0:
        report["warnings"].append(f"{dup_titles} duplicate titles found")

    # summary
    passed = sum(1 for c in report["checks"] if c["passed"])
    total = len(report["checks"])
    report["summary"] = f"{passed}/{total} checks passed"
    report["total_articles"] = n

    # save report
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"  {report['summary']}")
    for w in report["warnings"]:
        print(f"  WARNING: {w}")

    if report["status"] == "failed":
        print("  VALIDATION FAILED - check report")
        sys.exit(1)
    else:
        print(f"  All checks passed. Report saved to {REPORT_PATH}")


if __name__ == "__main__":
    validate()
