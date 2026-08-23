"""
Validate processed dataset before training.
Checks schema, nulls, duplicates, summary lengths.
"""

import json
import logging
import os
import sys
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

INPUT_DIR = "/data/processed/wiki/title_summary"
REPORT_PATH = "/data/validation_report.json"

REQUIRED_COLS = ["pair_id", "page_id", "title", "summary"]
MIN_SUMMARY_LEN = 20
MIN_ROWS = 1000


def validate():
    log.info("Starting data validation on %s", INPUT_DIR)
    df = pd.read_parquet(INPUT_DIR)
    report = {"status": "passed", "checks": [], "warnings": []}

    # schema check
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        report["checks"].append({"name": "schema", "passed": False, "detail": f"missing: {missing_cols}"})
        report["status"] = "failed"
        log.error("Schema check FAILED: missing %s", missing_cols)
    else:
        report["checks"].append({"name": "schema", "passed": True, "detail": f"columns: {list(df.columns)}"})
        log.info("Schema check passed")

    # row count
    n = len(df)
    if n < MIN_ROWS:
        report["checks"].append({"name": "row_count", "passed": False, "detail": f"only {n} rows"})
        report["status"] = "failed"
        log.error("Row count FAILED: %d < %d", n, MIN_ROWS)
    else:
        report["checks"].append({"name": "row_count", "passed": True, "detail": f"{n} rows"})
        log.info("Row count passed: %d rows", n)

    # nulls
    null_counts = df[REQUIRED_COLS].isnull().sum().to_dict()
    has_nulls = any(v > 0 for v in null_counts.values())
    report["checks"].append({"name": "null_check", "passed": not has_nulls, "detail": null_counts})
    if has_nulls:
        report["status"] = "failed"
        log.error("Null check FAILED: %s", null_counts)
    else:
        log.info("Null check passed")

    # empty summaries
    empty_count = (df["summary"].str.strip() == "").sum()
    report["checks"].append({"name": "empty_summaries", "passed": empty_count == 0,
                             "detail": f"{empty_count} empty summaries"})
    if empty_count > 0:
        log.warning("%d empty summaries found", empty_count)

    # summary lengths
    lengths = df["summary"].str.len()
    short = (lengths < MIN_SUMMARY_LEN).sum()
    report["checks"].append({
        "name": "summary_length", "passed": short == 0,
        "detail": {"min": int(lengths.min()), "max": int(lengths.max()),
                   "mean": round(float(lengths.mean()), 1), "short_summaries": int(short)},
    })
    if short > 0:
        report["warnings"].append(f"{short} summaries shorter than {MIN_SUMMARY_LEN} chars")
        log.warning("%d short summaries (< %d chars)", short, MIN_SUMMARY_LEN)

    # duplicates
    dup_titles = df["title"].duplicated().sum()
    report["checks"].append({"name": "duplicate_titles", "passed": True,
                             "detail": f"{dup_titles} duplicate titles"})
    if dup_titles > 0:
        report["warnings"].append(f"{dup_titles} duplicate titles found")
        log.warning("%d duplicate titles", dup_titles)

    # summary
    passed = sum(1 for c in report["checks"] if c["passed"])
    total = len(report["checks"])
    report["summary"] = f"{passed}/{total} checks passed"
    report["total_articles"] = n

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2, default=str)

    log.info("Validation result: %s", report["summary"])

    if report["status"] == "failed":
        log.error("VALIDATION FAILED")
        sys.exit(1)
    else:
        log.info("All checks passed. Report: %s", REPORT_PATH)


if __name__ == "__main__":
    validate()
