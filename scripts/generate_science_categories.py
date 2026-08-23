#!/usr/bin/env python3
"""
Generate the Wikipedia science-category membership manifest.

This script reproduces the logic originally developed in data_exp.ipynb.

Inputs
------
1. Wikipedia linktarget SQL dump
2. Wikipedia categorylinks SQL dump

Science categories are selected when their category name contains one of:
    physics, chemistry, biology, computer, mathematics

The resulting CSV contains:
    page_id, category

This manifest is an upstream input to the Airflow Wikipedia dataset
preparation DAG. The generated manifest is versioned through DVC as part
of data/processed.
"""

import argparse
import gzip
import logging
import os
import re

import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("science-category-manifest")


SCIENCE_KEYWORDS = [
    "physics",
    "chemistry",
    "biology",
    "computer",
    "mathematics",
]

TARGET_PATTERN = re.compile(
    r"\(\s*(\d+)\s*,\s*14\s*,\s*(?:_binary\s*)?'([^']+)'"
)

LINK_PATTERN = re.compile(
    r"\(\s*(\d+)\s*,.*?,(?:'page'|'subcat'|'file')\s*,"
    r"\s*\d+\s*,\s*(\d+)\s*\)"
)


def open_text(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, "r", encoding="utf-8", errors="ignore")


def build_science_category_dictionary(linktarget_sql):
    science_categories = {}

    log.info("Scanning linktarget dump: %s", linktarget_sql)

    with open_text(linktarget_sql) as handle:
        for line in handle:
            if not line.strip().startswith("INSERT INTO"):
                continue

            for target_id, category_name in TARGET_PATTERN.findall(line):
                name_lower = category_name.lower()

                if any(
                    keyword in name_lower
                    for keyword in SCIENCE_KEYWORDS
                ):
                    science_categories[target_id] = category_name

    if not science_categories:
        raise RuntimeError(
            "No science categories were found in the linktarget dump"
        )

    log.info(
        "Science categories identified: %d",
        len(science_categories),
    )

    return science_categories


def generate_manifest(
    linktarget_sql,
    categorylinks_sql,
    output_csv,
    chunk_size=500000,
):
    science_categories = build_science_category_dictionary(
        linktarget_sql
    )

    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    if os.path.exists(output_csv):
        os.remove(output_csv)

    chunk_data = []
    total_extracted = 0
    lines_processed = 0

    log.info("Scanning categorylinks dump: %s", categorylinks_sql)

    with open_text(categorylinks_sql) as handle:
        for line in handle:
            lines_processed += 1

            if not line.strip().startswith("INSERT INTO"):
                continue

            for page_id, target_id in LINK_PATTERN.findall(line):
                if target_id not in science_categories:
                    continue

                chunk_data.append(
                    {
                        "page_id": page_id,
                        "category": science_categories[target_id],
                    }
                )

                if len(chunk_data) >= chunk_size:
                    frame = pd.DataFrame(chunk_data)

                    frame.to_csv(
                        output_csv,
                        mode="a",
                        index=False,
                        header=not os.path.exists(output_csv),
                    )

                    total_extracted += len(chunk_data)

                    log.info(
                        "Saved %d matching records "
                        "(input lines processed: %d)",
                        total_extracted,
                        lines_processed,
                    )

                    chunk_data.clear()

    if chunk_data:
        frame = pd.DataFrame(chunk_data)

        frame.to_csv(
            output_csv,
            mode="a",
            index=False,
            header=not os.path.exists(output_csv),
        )

        total_extracted += len(chunk_data)

    log.info(
        "Manifest complete: %d records -> %s",
        total_extracted,
        output_csv,
    )

    return total_extracted


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate science_categories.csv from Wikipedia "
            "linktarget and categorylinks SQL dumps"
        )
    )

    parser.add_argument(
        "--linktarget",
        required=True,
        help="Wikipedia linktarget .sql or .sql.gz dump",
    )

    parser.add_argument(
        "--categorylinks",
        required=True,
        help="Wikipedia categorylinks .sql or .sql.gz dump",
    )

    parser.add_argument(
        "--output",
        default="data/processed/science_categories.csv",
        help="Output CSV path",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500000,
        help="Rows buffered before appending to CSV",
    )

    args = parser.parse_args()

    for path in (args.linktarget, args.categorylinks):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be at least 1")

    generate_manifest(
        linktarget_sql=args.linktarget,
        categorylinks_sql=args.categorylinks,
        output_csv=args.output,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()
