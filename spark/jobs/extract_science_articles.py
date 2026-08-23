
import argparse
import bz2
import csv
import re
import shutil
from pathlib import Path

from pyspark.sql import SparkSession

PAGE_PATTERN = re.compile(
    rb"<(?:[A-Za-z_][\w.-]*:)?page\b.*?</(?:[A-Za-z_][\w.-]*:)?page\s*>",
    re.DOTALL,
)
TITLE_PATTERN = re.compile(
    rb"<(?:[A-Za-z_][\w.-]*:)?title\b[^>]*>(.*?)</(?:[A-Za-z_][\w.-]*:)?title\s*>",
    re.DOTALL,
)
NS_PATTERN = re.compile(
    rb"<(?:[A-Za-z_][\w.-]*:)?ns\b[^>]*>(.*?)</(?:[A-Za-z_][\w.-]*:)?ns\s*>",
    re.DOTALL,
)
ID_PATTERN = re.compile(
    rb"<(?:[A-Za-z_][\w.-]*:)?id\b[^>]*>(.*?)</(?:[A-Za-z_][\w.-]*:)?id\s*>",
    re.DOTALL,
)
REDIRECT_PATTERN = re.compile(rb"<(?:[A-Za-z_][\w.-]*:)?redirect\b")
TEXT_PATTERN = re.compile(
    rb"<(?:[A-Za-z_][\w.-]*:)?text\b[^>]*>(.*?)</(?:[A-Za-z_][\w.-]*:)?text\s*>",
    re.DOTALL,
)


def decode_text(value):
    return "" if value is None else value.decode("utf-8", errors="replace")


def load_target_page_ids(csv_path, limit):
    ids, seen = [], set()
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "page_id" not in (reader.fieldnames or []):
            raise ValueError(f"{csv_path} must contain a page_id column")
        for row in reader:
            page_id = (row.get("page_id") or "").strip()
            if page_id and page_id not in seen:
                seen.add(page_id)
                ids.append(page_id)
                if len(ids) == limit:
                    break
    if not ids:
        raise ValueError(f"No page_ids found in {csv_path}")
    return ids


def find_stream_offsets(index_path, target_ids):
    offsets = {}
    with bz2.open(index_path, "rt", encoding="utf-8") as f:
        for line in f:
            offset_text, sep, rest = line.rstrip("\n").partition(":")
            if not sep:
                continue
            page_id, sep, _ = rest.partition(":")
            if not sep or page_id not in target_ids:
                continue
            offsets.setdefault(int(offset_text), set()).add(page_id)
    return offsets


def read_stream(file, offset, chunk_size=4 * 1024 * 1024):
    file.seek(offset)
    decompressor = bz2.BZ2Decompressor()
    data = bytearray()
    while not decompressor.eof:
        chunk = file.read(chunk_size)
        if not chunk:
            raise EOFError(f"Unexpected EOF at bzip2 offset {offset}")
        data.extend(decompressor.decompress(chunk))
    return bytes(data)


def extract_from_stream(data, wanted_ids):
    records, found = [], set()
    for match in PAGE_PATTERN.finditer(data):
        page = match.group(0)
        id_m = ID_PATTERN.search(page)
        if not id_m:
            continue
        page_id = decode_text(id_m.group(1)).strip()
        if page_id not in wanted_ids:
            continue

        title_m = TITLE_PATTERN.search(page)
        ns_m = NS_PATTERN.search(page)
        text_m = TEXT_PATTERN.search(page)

        namespace = None
        if ns_m:
            try:
                namespace = int(decode_text(ns_m.group(1)).strip())
            except ValueError:
                pass

        records.append({
            "page_id": page_id,
            "title": decode_text(title_m.group(1)) if title_m else "",
            "namespace": namespace,
            "is_redirect": bool(REDIRECT_PATTERN.search(page)),
            "wikitext": decode_text(text_m.group(1)) if text_m else "",
        })
        found.add(page_id)
    return records, found


def run(wiki_path, index_path, science_ids_csv, out_path,
        limit=100, spark_url="sc://spark:15002", batch_size=500):
    if limit < 1 or batch_size < 1:
        raise ValueError("limit and batch_size must be >= 1")
    for p in (wiki_path, index_path, science_ids_csv):
        if not Path(p).is_file():
            raise FileNotFoundError(p)

    target_ids = load_target_page_ids(science_ids_csv, limit)
    target_set = set(target_ids)
    print(f"Requested page_ids: {len(target_ids)}")

    offsets = find_stream_offsets(index_path, target_set)
    found_in_index = {pid for ids in offsets.values() for pid in ids}
    missing_index = target_set - found_in_index

    print(f"Found in multistream index: {len(found_in_index)}")
    print(f"Missing from multistream index: {len(missing_index)}")
    print(f"Unique bzip2 streams: {len(offsets)}")
    if missing_index:
        print("Sample missing from index:", sorted(missing_index)[:20])

    output = Path(out_path)
    if output.exists():
        shutil.rmtree(output)

    spark = (
        SparkSession.builder.remote(spark_url)
        .appName("Wikipedia-Byte-Offset-Extraction")
        .getOrCreate()
    )

    extracted = set()
    batch = []
    batch_no = 0

    try:
        with open(wiki_path, "rb") as wiki:
            total = len(offsets)
            for i, (offset, wanted) in enumerate(sorted(offsets.items()), 1):
                print(f"Reading stream {i}/{total} at byte offset {offset} for {len(wanted)} target page_ids")
                data = read_stream(wiki, offset)
                records, found = extract_from_stream(data, wanted)
                batch.extend(records)
                extracted.update(found)

                if len(batch) >= batch_size:
                    batch_no += 1
                    spark.createDataFrame(batch).write.mode("append").parquet(out_path)
                    print(f"Wrote batch {batch_no}: {len(batch)} records")
                    batch.clear()

        if batch:
            batch_no += 1
            spark.createDataFrame(batch).write.mode("append").parquet(out_path)
            print(f"Wrote batch {batch_no}: {len(batch)} records")

        missing_xml = target_set - extracted
        print(f"Extracted from XML: {len(extracted)}")
        print(f"Missing from XML: {len(missing_xml)}")
        if missing_xml:
            print("Sample missing from XML:", sorted(missing_xml)[:20])
        if not extracted:
            raise RuntimeError("No requested page_ids were extracted")

        return len(extracted)
    finally:
        spark.stop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("wiki")
    p.add_argument("index")
    p.add_argument("science_ids")
    p.add_argument("out")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--spark-url", default="sc://spark:15002")
    a = p.parse_args()
    run(a.wiki, a.index, a.science_ids, a.out, a.limit, a.spark_url, a.batch_size)


if __name__ == "__main__":
    main()
