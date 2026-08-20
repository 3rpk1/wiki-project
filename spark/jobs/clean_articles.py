import argparse

from pyspark.sql import SparkSession, functions as F


def get_spark(spark_url):
    return (
        SparkSession.builder
        .remote(spark_url)
        .appName("Wikipedia-Clean-Lead-Articles")
        .getOrCreate()
    )


def run(
    input_path,
    out_path,
    spark_url="sc://spark:15002",
    min_summary_chars=20,
):
    spark = get_spark(spark_url)

    try:
        pages = spark.read.parquet(input_path)

        # Everything before the first section heading is treated as the lead.
        lead_pattern = r"(?s)\A(.*?)(?:\r?\n)=="

        cleaned = (
            pages
            .filter(F.col("namespace") == 0)
            .filter(~F.col("is_redirect"))
            .filter(F.col("wikitext").isNotNull())
            .filter(~F.col("wikitext").rlike(r"(?i)^\s*#redirect\b"))

            # Extract lead.
            .withColumn(
                "summary",
                F.regexp_extract(
                    F.col("wikitext"),
                    lead_pattern,
                    1,
                ),
            )

            # Decode XML/HTML entities BEFORE removing comments/tags.
            .withColumn("summary", F.regexp_replace("summary", r"&lt;", "<"))
            .withColumn("summary", F.regexp_replace("summary", r"&gt;", ">"))
            .withColumn("summary", F.regexp_replace("summary", r"&quot;", '"'))
            .withColumn("summary", F.regexp_replace("summary", r"&apos;", "'"))
            .withColumn("summary", F.regexp_replace("summary", r"&nbsp;", " "))
            .withColumn("summary", F.regexp_replace("summary", r"&amp;", "&"))

            # Remove HTML comments.
            .withColumn(
                "summary",
                F.regexp_replace(
                    F.col("summary"),
                    r"(?s)<!--.*?-->",
                    " ",
                ),
            )

            # Remove references.
            .withColumn(
                "summary",
                F.regexp_replace(
                    F.col("summary"),
                    r"(?is)<ref\b[^>]*>.*?</ref>",
                    " ",
                ),
            )
            .withColumn(
                "summary",
                F.regexp_replace(
                    F.col("summary"),
                    r"(?is)<ref\b[^>]*/>",
                    " ",
                ),
            )

            # Remove image/file links entirely.
            .withColumn(
                "summary",
                F.regexp_replace(
                    F.col("summary"),
                    r"(?is)\[\[(?:File|Image):[^\]]+\]\]",
                    " ",
                ),
            )

            # Remove innermost/simple templates. Repeat to handle
            # common nested infobox/taxobox structures.
            .withColumn("summary", F.regexp_replace("summary", r"\{\{[^{}]*\}\}", " "))
            .withColumn("summary", F.regexp_replace("summary", r"\{\{[^{}]*\}\}", " "))
            .withColumn("summary", F.regexp_replace("summary", r"\{\{[^{}]*\}\}", " "))
            .withColumn("summary", F.regexp_replace("summary", r"\{\{[^{}]*\}\}", " "))
            .withColumn("summary", F.regexp_replace("summary", r"\{\{[^{}]*\}\}", " "))
            .withColumn("summary", F.regexp_replace("summary", r"\{\{[^{}]*\}\}", " "))
            .withColumn("summary", F.regexp_replace("summary", r"\{\{[^{}]*\}\}", " "))
            .withColumn("summary", F.regexp_replace("summary", r"\{\{[^{}]*\}\}", " "))

            # Convert ordinary wiki links.
            .withColumn(
                "summary",
                F.regexp_replace(
                    F.col("summary"),
                    r"\[\[([^\]|]+)\|([^\]]+)\]\]",
                    r"$2",
                ),
            )
            .withColumn(
                "summary",
                F.regexp_replace(
                    F.col("summary"),
                    r"\[\[([^\]]+)\]\]",
                    r"$1",
                ),
            )

            # Remove bold/italic markup.
            .withColumn(
                "summary",
                F.regexp_replace(
                    F.col("summary"),
                    r"'{2,5}",
                    "",
                ),
            )

            # Remove remaining HTML tags.
            .withColumn(
                "summary",
                F.regexp_replace(
                    F.col("summary"),
                    r"(?is)<[^>]+>",
                    " ",
                ),
            )

            # Remove a few common leftover template artifacts.
            .withColumn(
                "summary",
                F.regexp_replace(
                    F.col("summary"),
                    r"(?m)^\s*[\|\}]\s*",
                    " ",
                ),
            )

            # Normalize whitespace.
            .withColumn(
                "summary",
                F.trim(
                    F.regexp_replace(
                        F.col("summary"),
                        r"\s+",
                        " ",
                    )
                ),
            )
            .filter(F.length("summary") >= min_summary_chars)
            .select("page_id", "title", "summary")
            .dropDuplicates(["page_id"])
        )

        cleaned.write.mode("overwrite").parquet(out_path)

        print(f"Wrote cleaned dataset to {out_path}")
        return True

    finally:
        spark.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("out")
    parser.add_argument("--spark-url", default="sc://spark:15002")
    parser.add_argument("--min-summary-chars", type=int, default=20)

    args = parser.parse_args()

    run(
        input_path=args.input,
        out_path=args.out,
        spark_url=args.spark_url,
        min_summary_chars=args.min_summary_chars,
    )


if __name__ == "__main__":
    main()
