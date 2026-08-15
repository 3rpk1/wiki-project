import argparse
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StructType

DEFAULT_CATEGORIES = [
    "science", "physics", "chemistry", "biology", "mathematics",
    "astronomy", "astrophysics", "geology", "geophysics", "ecology",
    "genetics", "medicine", "engineering", "computer science",
    "neuroscience", "earth science", "environmental science"
]


def get_text_column(df):
    revision_type = df.schema["revision"].dataType
    text_type = revision_type["text"].dataType

    if isinstance(text_type, StructType) and "_VALUE" in text_type.names:
        return F.col("revision.text._VALUE")

    return F.col("revision.text")


def build_science_filter(categories):
    import re
    escaped = [re.escape(c) for c in categories]
    pattern = r"(?i)\[\[Category:(?:" + "|".join(escaped) + r")(?:\||\])"
    return pattern


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wiki", help="Wikipedia dump file, e.g. enwiki-latest-pages-articles.xml.bz2")
    parser.add_argument("out", help="Output directory for extracted articles")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=DEFAULT_CATEGORIES,
        help="Category names used to identify science-related articles"
    )
    parser.add_argument("--min-chars", type=int, default=200)
    args = parser.parse_args()

    spark = (
        SparkSession.builder
        .appName("Wikipedia-Extract-Science-Articles")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    pages = (
        spark.read
        .format("xml")
        .option("rowTag", "page")
        .load(args.wiki)
    )

    text_col = get_text_column(pages)
    categories_pattern = build_science_filter(args.categories)

    articles = (
        pages
        .select(
            F.col("id").cast("string").alias("page_id"),
            F.col("title").cast("string").alias("title"),
            F.col("ns").cast("int").alias("namespace"),
            text_col.cast("string").alias("wikitext")
        )
        .filter(F.col("namespace") == 0)
        .filter(F.col("wikitext").isNotNull())
        .filter(F.length("wikitext") >= args.min_chars)
        .filter(F.col("wikitext").rlike(categories_pattern))
        .dropDuplicates(["page_id"])
    )

    result = articles.select("page_id", "title", "wikitext")
    result.write.mode("overwrite").parquet(args.out)

    spark.stop()


if __name__ == "__main__":
    main()
