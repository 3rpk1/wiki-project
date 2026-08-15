import re
import argparse

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType


SCIENCE_CATEGORIES = [
    "physics",
    "chemistry",
    "biology",
    "astronomy",
    "mathematics",
    "computer science",
    "geology",
    "geophysics",
    "neuroscience",
    "medicine",
    "engineering",
    "materials science",
    "environmental science",
    "earth science",
    "astrophysics",
    "biochemistry",
    "microbiology",
    "genetics",
    "ecology",
    "thermodynamics",
    "quantum mechanics",
    "particle physics",
    "nuclear physics",
    "organic chemistry",
    "inorganic chemistry",
]


def clean_wikitext(text):
    if text is None:
        return None

    text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*/>", " ", text)

    text = re.sub(r"\{\{.*?\}\}", " ", text, flags=re.DOTALL)

    text = re.sub(r"\[\[([^|\]]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)

    text = re.sub(r"\[https?://[^\s\]]+\s*([^\]]*)\]", r"\1", text)

    text = re.sub(r"'''", "", text)
    text = re.sub(r"''", "", text)

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_summary(text):
    if text is None:
        return None

    cleaned = clean_wikitext(text)

    if not cleaned:
        return None

    paragraphs = re.split(r"\n\s*\n", cleaned)

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if len(paragraph) < 100:
            continue

        if paragraph.startswith("=="):
            continue

        return paragraph

    return None


def contains_science_category(text):
    if text is None:
        return False

    text = text.lower()

    return any(
        f"category:{category}" in text
        for category in SCIENCE_CATEGORIES
    )


def main(input_path, output_path):

    spark = (
        SparkSession.builder
        .appName("WikipediaScienceExtraction")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    pages = (
        spark.read
        .format("xml")
        .option("rowTag", "page")
        .load(input_path)
    )

    pages = pages.select(
        F.col("title._VALUE").alias("title"),
        F.col("ns._VALUE").alias("namespace"),
        F.col("redirect").alias("redirect"),
        F.col("revision.text._VALUE").alias("text")
    )

    pages = pages.filter(
        (F.col("namespace") == 0) &
        F.col("redirect").isNull() &
        F.col("title").isNotNull() &
        F.col("text").isNotNull()
    )

    science_udf = F.udf(
        contains_science_category,
        "boolean"
    )

    summary_udf = F.udf(
        extract_summary,
        StringType()
    )

    science_articles = (
        pages
        .filter(science_udf(F.col("text")))
        .withColumn(
            "summary",
            summary_udf(F.col("text"))
        )
        .select("title", "summary")
        .filter(F.col("summary").isNotNull())
        .filter(F.length("summary") >= 100)
        .dropDuplicates(["title"])
    )

    science_articles = science_articles.withColumn(
        "article_id",
        F.sha2(F.col("title"), 256)
    )

    science_articles = science_articles.select(
        "article_id",
        "title",
        "summary"
    )

    science_articles.write.mode("overwrite").parquet(
        output_path
    )

    print(
        f"Science articles: "
        f"{science_articles.count()}"
    )

    spark.stop()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    main(
        args.input,
        args.output
    )