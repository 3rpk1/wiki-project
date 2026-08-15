import argparse
import re

import spacy
from pyspark.sql import SparkSession, functions as F, types as T


_nlp = None


def clean_wikitext(text):
    if text is None:
        return ""

    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<ref[^>]*/>", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)

    for _ in range(3):
        text = re.sub(r"\{\{[^{}]*\}\}", " ", text, flags=re.S)

    text = re.sub(r"\[\[(?:File|Image):[^\]]*\]\]", " ", text, flags=re.I)
    text = re.sub(r"\[\[(?:Category):[^\]]*\]\]", " ", text, flags=re.I)
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)

    text = re.sub(r"\[(https?://[^\s\]]+)\s+([^\]]+)\]", r"\2", text)
    text = re.sub(r"https?://\S+", " ", text)

    text = re.sub(r"'{2,5}", "", text)
    text = re.sub(r"^\s*=+\s*(.*?)\s*=+\s*$", r"\1", text, flags=re.M)

    text = re.sub(r"^\s*[|!].*$", " ", text, flags=re.M)
    text = re.sub(r"^\s*[-*#]+\s*", "", text, flags=re.M)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["tagger", "ner", "lemmatizer", "textcat"])
    return _nlp


def split_and_fix_sentences(text):
    if not text:
        return []

    nlp = get_nlp()
    doc = nlp(text)

    sentences = []
    for sent in doc.sents:
        current = str(sent).strip()
        if not current:
            continue

        if sentences and sentences[-1][-1] not in ".!?":
            sentences[-1] += " " + current
        else:
            sentences.append(current)

    return sentences


clean_udf = F.udf(clean_wikitext, T.StringType())
sentence_udf = F.udf(split_and_fix_sentences, T.ArrayType(T.StringType()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Extracted articles Parquet directory")
    parser.add_argument("out", help="Output directory for cleaned articles")
    parser.add_argument("--min-chars", type=int, default=300)
    parser.add_argument("--min-sentences", type=int, default=2)
    args = parser.parse_args()

    spark = (
        SparkSession.builder
        .appName("Wikipedia-Clean-Articles")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    articles = spark.read.parquet(args.input)

    cleaned = (
        articles
        .withColumn("clean_text", clean_udf("wikitext"))
        .filter(F.length("clean_text") >= args.min_chars)
        .withColumn("sentences", sentence_udf("clean_text"))
        .withColumn("sentence_count", F.size("sentences"))
        .filter(F.col("sentence_count") >= args.min_sentences)
        .select("page_id", "title", "clean_text", "sentences", "sentence_count")
    )

    cleaned.write.mode("overwrite").parquet(args.out)

    spark.stop()


if __name__ == "__main__":
    main()
