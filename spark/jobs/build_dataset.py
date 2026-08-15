import argparse

from pyspark.sql import SparkSession, functions as F, types as T


def make_chunks(sentences, chunk_size, overlap):
    if not sentences:
        return []

    step = max(1, chunk_size - overlap)
    chunks = []

    for start in range(0, len(sentences), step):
        chunk = sentences[start:start + chunk_size]
        if not chunk:
            break

        chunks.append({
            "chunk_index": len(chunks),
            "start_sentence": start,
            "end_sentence": start + len(chunk) - 1,
            "text": " ".join(chunk)
        })

        if start + chunk_size >= len(sentences):
            break

    return chunks


chunk_schema = T.ArrayType(
    T.StructType([
        T.StructField("chunk_index", T.IntegerType(), False),
        T.StructField("start_sentence", T.IntegerType(), False),
        T.StructField("end_sentence", T.IntegerType(), False),
        T.StructField("text", T.StringType(), False),
    ])
)


chunk_udf = F.udf(make_chunks, chunk_schema)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Cleaned articles Parquet directory")
    parser.add_argument("out", help="Final semantic-search dataset directory")
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--overlap", type=int, default=2)
    parser.add_argument("--min-chars", type=int, default=100)
    args = parser.parse_args()

    if args.overlap >= args.chunk_size:
        raise ValueError("--overlap must be smaller than --chunk-size")

    spark = (
        SparkSession.builder
        .appName("Wikipedia-Build-Semantic-Search-Dataset")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    articles = spark.read.parquet(args.input)

    chunks = (
        articles
        .withColumn(
            "chunks",
            chunk_udf(
                F.col("sentences"),
                F.lit(args.chunk_size),
                F.lit(args.overlap)
            )
        )
        .select("page_id", "title", F.explode("chunks").alias("chunk"))
        .select(
            "page_id",
            "title",
            F.col("chunk.chunk_index").alias("chunk_index"),
            F.col("chunk.start_sentence").alias("start_sentence"),
            F.col("chunk.end_sentence").alias("end_sentence"),
            F.col("chunk.text").alias("text")
        )
        .filter(F.length("text") >= args.min_chars)
        .withColumn(
            "chunk_id",
            F.sha2(
                F.concat_ws(
                    "||",
                    F.col("page_id"),
                    F.col("chunk_index").cast("string"),
                    F.col("text")
                ),
                256
            )
        )
        .select(
            "chunk_id",
            "page_id",
            "title",
            "chunk_index",
            "start_sentence",
            "end_sentence",
            "text"
        )
    )

    chunks.write.mode("overwrite").parquet(args.out)

    spark.stop()


if __name__ == "__main__":
    main()
