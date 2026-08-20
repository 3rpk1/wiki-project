
import argparse
from pyspark.sql import SparkSession, functions as F


def get_spark(spark_url):
    return SparkSession.builder.remote(spark_url).appName(
        "Wikipedia-Build-Science-Summary-Dataset"
    ).getOrCreate()


def run(input_path, out_path, spark_url="sc://spark:15002"):
    spark = get_spark(spark_url)
    try:
        dataset = (
            spark.read.parquet(input_path)
            .select(
                F.col("page_id").cast("string"),
                F.trim("title").alias("title"),
                F.trim("summary").alias("summary"),
            )
            .filter(F.length("page_id") > 0)
            .filter(F.length("title") > 0)
            .filter(F.length("summary") > 0)
            .dropDuplicates(["page_id"])
        )
        final_dataset = dataset.withColumn(
            "pair_id",
            F.sha2(F.concat_ws("||", "page_id", "title", "summary"), 256),
        ).select("pair_id", "page_id", "title", "summary")

        final_dataset.write.mode("overwrite").parquet(out_path)
        print(f"Wrote final dataset to {out_path}")
        return True
    finally:
        spark.stop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("out")
    p.add_argument("--spark-url", default="sc://spark:15002")
    a = p.parse_args()
    run(a.input, a.out, a.spark_url)


if __name__ == "__main__":
    main()
