from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime


def test_spark_connect():
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .remote("sc://wiki-spark:15002")
        .getOrCreate()
    )

    result = spark.range(10).count()

    print(f"COUNT = {result}")

    spark.stop()


with DAG(
    dag_id="test_spark_connect_python",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
) as dag:

    test = PythonOperator(
        task_id="test_spark",
        python_callable=test_spark_connect,
    )