from airflow import DAG
from airflow.providers.apache.spark.operators.spark_pyspark import PySparkOperator
from datetime import datetime


def test_spark(spark):
    df = spark.range(10)
    count = df.count()
    print(f"Spark returned: {count}")


with DAG(
    dag_id="test_spark_connect",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
) as dag:

    test = PySparkOperator(
        task_id="test_spark",
        python_callable=test_spark,
        conn_id="spark_connect",
    )