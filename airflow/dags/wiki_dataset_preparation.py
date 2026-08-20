
from datetime import datetime, timedelta
import glob
import sys

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.python import PythonOperator


SPARK_CONNECT_URL = "sc://spark:15002"
RAW_DIR = "/data/raw"
SCIENCE_IDS_CSV = "/data/processed/science_categories.csv"
JOBS_DIR = "/opt/spark/jobs"
EXTRACTED_DIR = "/data/interim/wiki/extracted"
CLEANED_DIR = "/data/interim/wiki/cleaned"
FINAL_DIR = "/data/processed/wiki/title_summary"

if JOBS_DIR not in sys.path:
    sys.path.insert(0, JOBS_DIR)

from extract_science_articles import run as extract_run
from clean_articles import run as clean_run
from build_dataset import run as build_run


def find_exactly_one(pattern):
    matches = sorted(glob.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one file matching {pattern}, found {matches}")
    return matches[0]


def extract_task(**context):
    num_articles = int(context["params"]["num_articles"])
    wiki = find_exactly_one(f"{RAW_DIR}/*-pages-articles-multistream.xml.bz2")
    index = find_exactly_one(f"{RAW_DIR}/*-pages-articles-multistream-index.txt.bz2")

    print(f"Wikipedia dump: {wiki}")
    print(f"Multistream index: {index}")
    print(f"Science IDs CSV: {SCIENCE_IDS_CSV}")
    print(f"Requested science page_ids: {num_articles}")

    count = extract_run(
        wiki, index, SCIENCE_IDS_CSV, EXTRACTED_DIR,
        limit=num_articles,
        spark_url=SPARK_CONNECT_URL,
        batch_size=500,
    )
    print(f"Extraction complete: {count}")


def clean_task():
    clean_run(EXTRACTED_DIR, CLEANED_DIR, spark_url=SPARK_CONNECT_URL)


def build_task():
    build_run(CLEANED_DIR, FINAL_DIR, spark_url=SPARK_CONNECT_URL)


with DAG(
    dag_id="wikipedia_semantic_dataset_preparation",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    params={
        "num_articles": Param(
            100, type="integer", minimum=1, maximum=266281,
            title="Number of science articles",
        )
    },
    tags=["wikipedia", "spark-connect", "mlops", "semantic-search"],
) as dag:
    extract = PythonOperator(task_id="extract_science_articles", python_callable=extract_task)
    clean = PythonOperator(task_id="clean_articles", python_callable=clean_task)
    build = PythonOperator(task_id="build_dataset", python_callable=build_task)
    extract >> clean >> build
