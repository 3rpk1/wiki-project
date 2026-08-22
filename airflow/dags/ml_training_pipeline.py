"""
Airflow DAG: ML Training Pipeline
Orchestrates: data validation -> embedding generation -> model training
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "yashwanth",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

TRAINING_CONTAINER = "wiki-training"

with DAG(
    dag_id="ml_training_pipeline",
    default_args=default_args,
    description="End-to-end ML training: validate -> embed -> train -> select best model",
    start_date=datetime(2026, 8, 21),
    schedule=None,  # triggered manually
    catchup=False,
    tags=["ml", "training"],
) as dag:

    validate_data = BashOperator(
        task_id="validate_data",
        bash_command=f"docker exec {TRAINING_CONTAINER} python src/models/validate_data.py",
    )

    generate_embeddings = BashOperator(
        task_id="generate_embeddings",
        bash_command=f"docker exec {TRAINING_CONTAINER} python src/models/generate_embeddings.py",
        execution_timeout=timedelta(minutes=45),
    )

    train_baseline = BashOperator(
        task_id="train_baseline_kmeans",
        bash_command=f"docker exec {TRAINING_CONTAINER} python src/models/train_kmeans.py --k 30 50 100",
    )

    run_sweep = BashOperator(
        task_id="experiment_sweep",
        bash_command=f"docker exec {TRAINING_CONTAINER} python src/models/experiment_sweep.py",
        execution_timeout=timedelta(minutes=30),
    )

    notify_done = BashOperator(
        task_id="notify_completion",
        bash_command='echo "ML pipeline complete. Check MLflow at http://localhost:5000 for results."',
    )

    validate_data >> generate_embeddings >> train_baseline >> run_sweep >> notify_done
