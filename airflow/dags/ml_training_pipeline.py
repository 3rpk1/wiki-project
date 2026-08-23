"""
Airflow DAG: ML Training Pipeline
Orchestrates: validate -> embed -> train -> select best -> deploy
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
APP_CONTAINER = "wiki-app"

with DAG(
    dag_id="ml_training_pipeline",
    default_args=default_args,
    description="End-to-end ML pipeline: validate -> embed -> train -> select -> deploy",
    start_date=datetime(2026, 8, 21),
    schedule=None,
    catchup=False,
    tags=["ml", "training", "deployment"],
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

    select_best = BashOperator(
        task_id="select_best_model",
        bash_command=f"docker exec {TRAINING_CONTAINER} python src/models/select_best_model.py",
    )

    deploy_model = BashOperator(
        task_id="deploy_model",
        bash_command=f"docker restart {APP_CONTAINER}",
    )

    notify_done = BashOperator(
        task_id="notify_completion",
        bash_command='echo "Pipeline complete. Best model promoted and deployed."',
    )

    validate_data >> generate_embeddings >> train_baseline >> run_sweep >> select_best >> deploy_model >> notify_done
