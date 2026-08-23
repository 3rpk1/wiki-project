"""
Select and promote the best clustering model from MLflow.

Only current Science Explore experiments are considered by default.
The selected model and its matching preprocessing artifact are copied
to the stable production directory used by the Flask application.

Examples:
    python src/models/select_best_model.py

    python src/models/select_best_model.py \
        --metric davies_bouldin_score \
        --minimize

    python src/models/select_best_model.py \
        --experiments wiki-kmeans-allMiniLM-v2
"""

import argparse
import json
import logging
import math
import os
import shutil
import tempfile

import mlflow
from mlflow.tracking import MlflowClient


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


PRODUCTION_DIR = "/models/kmeans/production"

DEFAULT_EXPERIMENTS = [
    "wiki-kmeans-allMiniLM-v2",
    "wiki-kmeans-paraphrase-v2",
]

MLFLOW_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://mlflow:5000",
)


def get_experiment_ids(client, experiment_names):
    """Resolve experiment names to active MLflow experiment IDs."""
    experiment_ids = []

    for name in experiment_names:
        experiment = client.get_experiment_by_name(name)

        if experiment is None:
            log.warning("MLflow experiment not found: %s", name)
            continue

        log.info(
            "Using experiment: %s (id=%s)",
            experiment.name,
            experiment.experiment_id,
        )
        experiment_ids.append(experiment.experiment_id)

    return experiment_ids


def get_candidate_runs(client, experiment_ids, metric):
    """Return finished runs that contain a finite ranking metric."""
    runs = client.search_runs(
        experiment_ids=experiment_ids,
        filter_string="status = 'FINISHED'",
    )

    candidates = []

    for run in runs:
        value = run.data.metrics.get(metric)

        if value is None:
            continue

        try:
            value = float(value)
        except (TypeError, ValueError):
            continue

        if not math.isfinite(value):
            continue

        candidates.append((run, value))

    return candidates


def choose_best_run(candidates, minimize=False):
    """Choose the best run according to the requested metric."""
    if minimize:
        return min(candidates, key=lambda item: item[1])

    return max(candidates, key=lambda item: item[1])


def get_single_joblib_artifact(client, run_id, artifact_dir, preferred_name=None):
    """
    Find exactly one required joblib artifact in an MLflow artifact directory.

    If preferred_name is supplied and present, it is selected explicitly.
    Otherwise the directory must contain exactly one joblib artifact.
    """
    artifacts = client.list_artifacts(run_id, artifact_dir)

    joblib_artifacts = [
        artifact
        for artifact in artifacts
        if not artifact.is_dir and artifact.path.endswith(".joblib")
    ]

    if preferred_name:
        preferred_matches = [
            artifact
            for artifact in joblib_artifacts
            if os.path.basename(artifact.path) == preferred_name
        ]

        if len(preferred_matches) == 1:
            return preferred_matches[0]

    if len(joblib_artifacts) != 1:
        paths = [artifact.path for artifact in joblib_artifacts]
        raise RuntimeError(
            f"Expected exactly one .joblib artifact in '{artifact_dir}' "
            f"for run {run_id}, found {len(joblib_artifacts)}: {paths}"
        )

    return joblib_artifacts[0]


def clear_directory(path):
    """Remove all files and directories inside path."""
    os.makedirs(path, exist_ok=True)

    for name in os.listdir(path):
        full_path = os.path.join(path, name)

        if os.path.isdir(full_path) and not os.path.islink(full_path):
            shutil.rmtree(full_path)
        else:
            os.remove(full_path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--metric",
        default="silhouette_score",
        help="Metric used to rank candidate runs",
    )

    parser.add_argument(
        "--minimize",
        action="store_true",
        help="Use when lower metric values are better",
    )

    parser.add_argument(
        "--experiments",
        nargs="+",
        default=DEFAULT_EXPERIMENTS,
        help="MLflow experiment names to consider",
    )

    args = parser.parse_args()

    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()

    experiment_ids = get_experiment_ids(
        client,
        args.experiments,
    )

    if not experiment_ids:
        raise RuntimeError("None of the requested MLflow experiments were found.")

    candidates = get_candidate_runs(
        client,
        experiment_ids,
        args.metric,
    )

    if not candidates:
        raise RuntimeError(
            f"No finished runs containing metric " f"'{args.metric}' were found."
        )

    best, metric_value = choose_best_run(
        candidates,
        minimize=args.minimize,
    )

    run_id = best.info.run_id
    experiment = client.get_experiment(
        best.info.experiment_id,
    )

    params = best.data.params
    metrics = best.data.metrics

    algorithm = params.get("algorithm", "unknown")
    variant = params.get("variant", algorithm)
    n_clusters = params.get("n_clusters")
    n_features = params.get("n_features")
    embedding_model = params.get(
        "embedding_model",
        "unknown",
    )
    pca_components = params.get(
        "pca_components",
    )

    log.info("=" * 72)
    log.info("SELECTED MODEL")
    log.info("=" * 72)
    log.info("Run ID: %s", run_id)
    log.info("Experiment: %s", experiment.name)
    log.info("Embedding model: %s", embedding_model)
    log.info("Algorithm: %s", algorithm)
    log.info("Variant: %s", variant)
    log.info("Clusters: %s", n_clusters)
    log.info("PCA components: %s", pca_components)
    log.info(
        "Selection metric: %s = %.6f",
        args.metric,
        metric_value,
    )

    # Resolve exact MLflow artifacts before touching the current
    # production model. If anything fails here, production remains intact.
    model_artifact = get_single_joblib_artifact(
        client,
        run_id,
        "model",
    )

    preprocessing_artifact = None

    if pca_components:
        preferred_pca = params.get(
            "pca_model_path",
        )

        preprocessing_artifact = get_single_joblib_artifact(
            client,
            run_id,
            "preprocessing",
            preferred_name=preferred_pca,
        )

    with tempfile.TemporaryDirectory(
        prefix="science-explore-model-selection-"
    ) as temp_dir:

        downloaded_model = client.download_artifacts(
            run_id,
            model_artifact.path,
            dst_path=temp_dir,
        )

        downloaded_preprocessing = None

        if preprocessing_artifact is not None:
            downloaded_preprocessing = client.download_artifacts(
                run_id,
                preprocessing_artifact.path,
                dst_path=temp_dir,
            )

        # Only replace production after every required artifact
        # has been downloaded successfully.
        clear_directory(PRODUCTION_DIR)

        production_model = os.path.join(
            PRODUCTION_DIR,
            "best_kmeans.joblib",
        )

        shutil.copy2(
            downloaded_model,
            production_model,
        )

        production_pca = None

        if downloaded_preprocessing is not None:
            production_pca = os.path.join(
                PRODUCTION_DIR,
                "best_pca.joblib",
            )

            shutil.copy2(
                downloaded_preprocessing,
                production_pca,
            )

        info = {
            "run_id": run_id,
            "experiment": experiment.name,
            "embedding_model": embedding_model,
            "algorithm": algorithm,
            "variant": variant,
            "n_clusters": n_clusters,
            "n_features": n_features,
            "pca_components": pca_components,
            "selection_metric": args.metric,
            "selection_value": metric_value,
            "silhouette_score": metrics.get("silhouette_score"),
            "davies_bouldin_score": metrics.get("davies_bouldin_score"),
            "calinski_harabasz_score": metrics.get("calinski_harabasz_score"),
            "training_time_sec": metrics.get("training_time_sec"),
            "source_model_artifact": model_artifact.path,
            "source_preprocessing_artifact": (
                preprocessing_artifact.path
                if preprocessing_artifact is not None
                else None
            ),
            "production_model": os.path.basename(production_model),
            "production_preprocessing": (
                os.path.basename(production_pca) if production_pca is not None else None
            ),
        }

        info_path = os.path.join(
            PRODUCTION_DIR,
            "model_info.json",
        )

        with open(info_path, "w", encoding="utf-8") as file:
            json.dump(
                info,
                file,
                indent=2,
                default=str,
            )

    log.info("")
    log.info(
        "Production model updated: %s",
        PRODUCTION_DIR,
    )
    log.info(
        "  model: %s",
        os.path.join(
            PRODUCTION_DIR,
            "best_kmeans.joblib",
        ),
    )

    if pca_components:
        log.info(
            "  preprocessing: %s",
            os.path.join(
                PRODUCTION_DIR,
                "best_pca.joblib",
            ),
        )

    log.info(
        "  info: %s",
        os.path.join(
            PRODUCTION_DIR,
            "model_info.json",
        ),
    )
    log.info("")
    log.info("Restart wiki-app after promotion to serve the new model.")


if __name__ == "__main__":
    main()
