"""
Extended Model Training -- Sweep multiple algorithms and configurations.

Usage:
    python src/models/experiment_sweep.py              # run all experiments
    python src/models/experiment_sweep.py --quick      # quick subset for testing

Logs all runs to MLflow experiment "wiki-kmeans-clustering".

Algorithms:
    - KMeans (multiple k, n_init values)
    - MiniBatchKMeans (faster, different batch sizes)
    - KMeans + PCA dimensionality reduction
    - Bisecting KMeans

Reads:  /data/embeddings/corpus_embeddings.npy
        /data/embeddings/metadata.parquet
Writes: /models/kmeans/
"""

import argparse
import json
import logging
import os
import time
import numpy as np
import pandas as pd
import mlflow
from joblib import dump
from sklearn.cluster import KMeans, MiniBatchKMeans, BisectingKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# -- Config ------------------------------------------------------
EMBEDDINGS_PATH = "/data/embeddings/corpus_embeddings.npy"
METADATA_PATH = "/data/embeddings/metadata.parquet"
OUTPUT_DIR = "/models/kmeans"
EXPERIMENT_NAMES = {
    "all-MiniLM-L6-v2": "wiki-kmeans-allMiniLM-v2",
    "paraphrase-MiniLM-L6-v2": "wiki-kmeans-paraphrase-v2",
}
SILHOUETTE_SAMPLE = 20_000


def compute_metrics(embeddings, labels, model, train_time):
    """Compute clustering quality metrics."""
    n = len(embeddings)
    if n > SILHOUETTE_SAMPLE:
        rng = np.random.RandomState(42)
        idx = rng.choice(n, SILHOUETTE_SAMPLE, replace=False)
        sil = silhouette_score(embeddings[idx], labels[idx])
    else:
        sil = silhouette_score(embeddings, labels)

    ch = calinski_harabasz_score(embeddings, labels)
    db = davies_bouldin_score(embeddings, labels)

    unique, counts = np.unique(labels, return_counts=True)

    return {
        "silhouette_score": sil,
        "calinski_harabasz_score": ch,
        "davies_bouldin_score": db,
        "inertia": float(model.inertia_),
        "training_time_sec": train_time,
        "min_cluster_size": int(counts.min()),
        "max_cluster_size": int(counts.max()),
        "mean_cluster_size": float(counts.mean()),
        "std_cluster_size": float(counts.std()),
    }


def save_and_log(
    model,
    labels,
    metadata,
    run_name,
    params,
    preprocessing_artifact=None,
):
    """Save model artifacts locally and log them to the active MLflow run."""
    emb_model = params.get("embedding_model", "unknown")
    model_output_dir = os.path.join(OUTPUT_DIR, emb_model)
    os.makedirs(model_output_dir, exist_ok=True)

    model_path = os.path.join(model_output_dir, f"{run_name}.joblib")
    dump(model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")

    assignments = metadata.copy()
    assignments["cluster"] = labels
    assign_path = os.path.join(
        model_output_dir,
        f"{run_name}_assignments.parquet",
    )
    assignments.to_parquet(assign_path, index=False)
    mlflow.log_artifact(assign_path, artifact_path="assignments")

    if preprocessing_artifact is not None:
        mlflow.log_artifact(
            preprocessing_artifact,
            artifact_path="preprocessing",
        )

    return model_path, assign_path


def run_experiment(
    name,
    model,
    embeddings,
    metadata,
    extra_params=None,
    preprocessing_artifact=None,
):
    """Train a model, log metrics and artifacts to MLflow."""
    params = extra_params or {}

    with mlflow.start_run(run_name=name):
        # Log params
        mlflow.log_param("algorithm", type(model).__name__)
        mlflow.log_param("n_clusters", model.n_clusters)
        mlflow.log_param("n_samples", embeddings.shape[0])
        mlflow.log_param("n_features", embeddings.shape[1])
        for k, v in params.items():
            mlflow.log_param(k, v)

        # Train
        log.info("=" * 60)
        log.info("  %s", name)
        log.info("=" * 60)

        start = time.time()
        model.fit(embeddings)
        train_time = time.time() - start

        labels = model.labels_
        metrics = compute_metrics(embeddings, labels, model, train_time)

        # Log metrics
        for metric_name, val in metrics.items():
            mlflow.log_metric(metric_name, val)

        # Print
        for metric_name, val in metrics.items():
            log.info("  %s: %s", metric_name, val)

        # Save locally and log artifacts to MLflow.
        save_and_log(
            model,
            labels,
            metadata,
            name,
            params,
            preprocessing_artifact=preprocessing_artifact,
        )

        log.info("  Logged to MLflow")

        return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run a smaller subset")
    parser.add_argument(
        "--dvc-repro",
        action="store_true",
        help="Run one deterministic PCA64 + KMeans(k=50) configuration for DVC",
    )
    parser.add_argument(
        "--embeddings-dir",
        default=None,
        help="Path to embeddings directory (default: /data/embeddings)",
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help="Override the MLflow experiment name",
    )
    args = parser.parse_args()

    emb_dir = args.embeddings_dir or os.path.dirname(EMBEDDINGS_PATH)
    emb_path = os.path.join(emb_dir, "corpus_embeddings.npy")
    meta_path = os.path.join(emb_dir, "metadata.parquet")

    # figure out which embedding model based on directory name
    if "paraphrase" in emb_dir:
        emb_model_tag = "paraphrase-MiniLM-L6-v2"
    else:
        emb_model_tag = "all-MiniLM-L6-v2"

    exp_name = args.experiment_name or EXPERIMENT_NAMES[emb_model_tag]

    # -- Load data -----------------------------------------------
    log.info("Loading embeddings from %s", emb_dir)
    embeddings = np.load(emb_path)
    metadata = pd.read_parquet(meta_path)
    log.info("Shape: %s", embeddings.shape)
    log.info("Embedding model: %s", emb_model_tag)

    model_output_dir = os.path.join(OUTPUT_DIR, emb_model_tag)
    os.makedirs(model_output_dir, exist_ok=True)
    log.info("Model output directory: %s", model_output_dir)

    mlflow.set_experiment(exp_name)

    results = []
    base = {"embedding_model": emb_model_tag}

    # -------------------------------------------------------------
    # DVC reproducibility mode -- exactly one deterministic run
    # -------------------------------------------------------------
    if args.dvc_repro:
        n_components = 64
        k = 50

        log.info("DVC reproducibility mode")
        log.info("Applying PCA (384 -> %d)", n_components)

        pca = PCA(n_components=n_components, random_state=42)
        embeddings_pca = pca.fit_transform(embeddings)
        variance_retained = float(pca.explained_variance_ratio_.sum())

        log.info("Variance retained: %.4f", variance_retained)

        pca_path = os.path.join(
            model_output_dir,
            f"pca_{n_components}.joblib",
        )
        dump(pca, pca_path)

        metrics = run_experiment(
            f"PCA{n_components}-KMeans-k{k}",
            KMeans(
                n_clusters=k,
                random_state=42,
                n_init=10,
                max_iter=300,
            ),
            embeddings_pca,
            metadata,
            {
                **base,
                "pca_components": n_components,
                "pca_model_path": os.path.basename(pca_path),
                "variance_retained": round(variance_retained, 4),
                "n_init": 10,
                "max_iter": 300,
                "variant": "PCA+KMeans",
                "purpose": "dvc_repro",
            },
            preprocessing_artifact=pca_path,
        )

        metrics_out = {
            "best_algorithm": "PCA+KMeans",
            "best_k": k,
            "silhouette_score": round(metrics["silhouette_score"], 4),
            "davies_bouldin_score": round(metrics["davies_bouldin_score"], 4),
            "calinski_harabasz_score": round(metrics["calinski_harabasz_score"], 4),
            "training_time_sec": round(metrics["training_time_sec"], 1),
            "total_experiments": 1,
            "purpose": "dvc_repro",
            "pca_components": n_components,
            "variance_retained": round(variance_retained, 4),
        }

        metrics_path = os.path.join(
            model_output_dir,
            "metrics.json",
        )

        with open(metrics_path, "w") as f:
            json.dump(metrics_out, f, indent=2)

        log.info("DVC reproducibility run complete")
        log.info("Metrics saved: %s", metrics_path)
        return

    # -------------------------------------------------------------
    # 1. KMeans -- sweep k values
    # -------------------------------------------------------------
    k_values = [20, 40, 50, 60, 80] if not args.quick else [30, 50]
    for k in k_values:
        m = run_experiment(
            f"KMeans-k{k}",
            KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300),
            embeddings,
            metadata,
            {**base, "n_init": 10, "max_iter": 300},
        )
        results.append(("KMeans", k, m))

    # -------------------------------------------------------------
    # 2. KMeans -- different n_init (stability check)
    # -------------------------------------------------------------
    for n_init in [5, 20]:
        m = run_experiment(
            f"KMeans-k50-ninit{n_init}",
            KMeans(n_clusters=50, random_state=42, n_init=n_init, max_iter=300),
            embeddings,
            metadata,
            {**base, "n_init": n_init, "max_iter": 300},
        )
        results.append(("KMeans-ninit", n_init, m))

    # -------------------------------------------------------------
    # 3. MiniBatchKMeans -- faster, good for large data
    # -------------------------------------------------------------
    batch_sizes = [1024, 4096] if not args.quick else [1024]
    for bs in batch_sizes:
        for k in [50, 80]:
            m = run_experiment(
                f"MiniBatch-k{k}-bs{bs}",
                MiniBatchKMeans(
                    n_clusters=k,
                    random_state=42,
                    batch_size=bs,
                    n_init=10,
                    max_iter=300,
                ),
                embeddings,
                metadata,
                {
                    **base,
                    "batch_size": bs,
                    "n_init": 10,
                    "max_iter": 300,
                    "variant": "MiniBatchKMeans",
                },
            )
            results.append(("MiniBatch", k, m))

    # -------------------------------------------------------------
    # 4. BisectingKMeans -- hierarchical variant
    # -------------------------------------------------------------
    for k in [50, 80] if not args.quick else [50]:
        m = run_experiment(
            f"Bisecting-k{k}",
            BisectingKMeans(n_clusters=k, random_state=42, n_init=10),
            embeddings,
            metadata,
            {**base, "variant": "BisectingKMeans", "n_init": 10},
        )
        results.append(("Bisecting", k, m))

    # -------------------------------------------------------------
    # 5. PCA + KMeans -- reduce dimensionality first
    # -------------------------------------------------------------
    for n_components in [64, 128] if not args.quick else [64]:
        log.info("Applying PCA (384 -> %d)", n_components)
        pca = PCA(n_components=n_components, random_state=42)
        embeddings_pca = pca.fit_transform(embeddings)
        variance_retained = float(pca.explained_variance_ratio_.sum())
        log.info("Variance retained: %.4f", variance_retained)

        # Save PCA model inside the embedding-model-specific directory.
        pca_path = os.path.join(
            model_output_dir,
            f"pca_{n_components}.joblib",
        )
        dump(pca, pca_path)

        for k in [50, 80]:
            m = run_experiment(
                f"PCA{n_components}-KMeans-k{k}",
                KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300),
                embeddings_pca,
                metadata,
                {
                    **base,
                    "pca_components": n_components,
                    "pca_model_path": os.path.basename(pca_path),
                    "variance_retained": round(variance_retained, 4),
                    "n_init": 10,
                    "max_iter": 300,
                    "variant": "PCA+KMeans",
                },
                preprocessing_artifact=pca_path,
            )
            results.append(("PCA+KMeans", k, m))

    # -- Summary -------------------------------------------------
    log.info("=" * 60)
    log.info("EXPERIMENT SWEEP COMPLETE -- %d runs", len(results))
    log.info("=" * 60)

    best = max(results, key=lambda x: x[2]["silhouette_score"])
    log.info("Best: %s k=%s", best[0], best[1])
    log.info("  silhouette: %.4f", best[2]["silhouette_score"])
    log.info("  davies_bouldin: %.4f", best[2]["davies_bouldin_score"])
    log.info("  training_time: %.1fs", best[2]["training_time_sec"])
    log.info("View all runs at MLflow UI")

    # save best model metrics for dvc
    metrics_out = {
        "best_algorithm": best[0],
        "best_k": best[1],
        "silhouette_score": round(best[2]["silhouette_score"], 4),
        "davies_bouldin_score": round(best[2]["davies_bouldin_score"], 4),
        "calinski_harabasz_score": round(best[2]["calinski_harabasz_score"], 4),
        "training_time_sec": round(best[2]["training_time_sec"], 1),
        "total_experiments": len(results),
    }
    metrics_path = os.path.join(model_output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics_out, f, indent=2)
    log.info("Metrics saved: %s", metrics_path)


if __name__ == "__main__":
    main()
