"""
Train K-Means on article embeddings with MLflow tracking.

Usage:
    python src/models/train_kmeans.py --k 30 50 100
"""

import argparse
import logging
import os
import time
import numpy as np
import pandas as pd
import mlflow
from joblib import dump
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

EMBEDDINGS_PATH = "/data/embeddings/corpus_embeddings.npy"
METADATA_PATH = "/data/embeddings/metadata.parquet"
OUTPUT_DIR = "/models/kmeans"
EXPERIMENT_NAME = "wiki-kmeans-clustering"


def train_single_k(embeddings, k, random_state=42):
    """Train KMeans for a given k, return model and metrics."""
    log.info("Training KMeans with k=%d", k)

    start = time.time()
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10, max_iter=300)
    kmeans.fit(embeddings)
    train_time = time.time() - start

    labels = kmeans.labels_
    n = len(embeddings)
    if n > 20000:
        rng = np.random.RandomState(random_state)
        sample_idx = rng.choice(n, 20000, replace=False)
        sil = silhouette_score(embeddings[sample_idx], labels[sample_idx])
        log.info("Silhouette computed on 20k sample")
    else:
        sil = silhouette_score(embeddings, labels)

    ch = calinski_harabasz_score(embeddings, labels)
    db = davies_bouldin_score(embeddings, labels)

    unique, counts = np.unique(labels, return_counts=True)

    metrics = {
        "k": k,
        "inertia": kmeans.inertia_,
        "silhouette_score": sil,
        "calinski_harabasz_score": ch,
        "davies_bouldin_score": db,
        "training_time_sec": train_time,
        "n_samples": n,
        "n_features": embeddings.shape[1],
        "min_cluster_size": int(counts.min()),
        "max_cluster_size": int(counts.max()),
        "mean_cluster_size": float(counts.mean()),
    }

    for name, val in metrics.items():
        log.info("  %s: %s", name, val)

    return kmeans, labels, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, nargs="+", default=[50],
                        help="Number of clusters (space-separated)")
    args = parser.parse_args()

    log.info("Loading embeddings from %s", EMBEDDINGS_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)
    metadata = pd.read_parquet(METADATA_PATH)
    log.info("Embeddings: %s, Metadata: %d rows", embeddings.shape, len(metadata))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    mlflow.set_experiment(EXPERIMENT_NAME)

    best_sil = -1
    best_run_id = None
    best_k = None

    for k in args.k:
        with mlflow.start_run(run_name=f"kmeans-k{k}"):
            mlflow.log_param("model_type", "KMeans")
            mlflow.log_param("n_clusters", k)
            mlflow.log_param("n_init", 10)
            mlflow.log_param("max_iter", 300)
            mlflow.log_param("embedding_model", "all-MiniLM-L6-v2")
            mlflow.log_param("n_samples", embeddings.shape[0])
            mlflow.log_param("embedding_dim", embeddings.shape[1])

            model, labels, metrics = train_single_k(embeddings, k)

            for name, val in metrics.items():
                if name != "k":
                    mlflow.log_metric(name, val)

            local_model_path = os.path.join(OUTPUT_DIR, f"kmeans_k{k}.joblib")
            dump(model, local_model_path)
            mlflow.log_artifact(local_model_path)

            metadata_with_clusters = metadata.copy()
            metadata_with_clusters["cluster"] = labels
            assignments_path = os.path.join(OUTPUT_DIR, f"assignments_k{k}.parquet")
            metadata_with_clusters.to_parquet(assignments_path, index=False)
            mlflow.log_artifact(assignments_path)

            run_id = mlflow.active_run().info.run_id
            log.info("Logged run %s for k=%d", run_id, k)

            if metrics["silhouette_score"] > best_sil:
                best_sil = metrics["silhouette_score"]
                best_run_id = run_id
                best_k = k

    log.info("Best model: k=%d, silhouette=%.4f, run_id=%s", best_k, best_sil, best_run_id)


if __name__ == "__main__":
    main()
