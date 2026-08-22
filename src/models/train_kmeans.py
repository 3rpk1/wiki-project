"""
Step 2: Train K-Means on article embeddings with MLflow tracking.

Usage:
    python src/models/train_kmeans.py                    # default k=50
    python src/models/train_kmeans.py --k 30 50 100      # sweep multiple k values
    python src/models/train_kmeans.py --k 50 --register  # train & register best model

Reads:  data/embeddings/corpus_embeddings.npy
        data/embeddings/metadata.parquet
Writes: models/kmeans/  (joblib model + cluster assignments)
Tracks: MLflow experiment "wiki-kmeans-clustering"
"""

import argparse
import os
import time
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from joblib import dump
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)

# -- Config ------------------------------------------------------
EMBEDDINGS_PATH = "/data/embeddings/corpus_embeddings.npy"
METADATA_PATH = "/data/embeddings/metadata.parquet"
OUTPUT_DIR = "/models/kmeans"
EXPERIMENT_NAME = "wiki-kmeans-clustering"
REGISTERED_MODEL_NAME = "wiki-science-kmeans"


def train_single_k(embeddings, k, random_state=42):
    """Train KMeans for a given k, return model and metrics."""
    print(f"\n{'=' * 50}")
    print(f"Training K-Means with k={k}")
    print(f"{'=' * 50}")

    start = time.time()
    kmeans = KMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=10,
        max_iter=300,
    )
    kmeans.fit(embeddings)
    train_time = time.time() - start

    labels = kmeans.labels_

    # Compute on a sample if dataset is large (silhouette is O(n^2))
    n = len(embeddings)
    if n > 20_000:
        rng = np.random.RandomState(random_state)
        sample_idx = rng.choice(n, 20_000, replace=False)
        sil = silhouette_score(embeddings[sample_idx], labels[sample_idx])
        print("  (silhouette computed on 20k sample)")
    else:
        sil = silhouette_score(embeddings, labels)

    ch = calinski_harabasz_score(embeddings, labels)
    db = davies_bouldin_score(embeddings, labels)

    metrics = {
        "k": k,
        "inertia": kmeans.inertia_,
        "silhouette_score": sil,
        "calinski_harabasz_score": ch,
        "davies_bouldin_score": db,
        "training_time_sec": train_time,
        "n_samples": n,
        "n_features": embeddings.shape[1],
    }

    # Cluster size distribution
    unique, counts = np.unique(labels, return_counts=True)
    metrics["min_cluster_size"] = int(counts.min())
    metrics["max_cluster_size"] = int(counts.max())
    metrics["mean_cluster_size"] = float(counts.mean())

    for name, val in metrics.items():
        print(f"  {name}: {val}")

    return kmeans, labels, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--k", type=int, nargs="+", default=[50],
        help="Number of clusters to try (space-separated for sweep)",
    )
    parser.add_argument(
        "--register", action="store_true",
        help="Register the best model in MLflow Model Registry",
    )
    args = parser.parse_args()

    # -- Load embeddings -----------------------------------------
    print("Loading embeddings...")
    embeddings = np.load(EMBEDDINGS_PATH)
    metadata = pd.read_parquet(METADATA_PATH)
    print(f"  Embeddings: {embeddings.shape}")
    print(f"  Metadata:   {len(metadata)} rows")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # -- MLflow setup --------------------------------------------
    mlflow.set_experiment(EXPERIMENT_NAME)

    best_sil = -1
    best_run_id = None
    best_k = None

    # -- Train loop ----------------------------------------------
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

            # Log metrics
            for name, val in metrics.items():
                if name != "k":
                    mlflow.log_metric(name, val)

            # Save model locally via joblib
            local_model_path = os.path.join(OUTPUT_DIR, f"kmeans_k{k}.joblib")
            dump(model, local_model_path)
            mlflow.log_artifact(local_model_path)

            # Save cluster assignments
            metadata_with_clusters = metadata.copy()
            metadata_with_clusters["cluster"] = labels
            assignments_path = os.path.join(OUTPUT_DIR, f"assignments_k{k}.parquet")
            metadata_with_clusters.to_parquet(assignments_path, index=False)
            mlflow.log_artifact(assignments_path)

            run_id = mlflow.active_run().info.run_id

            if metrics["silhouette_score"] > best_sil:
                best_sil = metrics["silhouette_score"]
                best_run_id = run_id
                best_k = k

    # -- Summary -------------------------------------------------
    print(f"\n{'=' * 50}")
    print(f"Best model: k={best_k}, silhouette={best_sil:.4f}")
    print(f"MLflow run ID: {best_run_id}")


if __name__ == "__main__":
    main()
