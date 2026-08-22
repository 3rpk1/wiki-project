"""
Auto model selection - pick the best model from MLflow experiments.

Queries all MLflow experiments, selects best by silhouette score,
copies model + PCA to production path used by the Flask app.

Usage:
    python src/models/select_best_model.py
    python src/models/select_best_model.py --metric davies_bouldin_score --minimize
"""

import argparse
import json
import os
import shutil
import glob
import mlflow
from mlflow.tracking import MlflowClient

PRODUCTION_DIR = "/models/kmeans/production"
MODELS_DIR = "/models/kmeans"
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", default="silhouette_score", help="metric to rank by")
    parser.add_argument("--minimize", action="store_true",
                        help="lower is better (e.g. davies_bouldin)")
    args = parser.parse_args()

    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()

    # search across all experiments
    experiments = client.search_experiments()
    exp_ids = [e.experiment_id for e in experiments]

    if not exp_ids:
        print("No experiments found")
        return

    print(f"Searching {len(exp_ids)} experiments for best model...")

    runs = client.search_runs(
        experiment_ids=exp_ids,
        filter_string="status = 'FINISHED'",
        order_by=[f"metrics.{args.metric} {'ASC' if args.minimize else 'DESC'}"],
        max_results=1,
    )

    if not runs:
        print("No completed runs found")
        return

    best = runs[0]
    run_id = best.info.run_id
    metric_val = best.data.metrics.get(args.metric, "N/A")
    algo = best.data.params.get("algorithm", "unknown")
    k = best.data.params.get("n_clusters", "?")
    emb_model = best.data.params.get("embedding_model", "unknown")
    pca_components = best.data.params.get("pca_components", None)
    exp_name = client.get_experiment(best.info.experiment_id).name

    print(f"Best run: {run_id}")
    print(f"  Experiment: {exp_name}")
    print(f"  Algorithm: {algo}, k={k}")
    print(f"  Embedding model: {emb_model}")
    print(f"  PCA components: {pca_components}")
    print(f"  {args.metric}: {metric_val}")

    # set up production dir
    os.makedirs(PRODUCTION_DIR, exist_ok=True)

    # clear old production files
    for f in glob.glob(os.path.join(PRODUCTION_DIR, "*")):
        os.remove(f)

    # download model artifacts from mlflow
    artifacts = client.list_artifacts(run_id)
    for art in artifacts:
        local = client.download_artifacts(run_id, art.path, dst_path="/tmp/best_model")
        dest = os.path.join(PRODUCTION_DIR, "best_kmeans.joblib")
        shutil.copy2(local, dest)
        print(f"  Copied model: {dest}")
        break  # first artifact is the joblib model

    # copy matching PCA model if this was a PCA run
    if pca_components:
        pca_filename = best.data.params.get("pca_model_path", None)
        if pca_filename:
            pca_src = os.path.join(MODELS_DIR, pca_filename)
        else:
            # fallback to old naming
            pca_src = os.path.join(MODELS_DIR, f"pca_{pca_components}.joblib")

        pca_dest = os.path.join(PRODUCTION_DIR, "best_pca.joblib")
        if os.path.isfile(pca_src):
            shutil.copy2(pca_src, pca_dest)
            print(f"  Copied PCA: {pca_dest}")
        else:
            # try glob for any matching PCA
            matches = glob.glob(os.path.join(MODELS_DIR, f"pca_{pca_components}_*.joblib"))
            if matches:
                shutil.copy2(matches[0], pca_dest)
                print(f"  Copied PCA: {pca_dest} (from {os.path.basename(matches[0])})")
            else:
                print(f"  WARNING: PCA model not found")

    # write model info as json
    info = {
        "run_id": run_id,
        "experiment": exp_name,
        "algorithm": algo,
        "n_clusters": k,
        "embedding_model": emb_model,
        "pca_components": pca_components,
        args.metric: metric_val,
    }
    info_path = os.path.join(PRODUCTION_DIR, "model_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2, default=str)

    print(f"\nProduction model updated at {PRODUCTION_DIR}/")
    print(f"  model:  best_kmeans.joblib")
    if pca_components:
        print(f"  pca:    best_pca.joblib")
    print(f"  info:   model_info.json")
    print("\nRestart wiki-app to serve the new model.")


if __name__ == "__main__":
    main()
