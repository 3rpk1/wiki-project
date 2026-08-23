# Science Explore

Semantic search engine for Wikipedia science articles, built with an end-to-end MLOps pipeline.

**Team 20** | DA5402W MLOps Project | IIT Madras

| Member | Roll Number | Contribution |
|--------|-------------|-------------|
| Yashwanth | DA25M639 | ML pipeline, deployment, CI/CD, monitoring |
| Ram Prajith Kumar P | DA25G520 | Data pipeline, Spark jobs, Airflow DAGs |


## Overview

Science Explore processes 57,896 Wikipedia science articles through a complete MLOps pipeline: data ingestion via Apache Spark, orchestration through Airflow, embedding generation using sentence transformers, clustering with K-Means, experiment tracking via MLflow, and deployment as a Flask API with Prometheus + Grafana monitoring.

The system accepts natural language queries and returns the most relevant science articles using semantic similarity search within predicted clusters.


## Architecture

```
Wikipedia XML Dump (26GB)
        |
        v
[Apache Spark] -- extract, clean, build dataset --> Parquet (57,896 articles)
        |
        v
[Airflow] -- orchestrates full pipeline
        |
        v
[Sentence Transformers] -- all-MiniLM-L6-v2 --> Embeddings (57896 x 384)
        |
        v
[Experiment Sweep] -- 34 experiments across 5 algorithms, 2 embedding models
        |                    |
        v                    v
[MLflow Tracking]    [Auto Model Selection]
                             |
                             v
                    [Production Model] -- PCA(64) + KMeans(k=50)
                             |
                             v
                    [Flask API + Gunicorn] -- /search, /compare, /health
                             |
                             v
                    [Prometheus] --> [Grafana Dashboard]
```


## Quick Start

```bash
# Clone and start all services
git clone https://github.com/3rpk1/wiki-project.git
cd wiki-project
git checkout dev4
docker compose up -d --build
```

This starts 7 containers:

| Service | Port | Description |
|---------|------|-------------|
| wiki-spark | 15002 | Spark Connect server |
| wiki-airflow | 8082 | Airflow UI |
| wiki-mlflow | 5000 | MLflow experiment tracking |
| wiki-training | - | ML training (exec into it) |
| wiki-app | 5001 | Search API + Web UI |
| wiki-prometheus | 9090 | Metrics collection |
| wiki-grafana | 3000 | Monitoring dashboard (admin/admin) |


## Running the ML Pipeline

```bash
# Enter the training container
docker exec -it wiki-training bash

# Step 1: Validate data
python src/models/validate_data.py

# Step 2: Generate embeddings (~22 min on CPU)
python src/models/generate_embeddings.py

# Step 3: Run experiment sweep (17 configs, ~15 min)
python src/models/experiment_sweep.py

# Step 4: Auto-select and deploy best model
python src/models/select_best_model.py
exit

# Step 5: Restart app to serve new model
docker restart wiki-app
```

Or trigger the full pipeline from Airflow UI at localhost:8082 (DAG: ml_training_pipeline).


## Comparing Embedding Models

```bash
docker exec -it wiki-training bash

# Generate paraphrase embeddings
python src/models/generate_embeddings_paraphrase.py

# Run sweep on paraphrase embeddings
python src/models/experiment_sweep.py \
  --embeddings-dir /data/embeddings_paraphrase \
  --experiment-name wiki-kmeans-paraphrase
```


## API Endpoints

```
GET  /          Web UI with search and model comparison tabs
GET  /health    Service health check and model info
POST /search    {"query": "quantum mechanics", "top_k": 10}
POST /compare   {"query": "explain gravity", "top_k": 5}
GET  /metrics   Prometheus-compatible metrics
```


## Key Results

34 experiments across 2 embedding models and 5 clustering algorithms:

| Configuration | Silhouette | Davies-Bouldin |
|--------------|-----------|----------------|
| **all-MiniLM + PCA(64) + KMeans(k=50)** | **0.0495** | **3.20** |
| all-MiniLM + KMeans(k=50) | 0.0274 | 4.36 |
| paraphrase-MiniLM + PCA(64) + KMeans(k=50) | 0.0365 | 3.74 |
| all-MiniLM + MiniBatchKMeans(k=50) | 0.0231 | 4.70 |
| all-MiniLM + BisectingKMeans(k=50) | 0.0124 | 5.57 |

Search performance: 47.5 req/s, p50 latency 80ms, zero errors.


## MLOps Components

- **Data Versioning**: DVC for datasets and embeddings
- **Orchestration**: Airflow DAGs for data processing and ML training
- **Experiment Tracking**: MLflow with 34+ logged runs
- **Auto Model Selection**: Queries MLflow, promotes best model to production
- **CI/CD**: GitHub Actions (lint, test, build, push to GHCR)
- **Monitoring**: Prometheus + Grafana with request rate, latency, error rate dashboards
- **Data Validation**: Automated schema, null, and distribution checks
- **Reproducibility**: DVC pipeline (dvc.yaml) with validate, embed, train stages
- **Testing**: 15 unit tests + load test (100 concurrent requests)


## Project Structure

```
wiki-project/
|-- docker-compose.yml          # 7 services
|-- requirements.txt            # Python deps
|-- dvc.yaml                    # Reproducible ML pipeline
|-- airflow/dags/               # Data processing + ML training DAGs
|-- spark/jobs/                 # Spark ETL jobs
|-- src/
|   |-- models/
|   |   |-- generate_embeddings.py
|   |   |-- generate_embeddings_paraphrase.py
|   |   |-- train_kmeans.py
|   |   |-- experiment_sweep.py
|   |   |-- validate_data.py
|   |   |-- select_best_model.py
|   |-- api/
|       |-- main.py             # Flask + Gunicorn app
|-- monitoring/                 # Prometheus + Grafana config
|-- tests/                      # Unit tests + load test
|-- .github/workflows/          # CI/CD pipelines
```


## Tech Stack

Apache Spark, Apache Airflow, sentence-transformers, scikit-learn, MLflow, Flask, Gunicorn, Prometheus, Grafana, Docker, DVC, GitHub Actions


## Branch for Evaluation

**dev5** contains the complete, latest code.
