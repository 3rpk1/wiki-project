# Science Explore

Semantic search over Wikipedia science articles with an end-to-end MLOps pipeline.

**Team 20 | DA5402W MLOps Project | IIT Madras**

| Member | Roll Number | Primary contribution |
|---|---|---|
| Yashwanth T | DA25M639 | ML pipeline, deployment, CI/CD, monitoring |
| Ram Prajith Kumar P | DA25G520 | Data pipeline, Spark jobs, Airflow DAGs |

## Overview

Science Explore processes a Wikipedia multistream dump into a validated corpus of **57,896 science articles**, generates SentenceTransformer embeddings, evaluates controlled clustering configurations, tracks experiments and artifacts with MLflow, versions data/ML assets with DVC, orchestrates data and ML workflows with Airflow, serves semantic search through Flask/Gunicorn, and monitors the API with Prometheus and Grafana.

The final search path is:

```text
Natural-language query
  -> all-MiniLM-L6-v2 (normalized 384-D embedding)
  -> PCA64
  -> KMeans-50 candidate routing
  -> 3 nearest clusters
  -> original 384-D candidate reranking
  -> top-K Wikipedia science articles
```

PCA64 and KMeans are used for routing; final ranking uses the original 384-D embedding space.

## Architecture

```mermaid
flowchart LR
    A[Wikipedia multistream dump] --> B[Airflow DAG 1]
    C[Science category manifest] --> B
    B --> D[Spark extraction / cleaning / build]
    D --> E[57,896 validated articles]
    E --> F[DVC]
    F --> G[Airflow DAG 2]
    G --> H[384-D embeddings]
    H --> I[34 controlled clustering configurations]
    I --> J[MLflow metrics + artifacts]
    J --> K[PCA64 + KMeans-50 production routing model]
    K --> L[Flask / Gunicorn]
    L --> M[3-cluster routing]
    M --> N[384-D reranking]
    N --> O[Top-K results]
    L --> P[Prometheus]
    P --> Q[Grafana]
    R[Git / GitHub] --> S[GitHub Actions CI/CD]
```

Two production Airflow workflows are kept separate:

1. `wikipedia_semantic_dataset_preparation` - extraction, Spark cleaning, Spark dataset construction.
2. `ml_training_pipeline` - validation, embedding generation, baseline training, experiment sweep, model selection, application deployment/restart.

## Key verified facts

- Source: approximately **26 GB** Wikipedia multistream dump.
- Final corpus: **57,896** science articles.
- Validation: **6/6 checks passed**.
- Embedding models evaluated: `all-MiniLM-L6-v2` and `paraphrase-MiniLM-L6-v2`.
- Original embedding dimension: **384**.
- Controlled experiment design: **17 configurations per embedding model = 34 controlled configurations across two embedding models**.
- Clustering algorithms: KMeans, MiniBatchKMeans, BisectingKMeans, plus PCA/configuration variants.
- Production routing model: **all-MiniLM-L6-v2 + PCA64 + KMeans(k=50)**.
- Production run: `62d510783db7409ab6ef39e97a9a88d0`.
- Silhouette: **0.04955**; the low absolute value is treated as a routing-quality signal, not proof of strongly separated semantic classes.
- Final test suite: **20 passed, 0 failed**.
- Runtime: **7 Docker Compose services**.

## Retrieval evaluation

A deterministic 100-query diagnostic used exhaustive cosine retrieval in the original 384-D embedding space as the reference, with self-matches excluded.

| Ranking method | Recall@10 | Mean candidate fraction |
|---|---:|---:|
| PCA64 candidate ranking | 0.493 | 6.60% |
| **Original 384-D reranking** | **0.852** | **6.60%** |

The routed candidate set contains about **3,821 of 57,896 articles on average**.

`Recall@10 = 0.852` means **Recall@10 relative to exhaustive 384-D cosine retrieval**. It is not a human-labelled semantic relevance or classification-accuracy metric.

## Final API performance

Final deployed configuration: PCA64/KMeans routing + original 384-D reranking.

- Load test: **100 requests at concurrency 4**.
- Errors: **0**.
- Throughput: **8.6 requests/s**.
- p50 latency: **0.416 s**.
- p95 latency: **0.930 s**.
- p99 latency: **0.985 s**.

An earlier PCA64-only ranking implementation was faster; those older throughput numbers are not the final deployed-system result.

## Quick start

### 1. Clone

```bash
git clone https://github.com/3rpk1/wiki-project.git
cd wiki-project
```

The final evaluation branch is intended to be `main` after final integration and submission cleanup.

### 2. Restore DVC-managed artifacts

Install DVC with Google Drive support and restore the tracked assets:

```bash
pip install 'dvc[gdrive]'
dvc pull
```

The raw Wikipedia source dump is intentionally not duplicated in DVC. Its acquisition is documented in:

```text
scripts/download_wikipedia_dump.sh
```

Science-category provenance/generation is documented in:

```text
scripts/generate_science_categories.py
```

### 3. Start the stack

```bash
docker compose up -d --build
```

Main services:

| Service | Typical local endpoint | Purpose |
|---|---|---|
| Spark | `localhost:15002` | Spark Connect / data processing |
| Airflow | `localhost:8082` | Workflow orchestration |
| MLflow | `localhost:5000` | Experiment tracking and artifacts |
| Training | internal | Embedding/training/model-selection jobs |
| App | `localhost:5001` | Semantic-search API and web UI |
| Prometheus | `localhost:9090` | Metrics collection |
| Grafana | `localhost:3000` | Monitoring dashboard |

Verify the stack:

```bash
docker compose ps
curl http://localhost:5001/health
```

## Reproducible ML pipeline

The DVC pipeline is:

```text
validate -> embed -> train
```

Inspect it with:

```bash
dvc dag
dvc status
```

Reproduce the tracked stages when the required DVC artifacts are available:

```bash
dvc repro
```

A deterministic reproducibility run is tracked in MLflow under:

- Experiment: `wiki-kmeans-dvc-repro`
- Run: `9fbcdca41c104dac9139f78379bec650`

Verified artifact groups include:

```text
assignments/
model/
preprocessing/
```

## API

```text
GET  /          Web UI
GET  /health    Health and production-model metadata
POST /search    Semantic search
POST /compare   Comparison endpoint
GET  /metrics   Prometheus metrics
```

Example:

```bash
curl -X POST http://localhost:5001/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"quantum entanglement","top_k":5}'
```

## MLOps components

### Data processing
- Wikipedia multistream index and byte-offset extraction.
- Apache Spark cleaning and dataset construction.
- Automated 6-check validation.

### Data/model reproducibility
- DVC + Google Drive remote.
- `dvc.yaml` and `dvc.lock`.
- Local SentenceTransformer model assets for offline execution.

### Experiment tracking
- MLflow `2.22.0` server/client contract.
- Parameters, clustering metrics, PCA objects, trained model artifacts, and cluster assignments.

### Orchestration
- Separate Airflow data and ML DAGs.
- Airflow orchestrates work across sibling Docker services in the current Linux Compose environment.

### Deployment
- Flask API served with Gunicorn.
- Docker Compose runtime.

### Monitoring
- Prometheus scrapes API metrics every 15 seconds.
- Grafana dashboard includes request rate, latency, errors, and result-count information.

### Testing
- 20 automated tests passed in the final full-suite run.
- Separate load and retrieval-consistency diagnostics are retained under project evidence/report materials.

### CI/CD
- CI runs on pushes and pull requests targeting `main`.
- CI includes flake8, tests, Docker image builds, and Compose configuration validation.
- Black formatting is informational/non-blocking in the current workflow.
- `v*` tags trigger CD image build/publish to GitHub Container Registry.
- The workflow publishes images; it should not be described as automatic remote-server deployment.

## Project structure

```text
wiki-project/
|-- .github/workflows/         CI/CD
|-- airflow/dags/              production Airflow DAGs
|-- data/                      DVC-tracked/generated data assets
|-- docs/                      verified facts, architecture, challenges
|-- models/                    DVC-tracked local/production model assets
|-- monitoring/                Prometheus + Grafana configuration
|-- report/                    report, slides, screenshot evidence
|-- scripts/                   acquisition/reproducibility helpers
|-- spark/jobs/                Spark ETL jobs
|-- src/api/                   Flask/Gunicorn application
|-- src/models/                embedding/training/selection pipeline
|-- tests/                     unit/integration/load tests
|-- docker-compose.yml
|-- dvc.yaml
|-- dvc.lock
|-- requirements.txt
```

## Challenges and lessons learned

The main engineering challenges were:

1. Efficient extraction from the large Wikipedia multistream source.
2. DVC reproducibility for large and numerous data/model artifacts.
3. MLflow artifact visibility and path consistency across containers.
4. Airflow Docker orchestration on a Linux host with SELinux enforcement.
5. Balancing retrieval consistency against serving latency.

See `docs/CHALLENGES_AND_LESSONS.md` for the detailed report-ready discussion.

## Report and presentation

The final report and presentation are maintained under `report/`. Extra captured screenshots are intentionally retained as viva/backup evidence rather than all being inserted into the report.
