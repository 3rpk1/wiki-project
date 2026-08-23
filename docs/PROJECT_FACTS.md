# Science Explore - Verified Project Facts

Frozen for final DA5402W MLOps project documentation.

Use this file as the factual reference for:
- README
- final report
- presentation
- viva preparation

Do not copy older numbers from stale screenshots or earlier report drafts.

---

## 1. Project

Project name:

Science Explore - Semantic Search on Wikipedia Science Articles

Purpose:

Build an end-to-end MLOps pipeline that extracts science-related Wikipedia
articles, generates semantic embeddings, evaluates clustering approaches,
deploys semantic search through an API, and provides reproducibility,
monitoring, orchestration, and CI/CD.

---

## 2. Dataset

Source:
- Wikipedia multistream dump

Original source size:
- approximately 26 GB

Final processed science corpus:
- 57,896 articles

Science article selection:
- science_categories.csv is derived from Wikipedia category metadata
- source metadata comes from Wikipedia linktarget and categorylinks SQL dumps
- science-related categories are selected using domain keywords
- multistream byte offsets are used for targeted article extraction

science_categories.csv:
- approximately 728,914 data records

Final validation:
- 6 validation checks
- 6/6 passed

Final validation found no:
- null records
- empty required fields
- duplicate records

---

## 3. Data Processing

Primary processing technologies:
- Apache Airflow
- Apache Spark

Wikipedia extraction uses the multistream index and byte offsets rather than
repeatedly scanning the complete compressed dump.

Spark is used for cleaning and construction of the processed science dataset.

---

## 4. Embedding Models

Two SentenceTransformer embedding models were evaluated:

1. all-MiniLM-L6-v2
2. paraphrase-MiniLM-L6-v2

Original embedding dimension:
- 384

Production embedding model:
- all-MiniLM-L6-v2

Embedding generation uses:

normalize_embeddings=True

Therefore the stored original corpus embeddings are unit-normalized.

The SentenceTransformer model files are stored locally so embedding generation
and serving can operate without downloading the model from the internet.

---

## 5. Clustering Experiment Design

Clustering algorithms evaluated:

1. KMeans
2. MiniBatchKMeans
3. BisectingKMeans

Experiment dimensions also included combinations of:
- number of clusters
- PCA usage/configuration
- initialization/configuration variants

Controlled experiment design:
- 17 clustering configurations per embedding model
- 2 embedding models
- 34 controlled configurations across the two embedding-model families

Preferred wording:

"34 controlled clustering configurations across two embedding models."

Do NOT describe this as:
- 34 clustering algorithms
- 34 different algorithms

Historical MLflow contains additional reruns, so the total historical MLflow
run count is greater than the 34 controlled configurations.

The later DVC reproducibility run is separate from the original controlled
comparison.

---

## 6. Production Clustering Model

Production clustering algorithm:
- KMeans

Clusters:
- 50

Production routing representation:
- PCA64

Original embedding representation:
- 384 dimensions

Production embedding model:
- all-MiniLM-L6-v2

Production MLflow experiment:
- wiki-kmeans-allMiniLM

Production MLflow run ID:
- 62d510783db7409ab6ef39e97a9a88d0

Recorded metrics:

Silhouette score:
- 0.049546390771865845

Calinski-Harabasz score:
- approximately 588.6049

Davies-Bouldin score:
- approximately 3.19597

PCA variance retained:
- approximately 0.5583

Interpretation:

The absolute silhouette score is low.

Do not claim that the clustering produces strongly separated semantic classes.

In the deployed search system, clustering is primarily used as an efficient
candidate-routing mechanism.

---

## 7. Final Search Architecture

Final deployed search path:

User query
-> all-MiniLM-L6-v2
-> normalized 384-D query embedding
-> PCA64 transformation
-> KMeans-50
-> identify 3 nearest clusters
-> collect candidate articles from those clusters
-> rerank candidates using original normalized 384-D embeddings
-> return top-K results

Important distinction:

PCA64 + KMeans are used for routing.

The final candidate ranking is performed in the original 384-D embedding
space.

Because both query and corpus vectors are normalized, final cosine similarity
is implemented efficiently as a vector dot product.

---

## 8. Health Endpoint Dimension Note

The current /health response reports:

embedding_dim = 64

This value comes from the PCA-transformed corpus representation used by the
production KMeans routing model.

It does NOT mean that the SentenceTransformer model produces 64-D embeddings.

Correct interpretation:

- SentenceTransformer embedding = 384-D
- PCA routing representation = 64-D
- final reranking representation = original 384-D

Use this distinction consistently in the report and presentation.

---

## 9. Retrieval Evaluation

A deterministic retrieval-consistency diagnostic was performed using:

- 100 pseudo-queries
- top-K = 10
- self-match excluded
- actual production routing through 3 nearest KMeans clusters
- exhaustive original 384-D cosine retrieval as the reference

Metric:

Recall@10 relative to exhaustive 384-D cosine retrieval

This is NOT a human-labelled relevance benchmark.

Results:

### PCA64 candidate ranking

Recall@10:
- 0.493

### Original 384-D candidate reranking

Recall@10:
- 0.852

Candidate routing:

Mean candidate-set fraction:
- 6.60%

Mean candidate-set size:
- approximately 3,821 articles

Corpus size:
- 57,896 articles

Therefore KMeans routing reduces the average candidate search to approximately
6.6% of the corpus before final reranking.

Correct interpretation:

The 384-D reranking substantially improves agreement with exhaustive
embedding-space retrieval.

Do NOT call 0.852:
- classification accuracy
- human relevance accuracy
- ground-truth semantic recall
- human-labelled search quality

---

## 10. Final API Performance

Final deployed implementation includes:
- PCA64 + KMeans routing
- three-cluster candidate selection
- original 384-D reranking

Load test:
- 100 requests
- concurrency = 4
- errors = 0

Measured results:

Throughput:
- 8.6 requests/second

Latency:
- minimum = 0.075 s
- median/p50 = 0.416 s
- p95 = 0.930 s
- p99 = 0.985 s
- maximum = 0.985 s

Correct wording:

"100 requests at concurrency 4."

Do NOT call this:
"100 concurrent users."

An earlier PCA64-only ranking implementation produced higher throughput.
Those older performance numbers must not be presented as the final deployed
system performance.

---

## 11. MLflow

MLflow is used for:
- experiment tracking
- parameters
- clustering metrics
- trained model artifacts
- PCA preprocessing artifacts
- cluster-assignment artifacts

MLflow version used by server/client:
- mlflow==2.22.0

Artifact handling was corrected so MLflow serves and stores run artifacts
properly.

Verified reproducibility experiment:

Experiment:
- wiki-kmeans-dvc-repro

Run ID:
- 9fbcdca41c104dac9139f78379bec650

Verified artifacts:

- assignments/PCA64-KMeans-k50_assignments.parquet
- model/PCA64-KMeans-k50.joblib
- preprocessing/pca_64.joblib

Any old report screenshot showing:

"No artifacts recorded"

is stale and must be replaced.

---

## 12. DVC

DVC is used for reproducibility and data/model artifact versioning.

DVC version verified during final work:
- 3.67.1

Remote:
- Google Drive

DVC-managed assets include:
- processed dataset
- interim dataset
- embedding outputs
- locally stored embedding-model assets
- deterministic training outputs

The approximately 26 GB raw Wikipedia dump is not stored in DVC.

Instead, acquisition is documented through:
- scripts/download_wikipedia_dump.sh

DVC pipeline:

validate
-> embed
-> train

dvc.lock records stage dependencies and outputs.

Final status during verification:
- Data and pipelines are up to date.

---

## 13. Airflow

There are two production DAGs.

### DAG 1

Name:
- wikipedia_semantic_dataset_preparation

Purpose:
- data acquisition/preparation pipeline

Logical flow:

science category manifest
-> Wikipedia multistream extraction
-> Spark cleaning
-> Spark dataset construction
-> processed science dataset

### DAG 2

Name:
- ml_training_pipeline

Purpose:
- ML workflow

Logical flow:

data validation
-> embedding generation
-> baseline training
-> experiment sweep
-> model selection
-> application deployment/restart

These must remain represented as two separate workflows in the architecture
diagram.

Development/test DAGs are not part of the production architecture.

---

## 14. Docker Compose

Main Docker Compose services:

1. mlflow
2. app
3. prometheus
4. grafana
5. spark
6. training
7. airflow

Total:
- 7 services

Docker Compose provides the project runtime environment.

---

## 15. Monitoring

Prometheus:
- scrapes Flask application metrics

Grafana:
- uses provisioned Prometheus datasource
- uses provisioned dashboard configuration

Application monitoring includes:
- request count
- request latency
- HTTP response status
- search result-count distribution

The Grafana error-rate query was corrected so a zero-error period displays
zero instead of "No Data."

Both successful requests and deliberate HTTP 400 requests were used to verify
monitoring behavior.

---

## 16. Testing

Latest complete test run:

- 20 tests passed
- 0 failures

The disposable test container produced one pytest cache warning because the
repository was intentionally mounted read-only.

That warning is not a test failure.

---

## 17. CI

GitHub Actions CI runs for:
- pushes
- pull requests targeting main

CI includes:
- flake8 linting
- Black formatting check
- automated tests
- Docker image build checks
- Docker Compose configuration validation

Black is currently informational/non-blocking.

Do not describe every formatting check as a blocking CI gate.

---

## 18. CD

CD is triggered by version tags matching:

v*

The workflow builds and publishes versioned/latest container images to:
- GitHub Container Registry

Correct wording:

"The CD workflow builds and publishes versioned container images."

Do NOT claim:

"The project automatically deploys to a remote production server."

---

## 19. Final Architecture Summary

### Data plane

Wikipedia dump
+ science category metadata
-> Airflow dataset DAG
-> multistream extraction
-> Spark processing
-> validated science dataset
-> DVC

### ML plane

DVC dataset
-> embedding generation
-> clustering configurations
-> MLflow
-> model selection
-> production PCA64 + KMeans-50 routing model

### Serving plane

Query
-> MiniLM 384-D embedding
-> PCA64
-> KMeans candidate routing
-> 3 nearest clusters
-> original 384-D reranking
-> ranked results
-> Flask/Gunicorn API

### Operations plane

Flask API
-> Prometheus
-> Grafana

Git/GitHub
-> GitHub Actions CI/CD

Docker Compose hosts the runtime services.

---

## 20. Final Documentation Warnings

Do not write:

- "34 algorithms"
- "34 clustering algorithms"
- "Recall@10 = 0.852 search accuracy"
- "Recall@10 = 0.852 human relevance"
- "100 concurrent users"
- "The clusters are strongly separated"
- "The silhouette score proves semantic quality"
- "CD automatically deploys to production"
- "SentenceTransformer embeddings are 64-D"
- "No artifacts were recorded in MLflow"

Use the qualified terminology in this file.
