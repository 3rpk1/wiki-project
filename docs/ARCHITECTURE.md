# Science Explore - Final System Architecture

## Architecture Diagram

```mermaid
flowchart TB

    WIKI["Wikipedia Multistream Dump"]
    CAT["Science Category Manifest"]

    subgraph DAG1["Airflow DAG 1 - Dataset Preparation"]
        EXTRACT["Multistream Byte-Offset Extraction"]
        CLEAN["Spark Cleaning"]
        BUILD["Spark Dataset Construction"]
        DATASET["57,896 Science Articles"]
    end

    DVC["DVC<br/>Google Drive Remote"]

    subgraph DAG2["Airflow DAG 2 - ML Pipeline"]
        VALIDATE["Data Validation<br/>6/6 Checks"]
        EMBED["SentenceTransformer Embeddings<br/>384-D"]
        EXP["Clustering Experiments<br/>34 Controlled Configurations"]
        MLFLOW["MLflow<br/>Metrics + Artifacts"]
        SELECT["Model Selection"]
    end

    MODEL["Production Routing Model<br/>PCA64 + KMeans-50"]

    subgraph ONLINE["Online Semantic Search"]
        API["Flask / Gunicorn API"]
        QUERY["Query Embedding<br/>MiniLM 384-D"]
        PCA["PCA64"]
        ROUTE["KMeans Routing<br/>3 Nearest Clusters"]
        CAND["Candidate Set<br/>Mean 6.6% of Corpus"]
        RERANK["Original 384-D Reranking"]
        RESULT["Top-K Results"]
    end

    PROM["Prometheus"]
    GRAF["Grafana"]

    GIT["Git / GitHub"]
    CI["GitHub Actions<br/>CI/CD"]

    COMPOSE["Docker Compose<br/>7 Services"]

    CAT --> EXTRACT
    WIKI --> EXTRACT
    EXTRACT --> CLEAN
    CLEAN --> BUILD
    BUILD --> DATASET

    DATASET --> DVC

    DVC --> VALIDATE
    VALIDATE --> EMBED
    EMBED --> EXP
    EXP --> MLFLOW
    MLFLOW --> SELECT
    SELECT --> MODEL

    MODEL --> API
    API --> QUERY
    QUERY --> PCA
    PCA --> ROUTE
    ROUTE --> CAND
    CAND --> RERANK
    RERANK --> RESULT

    API --> PROM
    PROM --> GRAF

    GIT --> CI
    CI --> COMPOSE

    COMPOSE -. runtime .-> DAG1
    COMPOSE -. runtime .-> DAG2
    COMPOSE -. runtime .-> ONLINE
    COMPOSE -. runtime .-> MLFLOW
    COMPOSE -. runtime .-> PROM
    COMPOSE -. runtime .-> GRAF
```

---

## Data Pipeline

Wikipedia multistream dump
+ science category manifest
-> byte-offset extraction
-> Spark cleaning
-> Spark dataset construction
-> 57,896-article processed dataset

This workflow is orchestrated by the first Airflow DAG.

---

## ML Pipeline

Validated dataset
-> 384-D SentenceTransformer embeddings
-> clustering experiments
-> MLflow tracking
-> model selection
-> PCA64 + KMeans-50 production routing model

This workflow is orchestrated by the second Airflow DAG.

---

## Serving Pipeline

Query
-> all-MiniLM-L6-v2
-> normalized 384-D query embedding
-> PCA64
-> 3 nearest KMeans clusters
-> candidate subset
-> original 384-D cosine-equivalent dot-product reranking
-> top-K semantic search results

PCA64 and KMeans are used for routing.

Original 384-D SentenceTransformer embeddings are used for final ranking.

---

## Retrieval Trade-Off

Deterministic 100-query diagnostic:

PCA64 ranking:
- Recall@10 = 0.493

384-D reranking:
- Recall@10 = 0.852

Reference:
- exhaustive original 384-D cosine retrieval

Average routed candidate set:
- 6.60% of corpus

This is a retrieval-consistency diagnostic and not a human relevance
benchmark.

---

## Operations

Application:
- Flask / Gunicorn

Experiment tracking:
- MLflow

Data/model reproducibility:
- DVC

Workflow orchestration:
- Airflow

Distributed data processing:
- Spark

Monitoring:
- Prometheus
- Grafana

Runtime:
- Docker Compose

CI/CD:
- GitHub Actions
