# Science Explore - Challenges and Lessons Learned

This document records the real engineering challenges encountered while
building and finalizing the Science Explore MLOps project.

The final report should use a concise version of these points rather than
generic MLOps challenges.

---

## Challenge 1 - Processing a Very Large Wikipedia Source Efficiently

### Problem

The source Wikipedia multistream dump is approximately 26 GB.

A naive workflow that repeatedly scans and decompresses the complete dump for
every target article would be unnecessarily expensive in both time and I/O.

The project also needed a reproducible way to identify which Wikipedia pages
belonged to the science subset.

### Solution

The project used:

- Wikipedia category metadata,
- a generated science-category manifest,
- the Wikipedia multistream index,
- compressed-stream byte offsets,
- Spark-based cleaning and dataset construction.

The science-category manifest was derived from Wikipedia `linktarget` and
`categorylinks` SQL metadata using science-domain keywords.

The multistream index made it possible to locate relevant compressed blocks
instead of repeatedly processing the entire dump.

### Result

The large Wikipedia source was reduced to a processed corpus of:

- 57,896 science articles.

Final validation completed:

- 6/6 checks successfully.

### Lesson Learned

For large public datasets, the first optimization should often be at the data
access layer rather than the ML layer.

Metadata indexes and targeted extraction can reduce the amount of data that
must be decompressed and processed before model development even begins.

### Report-ready version

> Processing the approximately 26 GB Wikipedia dump efficiently was a major
> data-engineering challenge. Instead of repeatedly scanning the complete
> compressed source, the pipeline uses Wikipedia category metadata and the
> multistream index to identify relevant science pages and extract the
> corresponding compressed blocks by byte offset. Spark is then used for
> cleaning and dataset construction. This reduced unnecessary I/O while
> preserving a reproducible path to the final 57,896-article corpus.

---

## Challenge 2 - Making Large Data and ML Artifacts Reproducible

### Problem

The project contains several large or numerous artifacts:

- processed Wikipedia data,
- interim data,
- 384-D embeddings,
- local SentenceTransformer model files,
- trained clustering outputs.

Keeping all of these directly in Git is inappropriate.

The raw Wikipedia dump is also very large but is a public source dataset, so
storing another complete copy in project version control provides little
benefit.

During DVC remote synchronization, large directories containing many small
files could also require retries.

### Solution

The project uses:

- DVC for data and ML artifact versioning,
- Google Drive as the DVC remote,
- `dvc.yaml` for the reproducible pipeline,
- `dvc.lock` for dependency/output state,
- locally stored SentenceTransformer assets for offline execution.

The final DVC pipeline is:

validate
-> embed
-> train

The approximately 26 GB raw Wikipedia dump is not stored in DVC.

Instead, its acquisition is documented through:

`scripts/download_wikipedia_dump.sh`

This separates:

- reproducible generated project artifacts, which are DVC-managed,
- from a large publicly downloadable source dataset, which is reacquired
  through a documented script.

### Result

The final DVC verification reports:

- data and pipelines are up to date.

A deterministic training reproduction was also completed and its outputs were
tracked.

### Lesson Learned

Reproducibility does not mean that every byte must be copied into project
storage.

A better design distinguishes:

1. public source data that can be reacquired,
2. generated data that should be versioned,
3. model artifacts required for offline/repeatable execution.

### Report-ready version

> Reproducibility was complicated by the size and number of data and model
> artifacts. DVC with a Google Drive remote was used for processed/interim
> data, embeddings, local model assets, and deterministic training outputs,
> while `dvc.yaml` and `dvc.lock` capture the pipeline state. The public
> approximately 26 GB Wikipedia source dump is reacquired through a documented
> download script rather than duplicated in DVC. This separation reduced
> repository size while maintaining a reproducible workflow.

---

## Challenge 3 - MLflow Artifact Visibility Across Containers

### Problem

The project initially had MLflow runs in which metrics and run metadata were
visible, but the MLflow UI could show:

"No artifacts recorded"

or an apparently empty artifact view.

This was not simply a reporting problem.

The underlying issue was the artifact-storage contract between:

- the MLflow server,
- training clients,
- container paths,
- and artifact locations.

Different containers must agree on how artifacts are logged and served.

### Solution

The MLflow deployment was standardized so that:

- server and clients use `mlflow==2.22.0`,
- MLflow uses its artifact-serving mechanism,
- the server uses a shared artifact destination,
- model outputs are stored in model-specific directories,
- training logs model, PCA, and assignment artifacts under explicit paths.

Verified artifact structure includes:

- `model/PCA64-KMeans-k50.joblib`
- `preprocessing/pca_64.joblib`
- `assignments/PCA64-KMeans-k50_assignments.parquet`

A verified reproducibility run is available under:

- experiment: `wiki-kmeans-dvc-repro`
- run ID: `9fbcdca41c104dac9139f78379bec650`

### Result

MLflow now records and exposes the expected training and preprocessing
artifacts.

Any old report screenshot showing "No artifacts recorded" is stale and must be
replaced in the final report.

### Lesson Learned

Experiment tracking is not complete when only metrics are stored.

An MLOps tracking system must preserve the connection between:

- parameters,
- metrics,
- preprocessing,
- trained model,
- and generated outputs.

Containerized environments make path and artifact-store contracts especially
important.

### Report-ready version

> MLflow initially recorded runs and metrics correctly while some artifacts
> were not visible through the UI because the server and training containers
> did not share a consistent artifact-storage contract. The deployment was
> standardized on MLflow 2.22.0 with shared artifact serving and explicit
> artifact paths for the trained model, PCA preprocessing object, and cluster
> assignments. This highlighted that experiment tracking requires artifact
> lineage in addition to metrics.

---

## Challenge 4 - Airflow Orchestration Across Docker Containers on a SELinux Host

### Problem

The ML Airflow DAG needs to orchestrate operations that run in sibling Docker
containers, including training-related commands and application restart.

Airflow could contain the correct DAG logic while still being unable to
control sibling containers because access to the Docker daemon is a host-level
permission issue.

On the development Linux host, SELinux enforcement added another layer of
permission control beyond standard Unix group membership.

### Solution

The existing two-DAG architecture was preserved.

The Airflow service was given controlled access to the host Docker socket
through Docker Compose.

The runtime configuration included:

- `/var/run/docker.sock` mounted into Airflow,
- Docker socket group access,
- SELinux label handling required by the development host.

The Docker CLI available in the Airflow container was then used to execute
the existing orchestration logic.

### Verification

The following were verified successfully from Airflow:

- Docker access,
- execution inside the training container,
- data validation task,
- Spark connectivity task,
- application deployment/restart task.

The two production DAGs remain:

1. `wikipedia_semantic_dataset_preparation`
2. `ml_training_pipeline`

### Lesson Learned

Workflow orchestration has both a logical layer and an infrastructure layer.

A correct DAG is not enough if the orchestrator cannot access the services it
must control.

Container permissions and host security policies are therefore part of MLOps
reproducibility.

### Report-ready version

> Airflow had to orchestrate work in sibling Docker containers while running
> on a Linux host with SELinux enabled. The DAG logic itself was retained; the
> issue was resolved at the runtime layer by providing Docker socket access,
> the required group permissions, and SELinux-compatible Compose settings.
> This demonstrated that workflow reproducibility depends not only on DAG code
> but also on container permissions and host security context.

---

## Challenge 5 - Balancing Retrieval Quality and Serving Performance

### Problem

The deployed retrieval pipeline uses PCA64 and KMeans-50 to route a query to
three nearby clusters.

The original implementation also ranked candidate articles directly in the
PCA64 space.

A deterministic retrieval-consistency diagnostic showed that dimensionality
reduction was useful for routing but discarded information that was valuable
for the final ranking.

### Evaluation

Reference:
- exhaustive cosine retrieval in the original 384-D embedding space

Diagnostic setup:
- 100 deterministic pseudo-queries
- top-K = 10
- self-match excluded
- actual three-cluster production routing

Results:

PCA64 candidate ranking:
- Recall@10 = 0.493

Original 384-D candidate reranking:
- Recall@10 = 0.852

Average routed candidate set:
- 6.60% of the complete corpus
- approximately 3,821 of 57,896 articles

### Solution

The architecture was kept unchanged at the routing level:

query
-> 384-D embedding
-> PCA64
-> KMeans-50
-> three nearest clusters

Only the final candidate ranking uses the original normalized 384-D
SentenceTransformer vectors.

Because the embeddings are already normalized, cosine similarity is
implemented as a dot product.

### Performance Trade-Off

Final load test:
- 100 requests
- concurrency = 4
- 0 errors
- throughput = 8.6 requests/second
- p50 latency = 0.416 s
- p95 latency = 0.930 s

The full-dimensional reranking improves agreement with exhaustive embedding
retrieval but has a measurable serving-cost trade-off.

### Lesson Learned

Dimensionality reduction can be valuable for candidate routing without being
the best representation for final ranking.

A practical retrieval pipeline can use:

- compressed representations for routing,
- richer representations for final ranking.

Retrieval quality and serving latency should be measured together rather than
optimized independently.

### Important Interpretation

Recall@10 = 0.852 means:

"Recall@10 relative to exhaustive 384-D cosine retrieval."

It does NOT mean:
- 85.2% human relevance accuracy,
- 85.2% classification accuracy,
- 85.2% ground-truth search accuracy.

### Report-ready version

> PCA64 was effective for KMeans candidate routing but lost information useful
> for final ranking. In a deterministic 100-query diagnostic, ranking directly
> in PCA64 achieved Recall@10 of 0.493 relative to exhaustive 384-D cosine
> retrieval. Keeping the same three-cluster routing but reranking candidates
> using the original 384-D embeddings increased Recall@10 to 0.852 while
> examining only 6.6% of the corpus on average. The improvement introduced a
> serving-cost trade-off, with the final system sustaining 8.6 requests/s at
> concurrency 4 and zero errors. This result is a retrieval-consistency
> diagnostic, not a human relevance benchmark.

---

# Recommended Final Report Selection

If space is limited, use these four primary challenges:

1. Efficient extraction from the large Wikipedia multistream source
2. DVC-based reproducibility for large data/model artifacts
3. MLflow artifact visibility and container path consistency
4. Airflow Docker orchestration under host security constraints

Then use the retrieval quality/performance trade-off under either:

- Results and Discussion,
- Challenges,
- or Future Work,

depending on available report space.

For a 5-10 page report, avoid giving all five challenges full-length treatment.

---

# Concise Challenges Section for the Final Report

The following version is intended to fit directly into the final report.

## Challenges and Lessons Learned

**Large-scale Wikipedia processing.**
The approximately 26 GB Wikipedia source made repeated full-dump processing
impractical. Wikipedia category metadata and multistream byte offsets were
used to identify and extract the required science pages before Spark-based
cleaning and dataset construction. This demonstrated the value of reducing
data movement before optimizing downstream ML stages.

**Artifact reproducibility.**
The project contains large datasets, embeddings, model assets, and training
outputs that are unsuitable for Git. DVC with a Google Drive remote, together
with `dvc.yaml` and `dvc.lock`, was used to version generated artifacts and
reproduce the validation, embedding, and training stages. The public raw
Wikipedia dump is reacquired through a documented script rather than
duplicated in DVC.

**MLflow artifact management.**
Early MLflow runs could contain metrics while model artifacts were not
correctly visible across container boundaries. Standardizing the MLflow
server/client version and artifact-serving configuration established a
consistent contract for model, PCA, and cluster-assignment artifacts. The
lesson was that experiment lineage requires reproducible artifacts in addition
to metrics.

**Airflow container orchestration.**
The ML Airflow DAG needed to control sibling Docker services on a Linux host
with SELinux enforcement. Docker socket access, appropriate group permissions,
and SELinux-compatible runtime settings were required without changing the
logical two-DAG architecture. This showed that host security and container
permissions are part of reproducible workflow orchestration.

**Retrieval quality versus latency.**
PCA64 is retained for efficient KMeans routing, while final candidates are
reranked in the original 384-D embedding space. A deterministic diagnostic
increased Recall@10 relative to exhaustive 384-D retrieval from 0.493 to
0.852, at the cost of additional serving latency. The result illustrates the
need to evaluate retrieval quality and serving performance together.
