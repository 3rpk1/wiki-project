"""
Science Explore -- Semantic Search API

Endpoints:
    GET  /                  -> Web UI
    GET  /health            -> Health check
    POST /search            -> Semantic search (JSON: {"query": "...", "top_k": 10})
    GET  /metrics           -> Prometheus metrics

Usage:
    python src/api/main.py
"""

import os
import time
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string
from sentence_transformers import SentenceTransformer
from joblib import load
from sklearn.metrics.pairwise import cosine_similarity
from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

# -- Config ------------------------------------------------------
EMBEDDINGS_PATH = os.getenv("EMBEDDINGS_PATH", "/data/embeddings/corpus_embeddings.npy")
METADATA_PATH = os.getenv("METADATA_PATH", "/data/embeddings/metadata.parquet")
KMEANS_MODEL_PATH = os.getenv("KMEANS_MODEL_PATH", "/models/kmeans/production/best_kmeans.joblib")
PCA_MODEL_PATH = os.getenv("PCA_MODEL_PATH", "/models/kmeans/production/best_pca.joblib")
SENTENCE_MODEL_PATH = os.getenv("SENTENCE_MODEL_PATH", "/models/all-MiniLM-L6-v2")
SENTENCE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PORT = int(os.getenv("PORT", "5001"))

# -- Prometheus metrics ------------------------------------------
REQUEST_COUNT = Counter(
    "search_requests_total",
    "Total search requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "search_request_duration_seconds",
    "Search request latency in seconds",
    ["endpoint"],
)
QUERY_RESULTS = Histogram(
    "search_results_count",
    "Number of results returned per query",
    buckets=[0, 1, 3, 5, 10, 15, 20],
)

# -- App ---------------------------------------------------------
app = Flask(__name__)


def load_resources():
    """Load model, embeddings, and metadata at startup."""
    print("Loading resources...")

    # Sentence transformer
    model_path = SENTENCE_MODEL_PATH if os.path.isdir(SENTENCE_MODEL_PATH) else SENTENCE_MODEL_NAME
    print(f"  SentenceTransformer: {model_path}")
    embedder = SentenceTransformer(model_path)

    # PCA model (optional)
    pca = None
    if os.path.isfile(PCA_MODEL_PATH):
        print(f"  PCA model: {PCA_MODEL_PATH}")
        pca = load(PCA_MODEL_PATH)
        print(f"  PCA: {pca.n_components_} -> {pca.n_components} components")
    else:
        print("  PCA model: not found, using raw embeddings")

    # K-Means model
    print(f"  KMeans model: {KMEANS_MODEL_PATH}")
    kmeans = load(KMEANS_MODEL_PATH)

    # Embeddings + metadata
    print(f"  Embeddings: {EMBEDDINGS_PATH}")
    embeddings = np.load(EMBEDDINGS_PATH)
    metadata = pd.read_parquet(METADATA_PATH)

    # Apply PCA to corpus embeddings if PCA model exists
    if pca is not None:
        print(f"  Transforming corpus embeddings with PCA ({embeddings.shape[1]} -> {pca.n_components})...")
        embeddings = pca.transform(embeddings)

    print(f"  Ready: {len(metadata)} articles, {kmeans.n_clusters} clusters, dim={embeddings.shape[1]}")

    # also load plain kmeans for comparison endpoint
    plain_kmeans_path = "/models/kmeans/KMeans-k50.joblib"
    plain_kmeans = None
    if os.path.isfile(plain_kmeans_path):
        plain_kmeans = load(plain_kmeans_path)
        print("  Plain KMeans loaded for /compare endpoint")

    return embedder, pca, kmeans, plain_kmeans, embeddings, metadata


# Load once at startup
embedder, pca_model, kmeans, plain_kmeans, corpus_embeddings, metadata = load_resources()
# also keep raw embeddings for plain model comparison
raw_embeddings = np.load(os.getenv("EMBEDDINGS_PATH", "/data/embeddings/corpus_embeddings.npy"))


# -- HTML Template -----------------------------------------------
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Science Explore</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #0f172a;
            color: #e2e8f0;
            min-height: 100vh;
        }
        .container { max-width: 800px; margin: 0 auto; padding: 2rem 1rem; }
        h1 {
            font-size: 2rem;
            text-align: center;
            margin-bottom: 0.5rem;
            background: linear-gradient(135deg, #60a5fa, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .subtitle {
            text-align: center;
            color: #94a3b8;
            margin-bottom: 2rem;
            font-size: 0.95rem;
        }
        .search-box {
            display: flex;
            gap: 0.5rem;
            margin-bottom: 2rem;
        }
        input[type="text"] {
            flex: 1;
            padding: 0.85rem 1rem;
            border: 1px solid #334155;
            border-radius: 8px;
            background: #1e293b;
            color: #e2e8f0;
            font-size: 1rem;
            outline: none;
            transition: border-color 0.2s;
        }
        input:focus { border-color: #60a5fa; }
        button {
            padding: 0.85rem 1.5rem;
            border: none;
            border-radius: 8px;
            background: #3b82f6;
            color: white;
            font-size: 1rem;
            cursor: pointer;
            transition: background 0.2s;
        }
        button:hover { background: #2563eb; }
        button:disabled { background: #475569; cursor: wait; }
        .meta {
            display: flex;
            gap: 1.5rem;
            margin-bottom: 1.5rem;
            font-size: 0.85rem;
            color: #94a3b8;
        }
        .meta span { background: #1e293b; padding: 0.3rem 0.7rem; border-radius: 6px; }
        .result {
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 1.25rem;
            margin-bottom: 1rem;
            transition: border-color 0.2s;
        }
        .result:hover { border-color: #60a5fa; }
        .result-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.5rem;
        }
        .result-title {
            font-size: 1.1rem;
            font-weight: 600;
            color: #60a5fa;
        }
        .result-score {
            font-size: 0.8rem;
            background: #3730a3;
            padding: 0.2rem 0.6rem;
            border-radius: 20px;
            color: #c7d2fe;
        }
        .result-summary {
            color: #cbd5e1;
            font-size: 0.92rem;
            line-height: 1.6;
        }
        .stats {
            text-align: center;
            padding: 1rem;
            color: #64748b;
            font-size: 0.8rem;
        }
        #loading { display: none; text-align: center; padding: 2rem; color: #94a3b8; }
        #no-results { display: none; text-align: center; padding: 2rem; color: #94a3b8; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Science Explore</h1>
        <p class="subtitle">Semantic search across 57,896 Wikipedia science articles</p>

        <div class="search-box">
            <input type="text" id="query" placeholder="e.g. how does quantum entanglement work?"
                   onkeydown="if(event.key==='Enter') search()">
            <button id="searchBtn" onclick="search()">Search</button>
        </div>

        <div id="meta" class="meta" style="display:none"></div>
        <div id="loading">Searching...</div>
        <div id="no-results">No results found.</div>
        <div id="results"></div>
        <div class="stats">
            {{ articles }} articles &middot; {{ clusters }} clusters &middot; {{ dim }}d embeddings
            &middot; PCA {{ 'enabled' if pca else 'disabled' }}
        </div>
    </div>

    <script>
        async function search() {
            const query = document.getElementById('query').value.trim();
            if (!query) return;

            const btn = document.getElementById('searchBtn');
            const loading = document.getElementById('loading');
            const resultsDiv = document.getElementById('results');
            const metaDiv = document.getElementById('meta');
            const noResults = document.getElementById('no-results');

            btn.disabled = true;
            loading.style.display = 'block';
            resultsDiv.innerHTML = '';
            metaDiv.style.display = 'none';
            noResults.style.display = 'none';

            try {
                const res = await fetch('/search', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({query, top_k: 10})
                });
                const data = await res.json();

                if (data.results && data.results.length > 0) {
                    metaDiv.innerHTML =
                        '<span>Clusters: ' + data.clusters_searched.join(', ') + '</span>' +
                        '<span>' + data.cluster_size + ' articles searched</span>' +
                        '<span>' + data.latency_ms + ' ms</span>';
                    metaDiv.style.display = 'flex';

                    resultsDiv.innerHTML = data.results.map(function(r, i) {
                        return '<div class="result">' +
                            '<div class="result-header">' +
                                '<span class="result-title">' + (i+1) + '. ' + r.title + '</span>' +
                                '<span class="result-score">' + (r.score * 100).toFixed(1) + '%</span>' +
                            '</div>' +
                            '<p class="result-summary">' + r.summary + '</p>' +
                        '</div>';
                    }).join('');
                } else {
                    noResults.style.display = 'block';
                }
            } catch(e) {
                resultsDiv.innerHTML = '<p style="color:#f87171">Error: ' + e.message + '</p>';
            }

            btn.disabled = false;
            loading.style.display = 'none';
        }
    </script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def home():
    REQUEST_COUNT.labels("GET", "/", 200).inc()
    return render_template_string(
        HTML_TEMPLATE,
        articles=len(metadata),
        clusters=int(kmeans.n_clusters),
        dim=corpus_embeddings.shape[1],
        pca=pca_model is not None,
    )


@app.route("/health", methods=["GET"])
def health():
    REQUEST_COUNT.labels("GET", "/health", 200).inc()
    return jsonify({
        "status": "healthy",
        "service": "Science Explore Semantic Search",
        "articles": len(metadata),
        "clusters": int(kmeans.n_clusters),
        "embedding_dim": corpus_embeddings.shape[1],
        "pca_enabled": pca_model is not None,
    })


@app.route("/search", methods=["POST"])
def search():
    start = time.time()

    data = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    top_k = min(int(data.get("top_k", 10)), 50)

    if not query:
        REQUEST_COUNT.labels("POST", "/search", 400).inc()
        return jsonify({"error": "query is required"}), 400

    # Step 1: Embed the query
    query_vec = embedder.encode([query], normalize_embeddings=True)

    # Step 2: Apply PCA if enabled
    if pca_model is not None:
        query_vec = pca_model.transform(query_vec)

    # Step 3: Find top-N nearest clusters by distance to centroids
    n_search_clusters = min(3, kmeans.n_clusters)
    distances = kmeans.transform(query_vec)[0]  # distance to each centroid
    nearest_clusters = np.argsort(distances)[:n_search_clusters]
    primary_cluster = int(nearest_clusters[0])

    # Step 4: Gather articles from all nearest clusters
    cluster_mask = np.isin(kmeans.labels_, nearest_clusters)
    cluster_indices = np.where(cluster_mask)[0]
    cluster_embeddings = corpus_embeddings[cluster_indices]

    # Step 5: Cosine similarity across all candidate articles
    similarities = cosine_similarity(query_vec, cluster_embeddings)[0]

    # Step 6: Rank and return top_k
    top_local = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_local:
        global_idx = int(cluster_indices[idx])
        row = metadata.iloc[global_idx]
        results.append({
            "title": row["title"],
            "summary": row["summary"][:500],
            "page_id": str(row["page_id"]),
            "cluster": int(kmeans.labels_[global_idx]),
            "score": round(float(similarities[idx]), 4),
        })

    elapsed = time.time() - start

    # Prometheus
    REQUEST_COUNT.labels("POST", "/search", 200).inc()
    REQUEST_LATENCY.labels("/search").observe(elapsed)
    QUERY_RESULTS.observe(len(results))

    return jsonify({
        "query": query,
        "cluster": primary_cluster,
        "clusters_searched": [int(c) for c in nearest_clusters],
        "cluster_size": int(cluster_mask.sum()),
        "results": results,
        "latency_ms": round(elapsed * 1000, 1),
    })


@app.route("/compare", methods=["POST"])
def compare():
    """Run same query through both PCA+KMeans and plain KMeans, return side by side."""
    data = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    top_k = min(int(data.get("top_k", 5)), 20)

    if not query:
        return jsonify({"error": "query is required"}), 400

    query_vec = embedder.encode([query], normalize_embeddings=True)

    def search_with_model(model, embeddings, query_v, use_pca=False):
        qv = query_v.copy()
        if use_pca and pca_model is not None:
            qv = pca_model.transform(qv)

        dists = model.transform(qv)[0]
        top_clusters = np.argsort(dists)[:3]
        mask = np.isin(model.labels_, top_clusters)
        idxs = np.where(mask)[0]
        sims = cosine_similarity(qv, embeddings[idxs])[0]
        top_local = np.argsort(sims)[::-1][:top_k]

        results = []
        for j in top_local:
            gi = int(idxs[j])
            row = metadata.iloc[gi]
            results.append({
                "title": row["title"],
                "score": round(float(sims[j]), 4),
            })
        return results

    response = {"query": query}

    # PCA + KMeans (best model)
    start = time.time()
    response["pca_kmeans"] = {
        "model": "PCA(64) + KMeans(k=50)",
        "results": search_with_model(kmeans, corpus_embeddings, query_vec, use_pca=True),
        "latency_ms": round((time.time() - start) * 1000, 1),
    }

    # plain KMeans
    if plain_kmeans is not None:
        start = time.time()
        response["plain_kmeans"] = {
            "model": "KMeans(k=50)",
            "results": search_with_model(plain_kmeans, raw_embeddings, query_vec, use_pca=False),
            "latency_ms": round((time.time() - start) * 1000, 1),
        }
    else:
        response["plain_kmeans"] = {"error": "plain KMeans model not available"}

    return jsonify(response)


@app.route("/metrics", methods=["GET"])
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


if __name__ == "__main__":
    print(f"Starting Science Explore API on port {PORT}...")
    app.run(host="0.0.0.0", port=PORT, debug=False)
