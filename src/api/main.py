"""
Science Explore -- Semantic Search API

Endpoints:
    GET  /                  -> Web UI
    GET  /health            -> Health check
    POST /search            -> Semantic search
    POST /compare           -> Model comparison
    GET  /metrics           -> Prometheus metrics
"""

import json
import logging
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

# -- Logging -----------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("science-explore")

# -- Config ------------------------------------------------------
EMBEDDINGS_PATH = os.getenv("EMBEDDINGS_PATH", "/data/embeddings/corpus_embeddings.npy")
METADATA_PATH = os.getenv("METADATA_PATH", "/data/embeddings/metadata.parquet")
KMEANS_MODEL_PATH = os.getenv("KMEANS_MODEL_PATH", "/models/kmeans/production/best_kmeans.joblib")
PCA_MODEL_PATH = os.getenv("PCA_MODEL_PATH", "/models/kmeans/production/best_pca.joblib")
SENTENCE_MODEL_PATH = os.getenv("SENTENCE_MODEL_PATH", "/models/all-MiniLM-L6-v2")
SENTENCE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_INFO_PATH = "/models/kmeans/production/model_info.json"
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
    log.info("Loading resources...")

    model_path = SENTENCE_MODEL_PATH if os.path.isdir(SENTENCE_MODEL_PATH) else SENTENCE_MODEL_NAME
    log.info("SentenceTransformer: %s", model_path)
    embedder = SentenceTransformer(model_path)

    pca = None
    if os.path.isfile(PCA_MODEL_PATH):
        pca = load(PCA_MODEL_PATH)
        log.info("PCA model loaded: %d -> %d dims", pca.n_components_, pca.n_components)
    else:
        log.warning("PCA model not found at %s, using raw embeddings", PCA_MODEL_PATH)

    log.info("KMeans model: %s", KMEANS_MODEL_PATH)
    kmeans = load(KMEANS_MODEL_PATH)

    embeddings = np.load(EMBEDDINGS_PATH)
    metadata = pd.read_parquet(METADATA_PATH)

    if pca is not None:
        log.info("Applying PCA to corpus embeddings (%d -> %d)", embeddings.shape[1], pca.n_components)
        embeddings = pca.transform(embeddings)

    # load model info if available
    model_info = {}
    if os.path.isfile(MODEL_INFO_PATH):
        with open(MODEL_INFO_PATH) as f:
            model_info = json.load(f)

    plain_kmeans_path = "/models/kmeans/KMeans-k50.joblib"
    plain_kmeans = None
    if os.path.isfile(plain_kmeans_path):
        plain_kmeans = load(plain_kmeans_path)
        log.info("Plain KMeans loaded for /compare")

    log.info("Ready: %d articles, %d clusters, dim=%d", len(metadata), kmeans.n_clusters, embeddings.shape[1])
    return embedder, pca, kmeans, plain_kmeans, embeddings, metadata, model_info


embedder, pca_model, kmeans, plain_kmeans, corpus_embeddings, metadata, model_info = load_resources()
raw_embeddings = np.load(os.getenv("EMBEDDINGS_PATH", "/data/embeddings/corpus_embeddings.npy"))


# -- HTML --------------------------------------------------------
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
        .container { max-width: 900px; margin: 0 auto; padding: 2rem 1rem; }
        h1 {
            font-size: 2rem;
            text-align: center;
            margin-bottom: 0.3rem;
            background: linear-gradient(135deg, #60a5fa, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .subtitle { text-align: center; color: #94a3b8; margin-bottom: 1.5rem; font-size: 0.9rem; }
        .tabs {
            display: flex;
            gap: 0;
            margin-bottom: 1.5rem;
            border-bottom: 1px solid #334155;
        }
        .tab {
            padding: 0.7rem 1.5rem;
            cursor: pointer;
            color: #94a3b8;
            border-bottom: 2px solid transparent;
            transition: all 0.2s;
            font-size: 0.95rem;
            background: none;
            border-top: none; border-left: none; border-right: none;
        }
        .tab.active { color: #60a5fa; border-bottom-color: #60a5fa; }
        .tab:hover { color: #e2e8f0; }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
        .search-box { display: flex; gap: 0.5rem; margin-bottom: 1.5rem; }
        input[type="text"] {
            flex: 1; padding: 0.8rem 1rem;
            border: 1px solid #334155; border-radius: 8px;
            background: #1e293b; color: #e2e8f0; font-size: 1rem;
            outline: none; transition: border-color 0.2s;
        }
        input:focus { border-color: #60a5fa; }
        .btn {
            padding: 0.8rem 1.5rem; border: none; border-radius: 8px;
            background: #3b82f6; color: white; font-size: 1rem;
            cursor: pointer; transition: background 0.2s;
        }
        .btn:hover { background: #2563eb; }
        .btn:disabled { background: #475569; cursor: wait; }
        .btn-outline {
            background: transparent; border: 1px solid #3b82f6;
            color: #60a5fa;
        }
        .btn-outline:hover { background: #1e3a5f; }
        .meta {
            display: flex; gap: 1rem; margin-bottom: 1rem;
            font-size: 0.82rem; color: #94a3b8; flex-wrap: wrap;
        }
        .meta span { background: #1e293b; padding: 0.25rem 0.6rem; border-radius: 6px; }
        .result {
            background: #1e293b; border: 1px solid #334155;
            border-radius: 10px; padding: 1.1rem; margin-bottom: 0.8rem;
            transition: border-color 0.2s;
        }
        .result:hover { border-color: #60a5fa; }
        .result-header {
            display: flex; justify-content: space-between;
            align-items: center; margin-bottom: 0.4rem;
        }
        .result-title { font-size: 1.05rem; font-weight: 600; color: #60a5fa; }
        .result-score {
            font-size: 0.78rem; padding: 0.2rem 0.5rem;
            border-radius: 20px; color: #c7d2fe;
        }
        .score-high { background: #166534; color: #bbf7d0; }
        .score-mid { background: #3730a3; color: #c7d2fe; }
        .score-low { background: #7f1d1d; color: #fecaca; }
        .result-summary { color: #cbd5e1; font-size: 0.88rem; line-height: 1.5; }
        .compare-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
        .compare-col h3 {
            font-size: 0.9rem; color: #a78bfa; margin-bottom: 0.8rem;
            padding-bottom: 0.4rem; border-bottom: 1px solid #334155;
        }
        .compare-col .result { padding: 0.8rem; }
        .model-info {
            background: #1e293b; border-radius: 10px; padding: 1rem;
            margin-bottom: 1.5rem; font-size: 0.85rem;
        }
        .model-info h3 { color: #a78bfa; margin-bottom: 0.5rem; font-size: 0.9rem; }
        .model-info-grid {
            display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.5rem;
        }
        .info-item { color: #94a3b8; }
        .info-item strong { color: #e2e8f0; }
        .footer {
            text-align: center; padding: 1.5rem; color: #475569;
            font-size: 0.75rem; border-top: 1px solid #1e293b; margin-top: 2rem;
        }
        #loading, #loading2 { display: none; text-align: center; padding: 1.5rem; color: #94a3b8; }
        @media (max-width: 640px) { .compare-grid { grid-template-columns: 1fr; } }
    </style>
</head>
<body>
    <div class="container">
        <h1>Science Explore</h1>
        <p class="subtitle">Semantic search across {{ articles }} Wikipedia science articles</p>

        <div class="model-info">
            <h3>Active Model</h3>
            <div class="model-info-grid">
                <div class="info-item">Algorithm: <strong>{{ algo }}</strong></div>
                <div class="info-item">Clusters: <strong>{{ clusters }}</strong></div>
                <div class="info-item">Dimensions: <strong>{{ dim }}d</strong></div>
                <div class="info-item">PCA: <strong>{{ 'enabled' if pca else 'disabled' }}</strong></div>
                <div class="info-item">Embedding: <strong>{{ emb_model }}</strong></div>
                <div class="info-item">Silhouette: <strong>{{ silhouette }}</strong></div>
            </div>
        </div>

        <div class="tabs">
            <button class="tab active" onclick="switchTab('search')">Search</button>
            <button class="tab" onclick="switchTab('compare')">Compare Models</button>
        </div>

        <!-- Search Tab -->
        <div id="tab-search" class="tab-content active">
            <div class="search-box">
                <input type="text" id="query" placeholder="e.g. how does quantum entanglement work?"
                       onkeydown="if(event.key==='Enter') doSearch()">
                <button class="btn" id="searchBtn" onclick="doSearch()">Search</button>
            </div>
            <div id="meta" class="meta" style="display:none"></div>
            <div id="loading">Searching...</div>
            <div id="results"></div>
        </div>

        <!-- Compare Tab -->
        <div id="tab-compare" class="tab-content">
            <div class="search-box">
                <input type="text" id="cmpQuery" placeholder="Enter query to compare models..."
                       onkeydown="if(event.key==='Enter') doCompare()">
                <button class="btn btn-outline" id="cmpBtn" onclick="doCompare()">Compare</button>
            </div>
            <div id="loading2">Comparing...</div>
            <div id="compareResults"></div>
        </div>

        <div class="footer">
            Science Explore &middot; Team 20 &middot; DA5402W MLOps Project
            &middot; {{ articles }} articles &middot; {{ clusters }} clusters
        </div>
    </div>

    <script>
        function switchTab(name) {
            document.querySelectorAll('.tab').forEach(function(t) { t.classList.remove('active'); });
            document.querySelectorAll('.tab-content').forEach(function(t) { t.classList.remove('active'); });
            document.getElementById('tab-' + name).classList.add('active');
            // activate the correct tab button
            var tabs = document.querySelectorAll('.tab');
            for (var i = 0; i < tabs.length; i++) {
                if ((name === 'search' && i === 0) || (name === 'compare' && i === 1)) {
                    tabs[i].classList.add('active');
                }
            }
        }

        function scoreClass(s) {
            if (s >= 0.65) return 'score-high';
            if (s >= 0.45) return 'score-mid';
            return 'score-low';
        }

        function renderResult(r, i) {
            return '<div class="result">' +
                '<div class="result-header">' +
                    '<span class="result-title">' + (i+1) + '. ' + r.title + '</span>' +
                    '<span class="result-score ' + scoreClass(r.score) + '">' +
                        (r.score * 100).toFixed(1) + '%</span>' +
                '</div>' +
                (r.summary ? '<p class="result-summary">' + r.summary + '</p>' : '') +
            '</div>';
        }

        async function doSearch() {
            var query = document.getElementById('query').value.trim();
            if (!query) return;
            var btn = document.getElementById('searchBtn');
            var loading = document.getElementById('loading');
            var resultsDiv = document.getElementById('results');
            var metaDiv = document.getElementById('meta');

            btn.disabled = true;
            loading.style.display = 'block';
            resultsDiv.innerHTML = '';
            metaDiv.style.display = 'none';

            try {
                var res = await fetch('/search', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({query: query, top_k: 10})
                });
                var data = await res.json();

                if (data.results && data.results.length > 0) {
                    metaDiv.innerHTML =
                        '<span>Clusters: ' + data.clusters_searched.join(', ') + '</span>' +
                        '<span>' + data.cluster_size + ' articles searched</span>' +
                        '<span>' + data.latency_ms + ' ms</span>';
                    metaDiv.style.display = 'flex';
                    resultsDiv.innerHTML = data.results.map(function(r, i) {
                        return renderResult(r, i);
                    }).join('');
                } else {
                    resultsDiv.innerHTML = '<p style="text-align:center;color:#94a3b8;padding:2rem">No results found.</p>';
                }
            } catch(e) {
                resultsDiv.innerHTML = '<p style="color:#f87171">Error: ' + e.message + '</p>';
            }
            btn.disabled = false;
            loading.style.display = 'none';
        }

        async function doCompare() {
            var query = document.getElementById('cmpQuery').value.trim();
            if (!query) return;
            var btn = document.getElementById('cmpBtn');
            var loading = document.getElementById('loading2');
            var resultsDiv = document.getElementById('compareResults');

            btn.disabled = true;
            loading.style.display = 'block';
            resultsDiv.innerHTML = '';

            try {
                var res = await fetch('/compare', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({query: query, top_k: 5})
                });
                var data = await res.json();

                var html = '<div class="compare-grid">';

                // PCA model column
                html += '<div class="compare-col">';
                html += '<h3>' + data.pca_kmeans.model + ' (' + data.pca_kmeans.latency_ms + ' ms)</h3>';
                html += data.pca_kmeans.results.map(function(r, i) { return renderResult(r, i); }).join('');
                html += '</div>';

                // Plain model column
                html += '<div class="compare-col">';
                if (data.plain_kmeans.error) {
                    html += '<h3>Plain KMeans</h3><p style="color:#94a3b8">Not available</p>';
                } else {
                    html += '<h3>' + data.plain_kmeans.model + ' (' + data.plain_kmeans.latency_ms + ' ms)</h3>';
                    html += data.plain_kmeans.results.map(function(r, i) { return renderResult(r, i); }).join('');
                }
                html += '</div></div>';

                resultsDiv.innerHTML = html;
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
        algo=model_info.get("algorithm", "KMeans"),
        emb_model=model_info.get("embedding_model", "all-MiniLM-L6-v2"),
        silhouette=model_info.get("silhouette_score", "N/A"),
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
        "model_info": model_info,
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

    log.info("Search query: %s (top_k=%d)", query, top_k)

    query_raw = embedder.encode([query], normalize_embeddings=True)
    query_routing = query_raw

    if pca_model is not None:
        query_routing = pca_model.transform(query_routing)

    n_search_clusters = min(3, kmeans.n_clusters)
    distances = kmeans.transform(query_routing)[0]
    nearest_clusters = np.argsort(distances)[:n_search_clusters]
    primary_cluster = int(nearest_clusters[0])

    cluster_mask = np.isin(kmeans.labels_, nearest_clusters)
    cluster_indices = np.where(cluster_mask)[0]

    # PCA + KMeans is used only for candidate routing.
    # Final semantic ranking is performed in the original 384-D
    # SentenceTransformer embedding space.
    cluster_embeddings = raw_embeddings[cluster_indices]

    # Query and corpus embeddings are unit-normalized.
    # Therefore dot product is exactly cosine similarity and avoids
    # recomputing vector norms for every candidate on every request.
    similarities = cluster_embeddings @ query_raw[0]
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

    REQUEST_COUNT.labels("POST", "/search", 200).inc()
    REQUEST_LATENCY.labels("/search").observe(elapsed)
    QUERY_RESULTS.observe(len(results))

    log.info("Search completed: %d results in %.1fms", len(results), elapsed * 1000)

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
    """Run same query through both models, return side by side."""
    data = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    top_k = min(int(data.get("top_k", 5)), 20)

    if not query:
        return jsonify({"error": "query is required"}), 400

    log.info("Compare query: %s", query)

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

    start = time.time()
    response["pca_kmeans"] = {
        "model": "PCA(64) + KMeans(k=50)",
        "results": search_with_model(kmeans, corpus_embeddings, query_vec, use_pca=True),
        "latency_ms": round((time.time() - start) * 1000, 1),
    }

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
    log.info("Starting Science Explore API on port %d", PORT)
    app.run(host="0.0.0.0", port=PORT, debug=False)
