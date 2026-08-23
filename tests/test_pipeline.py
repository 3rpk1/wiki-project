"""
Unit tests for Science Explore pipeline components.

Run:  pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity


# ── Test Data Fixtures ──────────────────────────────────────────

@pytest.fixture
def sample_embeddings():
    """Generate small synthetic embeddings for testing."""
    rng = np.random.RandomState(42)
    return rng.randn(100, 384).astype(np.float32)


@pytest.fixture
def sample_metadata():
    """Generate sample metadata matching embeddings."""
    return pd.DataFrame({
        "pair_id": [f"pair_{i}" for i in range(100)],
        "page_id": [str(i) for i in range(100)],
        "title": [f"Article {i}" for i in range(100)],
        "summary": [f"This is the summary of article {i} about science." for i in range(100)],
    })


@pytest.fixture
def trained_kmeans(sample_embeddings):
    """Train a small KMeans model for testing."""
    model = KMeans(n_clusters=5, random_state=42, n_init=3)
    model.fit(sample_embeddings)
    return model


# ── Embedding Tests ─────────────────────────────────────────────

class TestEmbeddings:

    def test_embedding_shape(self, sample_embeddings):
        assert sample_embeddings.shape == (100, 384)

    def test_embedding_dtype(self, sample_embeddings):
        assert sample_embeddings.dtype == np.float32

    def test_normalized_embeddings(self, sample_embeddings):
        """Normalized embeddings should have unit L2 norm."""
        norms = np.linalg.norm(sample_embeddings, axis=1)
        normalized = sample_embeddings / norms[:, np.newaxis]
        result_norms = np.linalg.norm(normalized, axis=1)
        np.testing.assert_allclose(result_norms, 1.0, atol=1e-6)


# ── KMeans Tests ────────────────────────────────────────────────

class TestKMeans:

    def test_cluster_count(self, trained_kmeans):
        assert trained_kmeans.n_clusters == 5

    def test_labels_shape(self, trained_kmeans, sample_embeddings):
        assert len(trained_kmeans.labels_) == len(sample_embeddings)

    def test_labels_range(self, trained_kmeans):
        labels = trained_kmeans.labels_
        assert labels.min() >= 0
        assert labels.max() < trained_kmeans.n_clusters

    def test_predict_shape(self, trained_kmeans, sample_embeddings):
        predictions = trained_kmeans.predict(sample_embeddings[:5])
        assert predictions.shape == (5,)

    def test_all_clusters_populated(self, trained_kmeans):
        """Every cluster should have at least one sample."""
        unique_labels = np.unique(trained_kmeans.labels_)
        assert len(unique_labels) == trained_kmeans.n_clusters

    def test_inertia_positive(self, trained_kmeans):
        assert trained_kmeans.inertia_ > 0


# ── PCA Tests ───────────────────────────────────────────────────

class TestPCA:

    def test_pca_dimensionality_reduction(self, sample_embeddings):
        pca = PCA(n_components=64, random_state=42)
        reduced = pca.fit_transform(sample_embeddings)
        assert reduced.shape == (100, 64)

    def test_pca_variance_retained(self, sample_embeddings):
        pca = PCA(n_components=64, random_state=42)
        pca.fit(sample_embeddings)
        variance = pca.explained_variance_ratio_.sum()
        assert 0.0 < variance <= 1.0

    def test_pca_transform_query(self, sample_embeddings):
        """PCA should transform a single query vector."""
        pca = PCA(n_components=64, random_state=42)
        pca.fit(sample_embeddings)
        query = sample_embeddings[:1]
        transformed = pca.transform(query)
        assert transformed.shape == (1, 64)


# ── Search Pipeline Tests ──────────────────────────────────────

class TestSearchPipeline:

    def test_cosine_similarity_shape(self, sample_embeddings):
        query = sample_embeddings[:1]
        sims = cosine_similarity(query, sample_embeddings)
        assert sims.shape == (1, 100)

    def test_cosine_self_similarity(self, sample_embeddings):
        """An article compared with itself should have highest similarity."""
        query = sample_embeddings[:1]
        normalized = sample_embeddings / np.linalg.norm(sample_embeddings, axis=1, keepdims=True)
        query_norm = query / np.linalg.norm(query)
        sims = cosine_similarity(query_norm, normalized)[0]
        assert np.argmax(sims) == 0

    def test_top_k_results(self, sample_embeddings, trained_kmeans):
        """Search pipeline should return correct number of results."""
        query = sample_embeddings[:1]
        cluster_id = trained_kmeans.predict(query)[0]
        cluster_mask = trained_kmeans.labels_ == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        cluster_embeddings = sample_embeddings[cluster_indices]

        sims = cosine_similarity(query, cluster_embeddings)[0]
        top_k = 5
        top_indices = np.argsort(sims)[::-1][:top_k]

        assert len(top_indices) == min(top_k, len(cluster_indices))

    def test_scores_sorted_descending(self, sample_embeddings, trained_kmeans):
        """Results should be sorted by similarity score (highest first)."""
        query = sample_embeddings[:1]
        cluster_id = trained_kmeans.predict(query)[0]
        cluster_mask = trained_kmeans.labels_ == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        cluster_embeddings = sample_embeddings[cluster_indices]

        sims = cosine_similarity(query, cluster_embeddings)[0]
        top_indices = np.argsort(sims)[::-1][:10]
        top_scores = sims[top_indices]

        for i in range(len(top_scores) - 1):
            assert top_scores[i] >= top_scores[i + 1]

    def test_pca_pipeline(self, sample_embeddings, trained_kmeans):
        """Full PCA + KMeans + search pipeline should work end to end."""
        pca = PCA(n_components=64, random_state=42)
        reduced = pca.fit_transform(sample_embeddings)

        kmeans_pca = KMeans(n_clusters=5, random_state=42, n_init=3)
        kmeans_pca.fit(reduced)

        query = sample_embeddings[:1]
        query_pca = pca.transform(query)
        cluster_id = kmeans_pca.predict(query_pca)[0]

        cluster_mask = kmeans_pca.labels_ == cluster_id
        cluster_indices = np.where(cluster_mask)[0]

        assert len(cluster_indices) > 0
        assert 0 <= cluster_id < 5


# ── Metadata Tests ──────────────────────────────────────────────

class TestMetadata:

    def test_required_columns(self, sample_metadata):
        required = {"pair_id", "page_id", "title", "summary"}
        assert required.issubset(set(sample_metadata.columns))

    def test_no_null_summaries(self, sample_metadata):
        assert sample_metadata["summary"].notna().all()

    def test_no_empty_titles(self, sample_metadata):
        assert (sample_metadata["title"].str.len() > 0).all()
