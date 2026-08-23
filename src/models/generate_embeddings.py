"""
Generate dense embeddings for all science article summaries.

Usage:
    python src/models/generate_embeddings.py
"""

import logging
import os
import time
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

LOCAL_MODEL_PATH = "/models/all-MiniLM-L6-v2"
INPUT_DIR = "/data/processed/wiki/title_summary"
OUTPUT_DIR = "/data/embeddings"
BATCH_SIZE = 256


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    log.info("Loading processed dataset from %s", INPUT_DIR)
    df = pd.read_parquet(INPUT_DIR)
    log.info("Loaded %d articles, columns: %s", len(df), list(df.columns))

    df = df.dropna(subset=["summary"])
    df = df[df["summary"].str.strip().astype(bool)].reset_index(drop=True)
    log.info("After cleanup: %d articles", len(df))

    if not os.path.isdir(LOCAL_MODEL_PATH):
        raise FileNotFoundError(
            f"Local embedding model not found: {LOCAL_MODEL_PATH}. "
            "Restore the DVC-tracked model before generating embeddings."
        )

    log.info("Loading SentenceTransformer: %s", LOCAL_MODEL_PATH)
    model = SentenceTransformer(
        LOCAL_MODEL_PATH,
        local_files_only=True,
    )
    log.info("Embedding dimension: %d", model.get_sentence_embedding_dimension())

    summaries = df["summary"].tolist()
    log.info("Encoding %d summaries (batch_size=%d)...", len(summaries), BATCH_SIZE)

    start = time.time()
    embeddings = model.encode(
        summaries,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    elapsed = time.time() - start
    log.info(
        "Encoding done in %.1fs (%.0f articles/sec)", elapsed, len(summaries) / elapsed
    )

    emb_path = os.path.join(OUTPUT_DIR, "corpus_embeddings.npy")
    meta_path = os.path.join(OUTPUT_DIR, "metadata.parquet")
    np.save(emb_path, embeddings)
    df[["pair_id", "page_id", "title", "summary"]].to_parquet(meta_path, index=False)

    log.info("Saved embeddings: %s shape=%s", emb_path, embeddings.shape)
    log.info("Saved metadata: %s rows=%d", meta_path, len(df))


if __name__ == "__main__":
    main()
