"""
Generate embeddings using paraphrase-MiniLM-L6-v2 for model comparison.

Usage:
    python src/models/generate_embeddings_paraphrase.py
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

MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"
LOCAL_MODEL_PATH = "/models/paraphrase-MiniLM-L6-v2"
INPUT_DIR = "/data/processed/wiki/title_summary"
OUTPUT_DIR = "/data/embeddings_paraphrase"
BATCH_SIZE = 256


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    log.info("Loading dataset from %s", INPUT_DIR)
    df = pd.read_parquet(INPUT_DIR)
    df = df.dropna(subset=["summary"])
    df = df[df["summary"].str.strip().astype(bool)].reset_index(drop=True)
    log.info("%d articles after cleanup", len(df))

    model_path = LOCAL_MODEL_PATH if os.path.isdir(LOCAL_MODEL_PATH) else MODEL_NAME
    log.info("Loading model: %s", model_path)
    model = SentenceTransformer(model_path)
    log.info("Embedding dim: %d", model.get_sentence_embedding_dimension())

    if not os.path.isdir(LOCAL_MODEL_PATH):
        model.save(LOCAL_MODEL_PATH)
        log.info("Saved model to %s", LOCAL_MODEL_PATH)

    log.info("Encoding %d summaries...", len(df))
    start = time.time()
    embeddings = model.encode(
        df["summary"].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    elapsed = time.time() - start
    log.info("Done in %.1fs (%.0f articles/sec)", elapsed, len(df) / elapsed)

    emb_path = os.path.join(OUTPUT_DIR, "corpus_embeddings.npy")
    meta_path = os.path.join(OUTPUT_DIR, "metadata.parquet")
    np.save(emb_path, embeddings)
    df[["pair_id", "page_id", "title", "summary"]].to_parquet(meta_path, index=False)

    log.info("Saved: %s shape=%s", emb_path, embeddings.shape)
    log.info("Saved: %s rows=%d", meta_path, len(df))


if __name__ == "__main__":
    main()
