"""
Step 1: Generate dense embeddings for all science article summaries.

Usage:
    python src/models/generate_embeddings.py

Reads:  data/processed/wiki/title_summary/*.parquet
Writes: data/embeddings/corpus_embeddings.npy
        data/embeddings/metadata.parquet
"""

import os
import time
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# -- Config ------------------------------------------------------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_MODEL_PATH = "/models/all-MiniLM-L6-v2"   # mounted via docker-compose
INPUT_DIR = "/data/processed/wiki/title_summary"
OUTPUT_DIR = "/data/embeddings"
BATCH_SIZE = 256  # tune based on your GPU VRAM


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # -- Load data -----------------------------------------------
    print("Loading processed dataset...")
    df = pd.read_parquet(INPUT_DIR)
    print(f"  Loaded {len(df)} articles | Columns: {list(df.columns)}")

    # Drop any rows with empty summaries
    df = df.dropna(subset=["summary"])
    df = df[df["summary"].str.strip().astype(bool)].reset_index(drop=True)
    print(f"  After cleanup: {len(df)} articles")

    # -- Load model ----------------------------------------------
    model_path = LOCAL_MODEL_PATH if os.path.isdir(LOCAL_MODEL_PATH) else MODEL_NAME
    print(f"Loading SentenceTransformer from: {model_path}")
    model = SentenceTransformer(model_path)
    print(f"  Embedding dimension: {model.get_sentence_embedding_dimension()}")

    # -- Generate embeddings -------------------------------------
    summaries = df["summary"].tolist()
    print(f"Encoding {len(summaries)} summaries (batch_size={BATCH_SIZE})...")

    start = time.time()
    embeddings = model.encode(
        summaries,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,  # unit vectors -> cosine sim = dot product
    )
    elapsed = time.time() - start
    print(f"  Done in {elapsed:.1f}s ({len(summaries) / elapsed:.0f} articles/sec)")

    # -- Save outputs --------------------------------------------
    emb_path = os.path.join(OUTPUT_DIR, "corpus_embeddings.npy")
    meta_path = os.path.join(OUTPUT_DIR, "metadata.parquet")

    np.save(emb_path, embeddings)
    df[["pair_id", "page_id", "title", "summary"]].to_parquet(meta_path, index=False)

    print(f"  Saved embeddings:  {emb_path}  shape={embeddings.shape}")
    print(f"  Saved metadata:    {meta_path}  rows={len(df)}")


if __name__ == "__main__":
    main()
