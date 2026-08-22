"""
Generate embeddings using paraphrase-MiniLM-L6-v2 for model comparison.

Usage:
    python src/models/generate_embeddings_paraphrase.py
"""

import os
import time
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"
LOCAL_MODEL_PATH = "/models/paraphrase-MiniLM-L6-v2"
INPUT_DIR = "/data/processed/wiki/title_summary"
OUTPUT_DIR = "/data/embeddings_paraphrase"
BATCH_SIZE = 256


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading dataset...")
    df = pd.read_parquet(INPUT_DIR)
    df = df.dropna(subset=["summary"])
    df = df[df["summary"].str.strip().astype(bool)].reset_index(drop=True)
    print(f"  {len(df)} articles after cleanup")

    model_path = LOCAL_MODEL_PATH if os.path.isdir(LOCAL_MODEL_PATH) else MODEL_NAME
    print(f"Loading model: {model_path}")
    model = SentenceTransformer(model_path)
    print(f"  Embedding dim: {model.get_sentence_embedding_dimension()}")

    # save model locally if downloaded from hub
    if not os.path.isdir(LOCAL_MODEL_PATH):
        model.save(LOCAL_MODEL_PATH)
        print(f"  Saved model to {LOCAL_MODEL_PATH}")

    print(f"Encoding {len(df)} summaries...")
    start = time.time()
    embeddings = model.encode(
        df["summary"].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    elapsed = time.time() - start
    print(f"  Done in {elapsed:.1f}s ({len(df) / elapsed:.0f} articles/sec)")

    emb_path = os.path.join(OUTPUT_DIR, "corpus_embeddings.npy")
    meta_path = os.path.join(OUTPUT_DIR, "metadata.parquet")
    np.save(emb_path, embeddings)
    df[["pair_id", "page_id", "title", "summary"]].to_parquet(meta_path, index=False)

    print(f"  Saved: {emb_path} shape={embeddings.shape}")
    print(f"  Saved: {meta_path} rows={len(df)}")


if __name__ == "__main__":
    main()
