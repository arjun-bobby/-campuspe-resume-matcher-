"""Sentence-embedding helper (free, local model: all-MiniLM-L6-v2, 384-d).

Resumes are longer than the model's 256-token window, so each document is split
into ~180-word chunks; we keep every chunk vector (for best-chunk similarity)
and their normalised mean (for whole-document similarity).
"""
import hashlib
import os

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy
        try:
            # Use the local cache first: avoids a network round-trip (and HF Hub rate limits)
            # on every process start once the model has been downloaded.
            _model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)
        except Exception:
            _model = SentenceTransformer(MODEL_NAME, device="cpu")  # first run: download (~90 MB)
    return _model


def chunk_words(text: str, size: int = 180, overlap: int = 30):
    words = text.split()
    if not words:
        return [""]
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), step)]


def _normalise(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, 1e-9, None)


def embed_document(text: str):
    """Return (mean_vector[384], chunk_matrix[n_chunks, 384]), both L2-normalised."""
    chunks = chunk_words(text)
    vecs = get_model().encode(chunks, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
    return _normalise(vecs.mean(axis=0)), vecs


class EmbeddingCache:
    """Disk cache {sha1(text): (mean, chunks)} so training re-runs don't re-embed."""

    def __init__(self, path: str):
        self.path = path
        self.store = {}
        if os.path.exists(path):
            data = np.load(path, allow_pickle=True)
            self.store = data["store"].item()

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def get(self, text: str):
        k = self.key(text)
        if k not in self.store:
            self.store[k] = embed_document(text)
        return self.store[k]

    def save(self):
        np.savez_compressed(self.path, store=np.array(self.store, dtype=object))
