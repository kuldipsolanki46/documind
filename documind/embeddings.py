"""Two clearly labelled embedding backends; no external service in either."""
import hashlib
import re
import numpy as np

def tokens(text):
    return re.findall(r"\b\w+\b", text.lower())

class HashEmbedder:
    """Offline lexical baseline, NOT a trained semantic embedding model."""
    name = "hash-v1-384"
    def __call__(self, texts):
        rows = np.zeros((len(texts), 384), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in tokens(text):
                j = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "little") % 384
                rows[i, j] += 1
            if not rows[i].any():
                rows[i, 0] = 1
        return rows

class SemanticEmbedder:
    name = "all-MiniLM-L6-v2"
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    def __call__(self, texts):
        return self.model.encode(texts, batch_size=16, show_progress_bar=False)

def get_embedder(mode):
    if mode == "hash":
        return HashEmbedder()
    if mode == "semantic":
        return SemanticEmbedder()
    raise ValueError("DOCUMIND_EMBEDDING must be hash or semantic")
