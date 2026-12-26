from functools import lru_cache

from ..config import get_settings


@lru_cache(maxsize=2)
def _model(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device="cpu")


def embed(texts: list[str], kind: str, name: str | None = None) -> list[list[float]]:
    name = name or get_settings().embedding_model
    if "e5" in name.lower():
        texts = [f"{kind}: {t}" for t in texts]
    return _model(name).encode(texts, normalize_embeddings=True).tolist()
