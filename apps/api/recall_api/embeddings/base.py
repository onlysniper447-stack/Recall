import math
from typing import Protocol


class EmbeddingError(Exception):
    """An embedding request failed or returned unusable vectors."""


class EmbeddingProvider(Protocol):
    name: str
    model_id: str
    dimension: int
    lexical_only: bool  # True means the vectors do not capture meaning (dev fallback only)

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def validate_vectors(vectors: list[list[float]], expected_count: int, dimension: int) -> list[list[float]]:
    if len(vectors) != expected_count:
        raise EmbeddingError(f"Expected {expected_count} vectors, got {len(vectors)}")
    for v in vectors:
        if len(v) != dimension:
            raise EmbeddingError(f"Vector dimension {len(v)} does not match configured {dimension}")
        if not all(math.isfinite(x) for x in v):
            raise EmbeddingError("Vector contains NaN or infinite values")
    return vectors
