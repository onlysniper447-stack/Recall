import hashlib
import math

from recall_api.config import EMBEDDING_DIM
from recall_api.services.dedupe import normalize


class HashingEmbedder:
    """Signed character-trigram hashing. Deterministic, offline, and LEXICAL ONLY.

    It captures spelling overlap, not meaning. "Supabase" and "database platform" are unrelated
    to it. Use it for development and tests of the pipeline, never as semantic search.
    """

    name = "hashing"
    lexical_only = True

    def __init__(self, dimension: int = EMBEDDING_DIM):
        self.dimension = dimension
        self.model_id = f"hashing-trigram-v1-{dimension}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        padded = f" {normalize(text)} "
        for i in range(len(padded) - 2):
            digest = hashlib.blake2b(padded[i : i + 3].encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            sign = 1.0 if (h >> 63) & 1 == 0 else -1.0
            vec[h % self.dimension] += sign
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]
