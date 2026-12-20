from recall_api.config import Settings
from recall_api.embeddings.base import EmbeddingProvider
from recall_api.embeddings.hashing import HashingEmbedder
from recall_api.embeddings.openai_compat import OpenAICompatibleEmbedder


def build_embedder(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "openai":
        return OpenAICompatibleEmbedder(settings)
    return HashingEmbedder()


def embedding_model_id(settings: Settings) -> str:
    if settings.embedding_provider == "openai":
        return settings.embedding_model
    return HashingEmbedder().model_id
