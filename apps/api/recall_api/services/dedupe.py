import hashlib


def normalize(text: str) -> str:
    """Lower-case and collapse whitespace. Must match the SQL backfill in migration 0002."""
    return " ".join(text.lower().split())


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()
