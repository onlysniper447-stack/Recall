import hashlib
import hmac
import secrets

KEY_PREFIX = "rcl_live_"


def generate_api_key() -> tuple[str, str, str]:
    """Return (plaintext, sha256_hash, display_prefix). Plaintext is shown once."""
    plaintext = KEY_PREFIX + secrets.token_urlsafe(32)
    return plaintext, hash_api_key(plaintext), plaintext[:16]


def hash_api_key(plaintext: str) -> str:
    return hashlib.sha256(plaintext.encode()).hexdigest()


def keys_match(a: str, b: str) -> bool:
    return hmac.compare_digest(a, b)
