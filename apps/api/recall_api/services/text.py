import re

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "of", "to", "is", "are", "was", "what", "which", "did", "do", "we", "our",
    "for", "on", "in", "and", "or", "it", "that", "this", "be", "by", "with", "user", "users",
}


def _stem(token: str) -> str:
    # Light suffix folding only ("selected"/"select", "decisions"/"decision").
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def raw_tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def terms(text: str) -> set[str]:
    return {_stem(t) for t in raw_tokens(text) if t not in _STOP and len(t) > 1}
