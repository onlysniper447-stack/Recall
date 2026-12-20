"""Redis transport for job IDs. Job state stays in Postgres; Redis only signals work."""
import redis

from recall_api.config import Settings


class RedisJobQueue:
    def __init__(self, settings: Settings, client: redis.Redis | None = None):
        if client is None and not settings.redis_url:
            raise ValueError("RECALL_REDIS_URL is not set")
        self._client = client or redis.Redis.from_url(settings.redis_url, socket_timeout=10)
        self._queue = settings.queue_name
        self._dead = settings.dead_letter_name

    def push(self, job_id: str) -> None:
        self._client.lpush(self._queue, job_id)

    def pop(self, timeout_seconds: int = 5) -> str | None:
        item = self._client.brpop(self._queue, timeout=timeout_seconds)
        return item[1].decode() if item else None

    def dead_letter(self, job_id: str) -> None:
        self._client.lpush(self._dead, job_id)

    def depth(self) -> int:
        return int(self._client.llen(self._queue))

    def dead_count(self) -> int:
        return int(self._client.llen(self._dead))
