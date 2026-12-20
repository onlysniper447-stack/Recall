from recall_api import schemas as s
from recall_api.models import Memory


def memory_out(m: Memory) -> s.MemoryOut:
    return s.MemoryOut.model_validate(m)
