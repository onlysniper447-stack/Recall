from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Envelope(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class WorkspaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class WorkspaceOut(BaseModel):
    organization_id: str
    api_key: str  # shown exactly once; only its hash is stored
    key_prefix: str


class AgentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)


class AgentOut(Envelope):
    id: str
    name: str
    description: str | None
    status: str
    created_at: datetime


class MemoryCreate(BaseModel):
    agent_id: str
    content: str = Field(min_length=1, max_length=20_000)
    type: Literal["fact", "preference", "decision", "goal", "procedure", "event"] = "fact"
    external_id: str | None = Field(default=None, max_length=200, description="Idempotency key")
    occurred_at: datetime | None = None
    importance: float = Field(default=0.5, ge=0, le=1)
    confidence: float = Field(default=1.0, ge=0, le=1)
    metadata: dict = Field(default_factory=dict)


class MemoryPatch(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=20_000)
    importance: float | None = Field(default=None, ge=0, le=1)
    status: Literal["active", "archived"] | None = None


class MemoryOut(Envelope):
    id: str
    agent_id: str
    source_event_id: str | None
    type: str
    content: str
    confidence: float
    importance: float
    valid_from: datetime
    valid_until: datetime | None
    status: str
    extraction_method: str
    model_id: str | None
    created_at: datetime
    updated_at: datetime


class MemoryBatch(BaseModel):
    memories: list[MemoryCreate] = Field(min_length=1, max_length=500)


class BatchResult(BaseModel):
    created: list[MemoryOut]
    duplicates_skipped: int


class RecallRequest(BaseModel):
    agent_id: str
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=10, ge=1, le=100)
    as_of: datetime | None = Field(default=None, description="Return memories valid at this time")


class RecallHit(BaseModel):
    memory: MemoryOut
    score: float


class RecallResponse(BaseModel):
    mode: Literal["fast"] = "fast"
    hits: list[RecallHit]


class ReconstructRequest(BaseModel):
    agent_id: str
    query: str = Field(min_length=1, max_length=2000)
    since: datetime | None = None
    until: datetime | None = None
    max_events: int = Field(default=2000, ge=1, le=20_000)


class ReconstructResponse(BaseModel):
    mode: Literal["deep"] = "deep"
    model_id: str
    events_considered: int
    events_omitted: int
    coverage: Literal["complete", "partial"]
    answer: dict
    rejected_evidence_ids: list[str]
