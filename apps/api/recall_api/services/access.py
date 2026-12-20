from fastapi import Depends, HTTPException, Header
from sqlalchemy import select
from sqlalchemy.orm import Session

from recall_api.db import get_session
from recall_api.models import Agent, ApiKey
from recall_api.security import hash_api_key


def current_org_id(authorization: str | None = Header(default=None), db: Session = Depends(get_session)) -> str:
    """Resolve the workspace from a Bearer API key. Only the key hash is compared."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, detail={"code": "unauthenticated", "message": "Missing bearer API key."})
    plaintext = authorization.removeprefix("Bearer ").strip()
    row = db.execute(
        select(ApiKey).where(ApiKey.key_hash == hash_api_key(plaintext), ApiKey.revoked.is_(False))
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(401, detail={"code": "invalid_api_key", "message": "API key is invalid or revoked."})
    return row.organization_id


def load_agent(db: Session, org_id: str, agent_id: str) -> Agent:
    """Every agent lookup is scoped by organization. Cross-tenant IDs return 404, not 403."""
    agent = db.execute(
        select(Agent).where(Agent.id == agent_id, Agent.organization_id == org_id)
    ).scalar_one_or_none()
    if agent is None:
        raise HTTPException(404, detail={"code": "agent_not_found", "message": "Agent not found."})
    if agent.status != "active":
        raise HTTPException(403, detail={"code": "agent_disabled", "message": "Agent is disabled."})
    return agent
