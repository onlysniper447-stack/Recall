from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from recall_api.config import get_settings


class Base(DeclarativeBase):
    pass


engine = None
SessionLocal = None


def init_engine(url: str | None = None) -> None:
    global engine, SessionLocal
    engine = create_engine(url or get_settings().database_url, future=True, pool_pre_ping=True)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_session() -> Iterator[Session]:
    if SessionLocal is None:
        init_engine()
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
