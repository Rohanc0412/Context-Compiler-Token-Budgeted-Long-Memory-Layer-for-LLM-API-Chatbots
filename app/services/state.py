"""Short final-write section shared by ingestion, erasure and workers."""

import hashlib
import json
from dataclasses import dataclass

from fastapi import HTTPException
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.db.models import Receipt, UserConfig


@dataclass(frozen=True)
class Preferences:
    enable_memory: bool = True
    redaction_enabled: bool = True
    epoch: int = 0


def preferences(db, user):
    cfg = db.get(UserConfig, user, populate_existing=True)
    return Preferences(cfg.enable_memory, cfg.redaction_enabled, cfg.epoch) if cfg else Preferences()


def lock_owner(db, user, expected=None):
    # SQLite serializes the insert. PostgreSQL locks one principal until commit.
    insert = pg_insert if db.get_bind().dialect.name == "postgresql" else sqlite_insert
    db.execute(insert(UserConfig).values(user_id=user).on_conflict_do_nothing())
    cfg = db.query(UserConfig).filter_by(user_id=user).populate_existing().with_for_update().one()
    if expected is not None and (cfg.epoch != expected or not cfg.enable_memory):
        raise HTTPException(409, "Memory settings or deletion scope changed. Retry with fresh context.")
    return cfg


class Retry:
    def __init__(self, payload, key):
        self.key = key
        self.scope = payload.user_id, payload.session_id, type(payload).__name__, key
        self.fingerprint = hashlib.sha256(payload.json(sort_keys=True).encode()).hexdigest()

    def previous(self, db):
        if self.key:
            receipt = db.get(Receipt, self.scope)
            if receipt:
                if receipt.fingerprint != self.fingerprint:
                    raise HTTPException(409, "Idempotency key already used for different input")
                return receipt.result

    def save(self, db, result):
        if self.key:
            db.add(
                Receipt(
                    user_id=self.scope[0],
                    session_id=self.scope[1],
                    operation=self.scope[2],
                    key=self.key,
                    fingerprint=self.fingerprint,
                    result=json.loads(result.json()),
                )
            )
