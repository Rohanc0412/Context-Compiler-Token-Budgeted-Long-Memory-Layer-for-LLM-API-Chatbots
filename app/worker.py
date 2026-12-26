from uuid import UUID

import dramatiq
from dramatiq.brokers.redis import RedisBroker

from app.core.config import get_settings
from app.db import models
from app.db.session import SessionLocal
from app.services.summary import SummaryService

settings = get_settings()
broker = RedisBroker(url=settings.worker_broker)
dramatiq.set_broker(broker)


@dramatiq.actor(max_retries=3)
def run_summary_job(user_id: str, session_id: str, event_id: str):
    with SessionLocal() as db:
        event = db.get(models.Event, UUID(event_id))
        if not event or (event.user_id, event.session_id) != (user_id, session_id):
            return
        if db.query(models.Summary).filter_by(last_event_id=event.id).first():
            return
        latest = (
            db.query(models.Event)
            .filter_by(user_id=user_id, session_id=session_id)
            .order_by(models.Event.created_at.desc(), models.Event.id.desc())
            .first()
        )
        if latest and latest.id == event.id:
            SummaryService().generate_summary(db, user_id, session_id)
