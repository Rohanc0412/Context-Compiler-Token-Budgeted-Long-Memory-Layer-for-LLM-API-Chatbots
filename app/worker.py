from uuid import UUID

import dramatiq
from dramatiq.brokers.redis import RedisBroker

from app.core.config import get_settings
from app.db import models
from app.db.session import SessionLocal
from app.services.summary import SummaryService

settings = get_settings()
broker = RedisBroker(url=settings.worker_broker, socket_timeout=2, socket_connect_timeout=2)
dramatiq.set_broker(broker)


@dramatiq.actor(max_retries=3, min_backoff=1000, max_backoff=30000)
def run_summary_job(user_id: str, session_id: str, event_id: str):
    process_job(SessionLocal, user_id, session_id, UUID(event_id))


def process_job(factory, user_id, session_id, event_id):
    from app.services.state import preferences

    with factory() as db:
        if not preferences(db, user_id).enable_memory:
            return
        pending = db.get(models.PendingSummary, (user_id, session_id))
        if not pending or pending.event_id != event_id:
            return
        event = db.get(models.Event, event_id)
        if not event or (event.user_id, event.session_id) != (user_id, session_id):
            return
        # SummaryService rechecks preferences, version and epoch under the owner lock.
        summary = SummaryService().generate_summary(db, user_id, session_id)
        if summary.last_event_id != event_id:
            db.rollback()
            return
        db.query(models.PendingSummary).filter_by(
            user_id=user_id, session_id=session_id, event_id=event_id
        ).delete(synchronize_session=False)
        db.commit()
