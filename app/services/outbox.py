"""Claim a bounded batch with leases. The worker acknowledges only a committed result."""

import time

from sqlalchemy import func

from app.core.config import get_settings
from app.core.telemetry import AGE, ERROR_COUNTER, RETRIES
from app.db.models import PendingSummary as Job
from app.db.session import SessionLocal


def dispatch_due(factory=SessionLocal, now=None):
    now = time.time() if now is None else now
    with factory() as db:
        oldest = db.query(func.min(Job.created)).scalar()
        AGE.set(max(0, now - oldest) if oldest is not None else 0)
        batch = (
            db.query(Job)
            .filter(Job.due <= now)
            .order_by(Job.due)
            .limit(16)
            .with_for_update(skip_locked=True)
            .all()
        )
        deliveries = []
        for job in batch:
            job.attempts += 1
            job.due = now + min(120, get_settings().outbox_delay * 2 ** min(job.attempts, 6))
            deliveries.append((job.user_id, job.session_id, str(job.event_id)))
        db.commit()
    for args in deliveries:
        RETRIES.inc()
        try:
            from app.worker import run_summary_job

            if get_settings().async_summaries:
                run_summary_job.send(*args)
            else:
                run_summary_job(*args)
        except Exception:
            ERROR_COUNTER.labels(endpoint="summary_dispatch").inc()


def poll(stop):
    while not stop.wait(1):
        try:
            dispatch_due()
        except Exception:
            ERROR_COUNTER.labels(endpoint="outbox").inc()
