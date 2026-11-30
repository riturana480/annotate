"""Background worker: trains learners and pre-computes proposals, so the API stays responsive.

Runs as its own container (docker compose service `worker`) or as a thread inside the API for local
development (LL_EMBEDDED_WORKER=1).
"""
from __future__ import annotations

import logging
import threading
import time

from sqlalchemy import select

from .config import ensure_dirs, get_settings
from .db import Job, init_db, session_scope
from .services.training import run_job

log = logging.getLogger("labelloop.worker")


def recover_interrupted() -> None:
    db = session_scope()
    try:
        for job in db.scalars(select(Job).where(Job.status == "running")):
            job.status, job.message = "failed", "interrupted (worker restarted) - start it again"
        db.commit()
    finally:
        db.close()


def run_once() -> bool:
    db = session_scope()
    try:
        job = db.scalar(select(Job).where(Job.status == "queued").order_by(Job.id).limit(1))
        if job is None:
            return False
        log.info("running job %s (%s) for project %s", job.id, job.kind, job.project_id)
        run_job(db, job)
        return True
    finally:
        db.close()


def loop(stop: threading.Event | None = None, poll: float = 2.0) -> None:
    while not (stop and stop.is_set()):
        try:
            if not run_once():
                time.sleep(poll)
        except Exception:  # never die; the DB may be restarting
            log.exception("worker loop error")
            time.sleep(5)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = get_settings()
    ensure_dirs(s)
    init_db()
    recover_interrupted()
    log.info("worker started (backend=%s, device=%s)", s.ml_backend, s.device)
    loop()


if __name__ == "__main__":
    main()
