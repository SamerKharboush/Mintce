"""In-process job execution seam (spec §8/§9).

A screening POST returns immediately; work runs in a daemon thread owned by this process.
The interface is deliberately small so a Celery/Redis worker can implement it later without
touching the API or pipeline. There is no broker here and no claim of multi-process workers.
"""

from __future__ import annotations

import threading
from typing import Protocol

from apps.api.pipeline import run_screening
from apps.api.storage import Repository


class JobRunner(Protocol):
    def submit(self, screening_id: str, store: Repository) -> bool: ...
    def resume_pending(self, store: Repository) -> list[str]: ...


class InProcessJobRunner:
    """Single-process runner. Jobs are persisted; threads are not."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: set[str] = set()

    def submit(self, screening_id: str, store: Repository) -> bool:
        with self._lock:
            if screening_id in self._running:
                return False
            self._running.add(screening_id)
        thread = threading.Thread(
            target=self._run,
            args=(screening_id, store),
            name=f"screening-{screening_id[:8]}",
            daemon=True,
        )
        thread.start()
        return True

    def _run(self, screening_id: str, store: Repository) -> None:
        try:
            run_screening(screening_id, store)
        finally:
            with self._lock:
                self._running.discard(screening_id)

    def resume_pending(self, store: Repository) -> list[str]:
        """Restart non-terminal jobs from their persisted checkpoint at process start."""
        resumed: list[str] = []
        for job in store.list_active_jobs():
            screening_id = job.get("screening_id")
            if screening_id and self.submit(screening_id, store):
                resumed.append(screening_id)
        return resumed
