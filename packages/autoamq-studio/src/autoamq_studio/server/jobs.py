"""Background job manager and WebSocket pub/sub queues for AMQ search tasks."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from autoamq_core.ir import QuantPlan
from autoamq_studio.server.schemas import SearchJobStatus


@dataclass
class _JobRecord:
    """Internal mutable state for an active or completed background search job."""

    job_id: str
    mode: Literal["search", "reoptimize"]
    status: Literal["pending", "running", "completed", "failed"] = "pending"
    generation: int = 0
    total_generations: int = 0
    message: str | None = None
    error: str | None = None
    plan: QuantPlan | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    subscribers: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)


class SearchJobManager:
    """Manages asynchronous search/re-optimization jobs and WebSocket event streams."""

    def __init__(self) -> None:
        self._jobs: dict[str, _JobRecord] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def create_job(
        self,
        mode: Literal["search", "reoptimize"],
        initial_plan: QuantPlan,
        total_generations: int,
    ) -> str:
        """Register a new pending job and return its unique job ID."""
        job_id = uuid.uuid4().hex[:12]
        self._jobs[job_id] = _JobRecord(
            job_id=job_id,
            mode=mode,
            status="pending",
            total_generations=max(1, total_generations),
            plan=initial_plan,
            message="Queued",
        )
        return job_id

    def get_status(self, job_id: str) -> SearchJobStatus | None:
        """Return a serializable status snapshot for `job_id`, or None if not found."""
        record = self._jobs.get(job_id)
        if record is None:
            return None
        progress = (
            min(1.0, record.generation / record.total_generations)
            if record.total_generations > 0
            else 0.0
        )
        if record.status == "completed":
            progress = 1.0
        return SearchJobStatus(
            job_id=record.job_id,
            status=record.status,
            mode=record.mode,
            generation=record.generation,
            total_generations=record.total_generations,
            progress=round(progress, 4),
            message=record.message,
            error=record.error,
            events=list(record.events[-100:]),
            plan=record.plan,
        )

    def subscribe(self, job_id: str) -> asyncio.Queue[dict[str, Any]] | None:
        """Attach a subscriber queue to receive real-time job events."""
        record = self._jobs.get(job_id)
        if record is None:
            return None
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        record.subscribers.add(queue)
        return queue

    def unsubscribe(self, job_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Detach a subscriber queue when a WebSocket client disconnects."""
        record = self._jobs.get(job_id)
        if record is not None:
            record.subscribers.discard(queue)

    def _publish(self, job_id: str, payload: dict[str, Any]) -> None:
        record = self._jobs.get(job_id)
        if record is None:
            return
        record.events.append(payload)
        if len(record.events) > 500:
            record.events = record.events[-250:]
        for queue in list(record.subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def emit_event(
        self,
        job_id: str,
        loop: asyncio.AbstractEventLoop,
        event: dict[str, Any],
    ) -> None:
        """Thread-safe event emitter usable from worker threads executing search loops."""
        record = self._jobs.get(job_id)
        if record is None:
            return

        def _apply() -> None:
            if "generation" in event and isinstance(event["generation"], int):
                record.generation = event["generation"]
            if "message" in event and event["message"]:
                record.message = str(event["message"])
            self._publish(job_id, event)

        loop.call_soon_threadsafe(_apply)

    def launch(
        self,
        job_id: str,
        worker: Callable[[Callable[[dict[str, Any]], None]], QuantPlan],
    ) -> None:
        """Execute a synchronous search worker in the default thread-pool executor."""
        record = self._jobs[job_id]
        loop = asyncio.get_running_loop()

        def _callback(event: dict[str, Any]) -> None:
            self.emit_event(job_id, loop, event)

        async def _runner() -> None:
            record.status = "running"
            record.message = "Running AMQ search..."
            self._publish(
                job_id,
                {
                    "type": "status",
                    "status": "running",
                    "generation": record.generation,
                    "total_generations": record.total_generations,
                    "message": record.message,
                },
            )
            try:
                result_plan = await loop.run_in_executor(None, worker, _callback)
                record.plan = result_plan
                record.status = "completed"
                record.generation = record.total_generations
                record.message = "Completed"
                self._publish(
                    job_id,
                    {
                        "type": "completed",
                        "status": "completed",
                        "generation": record.generation,
                        "total_generations": record.total_generations,
                        "plan": result_plan.model_dump(mode="json"),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                record.status = "failed"
                record.error = str(exc)
                record.message = f"Failed: {exc}"
                self._publish(
                    job_id,
                    {
                        "type": "failed",
                        "status": "failed",
                        "error": str(exc),
                        "message": record.message,
                    },
                )
            finally:
                self._tasks.pop(job_id, None)

        self._tasks[job_id] = asyncio.create_task(_runner())
