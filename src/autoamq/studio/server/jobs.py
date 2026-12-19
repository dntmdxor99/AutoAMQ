"""Background job manager with GPU Semaphore(1), cancellation, LRU eviction, and shutdown cleanup."""

from __future__ import annotations

import asyncio
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from autoamq.ir import QuantPlan
from autoamq.studio.server.schemas import SearchJobStatus


@dataclass
class _JobRecord:
    """Internal mutable state for an active or completed background job."""

    job_id: str
    mode: Literal["search", "reoptimize", "export"]
    status: Literal["pending", "running", "completed", "failed", "cancelled"] = "pending"
    generation: int = 0
    total_generations: int = 0
    message: str | None = None
    error: str | None = None
    plan: QuantPlan | None = None
    output_dir: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    subscribers: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)


class SearchJobManager:
    """Manages async GPU jobs with `asyncio.Semaphore(1)`, cancellation, and LRU eviction."""

    def __init__(self, max_jobs: int = 32) -> None:
        self._max_jobs = max(1, max_jobs)
        self._jobs: OrderedDict[str, _JobRecord] = OrderedDict()
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self.gpu_semaphore = asyncio.Semaphore(1)

    def _evict_if_needed(self) -> None:
        while len(self._jobs) > self._max_jobs:
            evict_id: str | None = None
            for jid, rec in self._jobs.items():
                if rec.status in ("completed", "failed", "cancelled"):
                    evict_id = jid
                    break
            if evict_id is None:
                break
            self._jobs.pop(evict_id, None)

    def create_job(
        self,
        mode: Literal["search", "reoptimize", "export"],
        initial_plan: QuantPlan | None,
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
        self._evict_if_needed()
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
            output_dir=record.output_dir,
        )

    def subscribe(self, job_id: str) -> asyncio.Queue[dict[str, Any]] | None:
        record = self._jobs.get(job_id)
        if record is None:
            return None
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        record.subscribers.add(queue)
        return queue

    def unsubscribe(self, job_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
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
        worker: Callable[[Callable[[dict[str, Any]], None]], Any],
    ) -> None:
        """Execute a synchronous worker under `gpu_semaphore` in the thread-pool executor."""
        record = self._jobs[job_id]
        loop = asyncio.get_running_loop()

        def _callback(event: dict[str, Any]) -> None:
            self.emit_event(job_id, loop, event)

        async def _runner() -> None:
            try:
                async with self.gpu_semaphore:
                    if record.status == "cancelled":
                        return
                    record.status = "running"
                    record.message = f"Running {record.mode}..."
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
                    result = await loop.run_in_executor(None, worker, _callback)
                    if record.status == "cancelled":
                        return
                    if isinstance(result, QuantPlan):
                        record.plan = result
                    elif isinstance(result, str):
                        record.output_dir = result
                    record.status = "completed"
                    record.generation = record.total_generations
                    record.message = "Completed"
                    payload: dict[str, Any] = {
                        "type": "completed",
                        "status": "completed",
                        "generation": record.generation,
                        "total_generations": record.total_generations,
                    }
                    if record.plan is not None:
                        payload["plan"] = record.plan.model_dump(mode="json")
                    if record.output_dir is not None:
                        payload["output_dir"] = record.output_dir
                    self._publish(job_id, payload)
            except asyncio.CancelledError:
                record.status = "cancelled"
                record.message = "Cancelled"
                self._publish(
                    job_id,
                    {"type": "cancelled", "status": "cancelled", "message": "Cancelled"},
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

    def cancel_job(self, job_id: str) -> SearchJobStatus | None:
        """Cancel a pending or running job and notify WebSocket subscribers."""
        record = self._jobs.get(job_id)
        if record is None:
            return None
        if record.status in ("pending", "running"):
            record.status = "cancelled"
            record.message = "Cancelled"
            task = self._tasks.get(job_id)
            if task is not None and not task.done():
                task.cancel()
            self._publish(
                job_id,
                {"type": "cancelled", "status": "cancelled", "message": "Cancelled"},
            )
        return self.get_status(job_id)

    async def shutdown(self) -> None:
        """Cancel all running background tasks cleanly on server shutdown."""
        tasks = list(self._tasks.values())
        for jid in list(self._tasks.keys()):
            self.cancel_job(jid)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
