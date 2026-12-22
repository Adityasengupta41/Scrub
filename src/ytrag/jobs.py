"""Track videos being indexed in the background, so the browser can show the progress."""

import threading
from dataclasses import dataclass

from ytrag.ingest import Stage


@dataclass(frozen=True)
class Failure:
    code: str
    message: str


@dataclass(frozen=True)
class Job:
    stage: Stage
    failure: Failure | None = None  # None while it is running


class IndexJobs:
    """Running and failed jobs, in memory. A finished video is known from the store instead."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}

    def start(self, video_id: str) -> bool:
        """False if the video is already being indexed. A failed video may start again."""
        with self._lock:
            if self._running(video_id):
                return False
            self._jobs[video_id] = Job("fetching")
            return True

    def advance(self, video_id: str, stage: Stage) -> None:
        with self._lock:
            self._jobs[video_id] = Job(stage)

    def fail(self, video_id: str, failure: Failure) -> None:
        with self._lock:
            self._jobs[video_id] = Job(self._jobs[video_id].stage, failure)

    def finish(self, video_id: str) -> None:
        with self._lock:
            del self._jobs[video_id]

    def get(self, video_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(video_id)

    def is_running(self, video_id: str) -> bool:
        with self._lock:
            return self._running(video_id)

    def _running(self, video_id: str) -> bool:
        job = self._jobs.get(video_id)
        return job is not None and job.failure is None
