"""Track videos being indexed in the background, so the browser can show the progress."""

import threading
from dataclasses import dataclass

from ytrag.ingest import Stage

# Each job holds one of the server's 40 threads, which questions need too.
MAX_RUNNING = 3


class TooManyJobs(Exception):
    """Enough videos are being indexed already."""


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
        self._uploads_allowed: set[str] = set()

    def start(self, video_id: str) -> bool:
        """False if the video is already being indexed. A failed video may start again."""
        with self._lock:
            if self._running(video_id):
                return False
            self._check_room()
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
            self._uploads_allowed.discard(video_id)

    def allow_upload(self, video_id: str) -> None:
        """Remembered apart from the failure, which a failed upload would replace."""
        with self._lock:
            self._uploads_allowed.add(video_id)

    def may_upload(self, video_id: str) -> bool:
        with self._lock:
            return video_id in self._uploads_allowed

    def get(self, video_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(video_id)

    def check_room(self) -> None:
        """Raise TooManyJobs if no other video can be indexed now."""
        with self._lock:
            self._check_room()

    def _check_room(self) -> None:
        if sum(job.failure is None for job in self._jobs.values()) >= MAX_RUNNING:
            raise TooManyJobs

    def _running(self, video_id: str) -> bool:
        job = self._jobs.get(video_id)
        return job is not None and job.failure is None
