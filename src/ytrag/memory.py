"""Measure memory use, since Render's free plan shows no graph of it."""

import sys


def peak_memory_mb() -> int | None:
    """The most memory this process has used since it started, or None if not on Linux."""
    if sys.platform != "linux":
        return None
    import resource  # does not exist on Windows

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024  # Linux counts in KB
