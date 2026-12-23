import sys
from types import SimpleNamespace

import pytest

from ytrag.memory import peak_memory_mb


def test_linux_reports_the_peak_in_kilobytes(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda who: SimpleNamespace(ru_maxrss=204_800))
    monkeypatch.setitem(sys.modules, "resource", fake)
    monkeypatch.setattr(sys, "platform", "linux")
    assert peak_memory_mb() == 200


def test_other_systems_report_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    assert peak_memory_mb() is None
