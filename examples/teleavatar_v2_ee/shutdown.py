"""Route process termination through the EE entry points' normal cleanup."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import signal
from types import FrameType


@contextmanager
def handle_sigterm() -> Iterator[None]:
    def interrupt(signum: int, frame: FrameType | None) -> None:
        del signum, frame
        nonlocal stopping
        if not stopping:
            stopping = True
            raise KeyboardInterrupt

    stopping = False
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
