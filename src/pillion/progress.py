"""Progress display: a live bar on a terminal, periodic plain lines otherwise."""

from __future__ import annotations

import sys
import threading
import time
from collections import deque


class _Rate:
    """Images per second over a sliding window, so warm-up doesn't skew it."""

    def __init__(self, window: float = 20.0) -> None:
        self.window = window
        self.samples: deque[tuple[float, int]] = deque()

    def add(self, done: int) -> float:
        now = time.perf_counter()
        self.samples.append((now, done))
        while len(self.samples) > 2 and now - self.samples[0][0] > self.window:
            self.samples.popleft()
        t0, d0 = self.samples[0]
        return (done - d0) / (now - t0) if now > t0 else 0.0


class PlainProgress:
    """For logs, cron and pipes: one summary line every ``interval`` seconds."""

    def __init__(self, interval: float = 10.0) -> None:
        self.interval = interval
        self.total = 0
        self.done = 0
        self.failed = 0
        self.tags = 0
        self.t0 = time.perf_counter()
        self.last = 0.0
        self.lock = threading.Lock()
        self.rate = _Rate()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        pass

    def log(self, msg: str) -> None:
        print(msg, flush=True)

    def discovering(self, found: int, skipped: int) -> None:
        pass

    def start(self, total: int) -> None:
        self.total = total
        self.t0 = time.perf_counter()

    def update(self, *, done: int = 0, failed: int = 0, tags: int = 0, last: str | None = None) -> None:
        with self.lock:
            self.done += done
            self.failed += failed
            self.tags += tags
            now = time.perf_counter()
            rate = self.rate.add(self.done)
            if now - self.last >= self.interval or self.done + self.failed >= self.total:
                self.last = now
                left = (self.total - self.done - self.failed) / rate if rate else 0.0
                print(f"  {self.done + self.failed}/{self.total}  {rate:.1f} img/s  "
                      f"{self.tags} tags  {self.failed} failed  ETA {_hms(left)}", flush=True)


class RichProgress:
    """Live progress bar with rate, ETA, tag/error counts and the latest result."""

    def __init__(self) -> None:
        from rich.console import Console, Group
        from rich.live import Live
        from rich.progress import (BarColumn, MofNCompleteColumn, Progress, SpinnerColumn,
                                   TextColumn, TimeElapsedColumn, TimeRemainingColumn)
        from rich.text import Text

        self.console = Console(stderr=True)
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold]{task.description}"),
            BarColumn(bar_width=None),
            MofNCompleteColumn(),
            TextColumn("[cyan]{task.fields[rate]:>5.1f} img/s"),
            TextColumn("[green]{task.fields[tags]} tags"),
            TextColumn("[red]{task.fields[failed]} failed"),
            TimeElapsedColumn(),
            TextColumn("ETA"),
            TimeRemainingColumn(),
            console=self.console,
        )
        self.last_line = Text("", style="dim", overflow="ellipsis", no_wrap=True)
        self.live = Live(Group(self.progress, self.last_line), console=self.console,
                         refresh_per_second=4, transient=False)
        self.task = None
        self.rate = _Rate()
        self.done = self.failed = self.tags = 0
        self.t0 = time.perf_counter()
        self.lock = threading.Lock()

    def __enter__(self):
        self.live.start()
        return self

    def __exit__(self, *exc) -> None:
        self.live.stop()

    def log(self, msg: str) -> None:
        self.console.print(msg, markup=False, highlight=False)

    def _set_last(self, msg: str) -> None:
        self.last_line.plain = f"  {msg}"

    def discovering(self, found: int, skipped: int) -> None:
        if self.task is None:
            self.task = self.progress.add_task("Scanning folders", total=None, rate=0.0, tags=0,
                                               failed=0)
        self.progress.update(self.task, description=f"Scanning folders: {found} images found, "
                                                    f"{skipped} already done")

    def start(self, total: int) -> None:
        self.t0 = time.perf_counter()
        if self.task is None:
            self.task = self.progress.add_task("Tagging", total=total, rate=0.0, tags=0, failed=0)
        else:
            self.progress.update(self.task, description="Tagging", total=total, completed=0)
        self.progress.reset(self.task, total=total)
        self._set_last("waiting for the first batch…")

    def update(self, *, done: int = 0, failed: int = 0, tags: int = 0, last: str | None = None) -> None:
        with self.lock:
            self.done += done
            self.failed += failed
            self.tags += tags
            fields = dict(rate=self.rate.add(self.done), tags=self.tags, failed=self.failed)
            if last is not None:
                self._set_last(last)
            self.progress.update(self.task, advance=done + failed, **fields)


def make(enabled: bool = True):
    if enabled and sys.stderr.isatty():
        try:
            return RichProgress()
        except ImportError:
            pass
    return PlainProgress()


def _hms(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
