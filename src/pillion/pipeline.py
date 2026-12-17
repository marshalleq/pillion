"""The tagging pipeline.

    discover files ──► decode workers (N processes, libvips/LibRaw) ──► GPU batches ──► writer threads (ExifTool)

* Decoding runs in a process pool so every CPU core can decode while the GPU
  works. Each worker returns small uint8 arrays already resized for the model,
  so very little data crosses process boundaries.
* The GPU stage runs RAM++ at one or more input resolutions and fuses them.
* Writing sidecars is I/O bound and runs in a few threads, each with its own
  persistent ExifTool process.
* A small SQLite state file remembers which files were tagged with which
  settings (keyed by path, size and mtime) so re-runs over a large library
  skip finished files without opening their sidecars.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import signal
import sqlite3
import sys
import threading
import time
from collections.abc import Iterable, Iterator
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import loader

# Directories never walked. Also any *.photoslibrary: Apple Photos manages that bundle itself.
SKIP_DIRS = {".git", "@eaDir", ".thumbnails", "#recycle", "$RECYCLE.BIN", ".Trash", ".dtrash", "lost+found"}


# --------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------


@dataclass
class Options:
    scales: tuple[int, ...] = (384, 1152)
    hires_margin: float = 0.05
    threshold_scale: float = 1.0
    overrides: dict[str, float] = field(default_factory=dict)
    exclude_tags: set[str] = field(default_factory=set)
    exclude_dirs: tuple[Path, ...] = ()
    max_tags: int = 30
    root: str = "ai"
    sidecar_style: str = "ext"
    write_lr: bool = False
    batch_size: int | None = None  # default: 16, or 4 on Apple Metal (see run)
    workers: int = max(1, (os.cpu_count() or 4) - 2)
    writers: int = 4
    dry_run: bool = False
    force: bool = False
    allow_mono_preview: bool = False
    state_path: Path | None = None
    limit: int | None = None
    compile: str = "auto"  # auto | yes | no
    device: str = "auto"  # auto | cuda | mps | cpu

    def settings_string(self) -> str:
        return (f"scales={'+'.join(map(str, self.scales))};margin={self.hires_margin};"
                f"threshold={self.threshold_scale};max={self.max_tags}")


# --------------------------------------------------------------------------
# Discovery and state
# --------------------------------------------------------------------------


def discover(paths: Iterable[Path], exclude_dirs: Iterable[Path] = ()) -> Iterator[Path]:
    excluded = {d.resolve() for d in exclude_dirs}
    for root in paths:
        if root.is_file():
            if loader.is_image(root):
                yield root
            continue
        stack = [] if root.resolve() in excluded else [root]
        while stack:
            d = stack.pop()
            try:
                with os.scandir(d) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError as e:
                print(f"warning: cannot read {d}: {e}", file=sys.stderr)
                continue
            subdirs = []
            for e in entries:
                if e.name.startswith(".") or e.name in SKIP_DIRS or e.name.endswith(".photoslibrary"):
                    continue
                if e.is_dir(follow_symlinks=False):
                    if Path(e.path).resolve() not in excluded:
                        subdirs.append(Path(e.path))
                elif e.is_file() and loader.is_image(Path(e.name)):
                    yield Path(e.path)
            stack.extend(reversed(subdirs))


class State:
    def __init__(self, path: Path | None) -> None:
        self.db = None
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS done (path TEXT PRIMARY KEY, size INT, mtime REAL,"
                        " settings TEXT, sidecar_mtime REAL)")
        self.lock = threading.Lock()

    def is_done(self, p: Path, settings: str) -> bool:
        if self.db is None:
            return False
        try:
            st = p.stat()
        except OSError:
            return False
        with self.lock:
            row = self.db.execute("SELECT size, mtime, settings FROM done WHERE path=?", (str(p),)).fetchone()
        return bool(row) and row[0] == st.st_size and abs(row[1] - st.st_mtime) < 1e-3 and row[2] == settings

    def mark(self, p: Path, settings: str, sidecar: Path) -> None:
        if self.db is None:
            return
        st = p.stat()
        try:
            sm = sidecar.stat().st_mtime
        except OSError:
            sm = 0.0
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO done VALUES (?,?,?,?,?)",
                            (str(p), st.st_size, st.st_mtime, settings, sm))
            self.db.commit()


# --------------------------------------------------------------------------
# Decode workers
# --------------------------------------------------------------------------

_W_OPTS: tuple | None = None


def _init_worker(scales: tuple[int, ...], allow_mono: bool) -> None:
    global _W_OPTS
    _W_OPTS = (scales, allow_mono)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the main process stops the pool
    # Workers must not compete with each other for cores via BLAS/OpenMP.
    os.environ["OMP_NUM_THREADS"] = "1"


def _decode(path: str):
    assert _W_OPTS is not None
    scales, allow_mono = _W_OPTS
    t = time.perf_counter()
    try:
        d = loader.load(path, max(scales), allow_mono_preview=allow_mono)
        views = [loader.to_square(d.pixels, s) for s in scales]
        return path, views, d.source, time.perf_counter() - t, None
    except Exception as e:  # report and carry on
        msg = " / ".join(dict.fromkeys(l.strip() for l in str(e).splitlines() if l.strip()))
        return path, None, None, time.perf_counter() - t, f"{type(e).__name__}: {msg[:300]}"


# --------------------------------------------------------------------------
# Tagger (GPU)
# --------------------------------------------------------------------------


def pick_device(requested: str = "auto") -> str:
    """NVIDIA (cuda) first, then Apple Silicon (mps), then CPU."""
    import torch

    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda: no CUDA GPU available to PyTorch")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise SystemExit("--device mps: Apple Metal (MPS) is not available")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Tagger:
    def __init__(self, opts: Options, device: str = "cuda", compile_models: bool = False) -> None:
        import torch

        from .model import ram_plus

        self.torch = torch
        self.opts = opts
        self.device = device
        # Half precision on GPUs (CUDA and Apple Metal); CPUs are faster in fp32.
        dtype = torch.float32 if device == "cpu" else torch.float16
        base = ram_plus.build(opts.scales[0], device=device, dtype=dtype)
        self.models = [base]
        for s in opts.scales[1:]:
            m = ram_plus.RAMPlus(s)
            m.share_weights_from(base)
            m.eval().to(device=device, dtype=dtype)
            self.models.append(m)
        self.dtype = dtype
        self.tags = base.tags
        thr = base.class_threshold.float().cpu().numpy() * opts.threshold_scale
        idx = {t: i for i, t in enumerate(self.tags)}
        for t, v in opts.overrides.items():
            if t in idx:
                thr[idx[t]] = v
        self.thresholds = thr
        self.excluded = np.array([t in opts.exclude_tags for t in self.tags])
        self.mean = torch.tensor(ram_plus.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(ram_plus.IMAGENET_STD, device=device).view(1, 3, 1, 1)
        self.model_name = "ram_plus_swin_large_14m"
        if compile_models:
            # ~15% faster after a one-off compile of about 20-45 s per resolution.
            for m in self.models:
                m.visual_encoder = torch.compile(m.visual_encoder)

    def __call__(self, views_per_image: list[list[np.ndarray]]) -> list[list[tuple[str, float]]]:
        torch = self.torch
        n = len(views_per_image)
        pad = self.opts.batch_size - n if n < self.opts.batch_size else 0
        probs = []
        for k, m in enumerate(self.models):
            batch = np.stack([v[k] for v in views_per_image])
            if pad:  # fixed batch shape avoids recompiling for the last, short batch
                batch = np.concatenate([batch, np.repeat(batch[-1:], pad, axis=0)])
            x = torch.from_numpy(batch).to(self.device, non_blocking=True)
            x = x.permute(0, 3, 1, 2).float().div_(255).sub_(self.mean).div_(self.std).to(self.dtype)
            probs.append(m.predict(x).cpu().numpy()[:n])
        p0 = probs[0]
        if len(probs) > 1:
            # Tags found only at higher resolution must clear the threshold by a margin:
            # the model was trained at 384 px, and is less calibrated when large
            # objects appear at unfamiliar scales.
            hi = np.max(np.stack(probs[1:]), axis=0) - self.opts.hires_margin
            fused = np.maximum(p0, hi)
        else:
            fused = p0
        out = []
        for row in fused:
            ok = (row > self.thresholds) & ~self.excluded
            idx = np.nonzero(ok)[0]
            tags = sorted(((self.tags[i], float(row[i])) for i in idx), key=lambda t: -t[1])
            out.append(tags[: self.opts.max_tags])
        return out


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------


@dataclass
class Stats:
    found: int = 0
    skipped: int = 0
    decoded: int = 0
    failed: int = 0
    written: int = 0
    tags_added: int = 0
    decode_time: float = 0.0
    started: float = field(default_factory=time.perf_counter)


def _watch_interrupts() -> threading.Event:
    """First Ctrl-C asks the run to stop cleanly; a second one exits at once.

    Python only runs signal handlers between bytecodes, which can be minutes away while the main
    thread sits in a GPU call under memory pressure. The C-level handler writes each signal to a
    pipe whatever thread it lands on, and a watcher thread reads that pipe, so it reacts at once.
    """
    from . import sidecar as sc

    stop = threading.Event()
    rd, wr = os.pipe()
    os.set_blocking(wr, False)
    signal.set_wakeup_fd(wr, warn_on_full_buffer=False)
    signal.signal(signal.SIGINT, lambda *_: None)  # no KeyboardInterrupt: the watcher decides

    def watch() -> None:
        os.read(rd, 1)
        stop.set()
        print("\nstopping: writing what is already tagged (Ctrl-C again to quit now)", file=sys.stderr)
        os.read(rd, 1)
        for child in mp.active_children():
            child.kill()
        for proc in sc.PROCESSES:
            proc.kill()
        os._exit(130)

    threading.Thread(target=watch, daemon=True).start()
    return stop


def run(paths: list[Path], opts: Options, show_progress: bool = True) -> Stats:
    from . import progress as progress_mod
    from . import sidecar as sc

    stats = Stats()
    stop = _watch_interrupts()
    state = State(opts.state_path)
    settings = opts.settings_string()

    with progress_mod.make(show_progress) as prog:
        report = prog.log
        todo: list[str] = []
        for p in discover(paths, opts.exclude_dirs):
            stats.found += 1
            if not opts.force and state.is_done(p, settings):
                stats.skipped += 1
            else:
                todo.append(str(p))
            if stats.found % 200 == 0:
                prog.discovering(stats.found, stats.skipped)
            if stop.is_set() or (opts.limit and len(todo) >= opts.limit):
                break
        prog.discovering(stats.found, stats.skipped)
        report(f"{stats.found} images found, {stats.skipped} already done, {len(todo)} to tag")
        if not todo or stop.is_set():
            return stats

        device = pick_device(opts.device)
        if opts.batch_size is None:  # at 1152 px a batch of 16 outgrows the Mac's shared memory and thrashes swap
            opts = dataclasses.replace(opts, batch_size=4 if device == "mps" else 16)
        # torch.compile is only a reliable win on CUDA; elsewhere it is slow or unsupported.
        do_compile = opts.compile == "yes" or (
            opts.compile == "auto" and device == "cuda" and len(todo) >= 2000)
        report(f"loading RAM++ at {'+'.join(map(str, opts.scales))} px on {device}"
               + (" (and compiling it, about a minute)" if do_compile else "") + " …")
        if device == "cpu":
            report("warning: running on the CPU; expect well under 1 image/s")
        tagger = Tagger(opts, device=device, compile_models=do_compile)
        prog.start(len(todo))
        stats.started = time.perf_counter()
        _run_tagging(todo, opts, tagger, state, settings, stats, prog, sc, stop)

    el = time.perf_counter() - stats.started
    print(f"done: {stats.decoded} tagged, {stats.written} sidecars "
          f"{'planned' if opts.dry_run else 'written'}, {stats.tags_added} tags added, "
          f"{stats.failed} failed, {el:.1f}s ({_rate(stats.decoded, el)} img/s)",
          file=sys.stderr)
    return stats


def _rate(n: int, seconds: float) -> str:
    r = n / seconds if seconds else 0.0
    return f"{r:.1f}" if r >= 1 else f"{r:.2f}"


def _run_tagging(todo, opts: Options, tagger: "Tagger", state: State, settings: str, stats: Stats,
                 prog, sc, stop: threading.Event) -> None:
    report = prog.log
    wq: queue.Queue = queue.Queue(maxsize=256)
    lock = threading.Lock()
    # Several images can share one sidecar (photo.CR2 + photo.tif -> photo.xmp
    # in "base" style), so read-merge-write must be serialised per sidecar.
    path_locks: dict[str, threading.Lock] = {}

    def sidecar_lock(p: Path) -> threading.Lock:
        with lock:
            return path_locks.setdefault(str(p), threading.Lock())

    def writer() -> None:
        et = sc.ExifTool()
        try:
            while True:
                item = wq.get()
                if item is None:
                    break
                path, tags = item
                image = Path(path)
                try:
                    side_path = sc.choose_sidecar(image, opts.sidecar_style)
                    with sidecar_lock(side_path):
                        side = et.read(side_path)
                        embedded = et.read(image) if not side.suggested else sc.Existing()
                        plan = sc.plan_update(image, side_path, side, embedded, tags, opts.root,
                                              opts.write_lr)
                        if opts.dry_run:
                            report(f"[dry-run] {image.name}: +{', '.join(plan.added) or '-'}"
                                   + (f"  (not re-adding removed: {', '.join(plan.skipped_removed)})"
                                      if plan.skipped_removed else ""))
                        elif plan.unchanged and side.model == tagger.model_name \
                                and side.settings == settings:
                            # Nothing new: leave the sidecar (and its mtime) alone so
                            # photo managers do not re-read it for no reason.
                            state.mark(image, settings, side_path)
                        else:
                            sc.write_plan(et, plan, tagger.model_name, settings)
                            state.mark(image, settings, side_path)
                    with lock:
                        stats.written += 1
                        stats.tags_added += len(plan.added)
                    shown = ", ".join(t for t, _ in tags[:8]) + (" …" if len(tags) > 8 else "")
                    prog.update(done=1, tags=len(plan.added), last=f"{image.name}: {shown}")
                except Exception as e:
                    with lock:
                        stats.failed += 1
                    prog.update(failed=1)
                    report(f"error writing sidecar for {path}: {e}")
        finally:
            et.close()

    writers = [threading.Thread(target=writer, daemon=True) for _ in range(max(1, opts.writers))]
    for t in writers:
        t.start()

    ctx = mp.get_context("spawn")
    batch_paths: list[str] = []
    batch_views: list[list[np.ndarray]] = []

    def flush() -> None:
        if not batch_paths:
            return
        results = tagger(batch_views)
        for p, tags in zip(batch_paths, results):
            wq.put((p, tags))
        batch_paths.clear()
        batch_views.clear()

    # Backpressure: decoders are usually faster than the GPU, and imap_unordered
    # would otherwise buffer every decoded image in RAM (~4 MB each at 1152 px).
    # The pool's feeder thread blocks here until the main loop has consumed one.
    in_flight = threading.BoundedSemaphore(max(4 * opts.batch_size, 4 * opts.workers))

    def throttled():
        for p in todo:
            while not in_flight.acquire(timeout=0.5):
                if stop.is_set():  # the pool cannot shut down while this feeder is blocked
                    return
            yield p

    try:
        with ctx.Pool(opts.workers, initializer=_init_worker,
                      initargs=(opts.scales, opts.allow_mono_preview)) as pool:
            for path, views, source, dt, err in pool.imap_unordered(_decode, throttled(),
                                                                    chunksize=2):
                if stop.is_set():
                    break
                in_flight.release()
                stats.decode_time += dt
                if err:
                    stats.failed += 1
                    prog.update(failed=1)
                    report(f"error decoding {path}: {err}")
                    continue
                stats.decoded += 1
                batch_paths.append(path)
                batch_views.append(views)
                if len(batch_paths) >= opts.batch_size:
                    flush()
            if not stop.is_set():
                flush()
    finally:
        for _ in writers:
            wq.put(None)
        for t in writers:
            t.join()
