"""Command-line interface."""

from __future__ import annotations

import argparse
import os
import sys
from importlib.resources import files
from pathlib import Path

# Apple Metal: run any operator MPS lacks on the CPU instead of failing.
# Must be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from . import __version__  # noqa: E402
from .pipeline import Options, run  # noqa: E402


def _load_overrides(path: Path | None) -> dict[str, float]:
    out: dict[str, float] = {}
    sources = [Path(str(files("pillion").joinpath("data", "tag_overrides.txt")))]
    if path:
        sources.append(path)
    for src in sources:
        for line in src.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tag, _, val = line.rpartition("\t") if "\t" in line else line.rpartition(" ")
            out[tag.strip()] = float(val)
    return out


def _default_state() -> Path:
    base = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
    return base / "pillion" / "state.sqlite"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="pillion",
        description="Pillion, a sidecar tagger: tags images with RAM++ on the GPU and records the "
                    "tags in XMP sidecars. "
                    "Image files are never modified.",
    )
    ap.add_argument("paths", nargs="+", type=Path, help="files or folders to tag (recursively)")
    ap.add_argument("-n", "--dry-run", action="store_true",
                    help="show what would be added without writing anything")
    ap.add_argument("--scales", default="384,1152",
                    help="model input sizes, multiples of 384. '384' is fastest; "
                         "'384,1152' (default) adds a high-resolution pass for small objects")
    ap.add_argument("--hires-margin", type=float, default=0.05,
                    help="extra confidence a tag found only at high resolution needs (default 0.05)")
    ap.add_argument("--threshold-scale", type=float, default=1.0,
                    help="multiply RAM++'s per-tag thresholds (>1 = fewer, surer tags)")
    ap.add_argument("--overrides", type=Path, help="extra per-tag threshold file (tag<TAB>threshold)")
    ap.add_argument("--exclude", default="", help="comma-separated tags never to write")
    ap.add_argument("--exclude-dir", type=Path, action="append", default=[], metavar="DIR",
                    help="skip this folder and everything under it (repeatable)")
    ap.add_argument("--max-tags", type=int, default=30, help="at most this many tags per image")
    ap.add_argument("--root", default="ai",
                    help="parent of the hierarchical tags: 'ai' (default) gives ai/sailboat; '' for none")
    ap.add_argument("--sidecar-style", choices=["ext", "base", "auto"], default="ext",
                    help="ext: photo.jpg.xmp (default; digiKam, darktable); "
                         "base: photo.xmp (XMP specification, Adobe, Capture One); "
                         "auto: use whichever already exists, else ext")
    ap.add_argument("--lr-hierarchy", action="store_true",
                    help="also write lr:hierarchicalSubject (Adobe's hierarchical keyword field)")
    ap.add_argument("--allow-mono-preview", dest="allow_mono", action="store_true",
                    help="use black-and-white raw previews as-is instead of decoding the raw data")
    ap.add_argument("--batch-size", type=int,
                    help="images per GPU batch (default 16; 4 on Apple Metal, where more can run out of memory)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2),
                    help="decode processes (default: CPU threads - 2)")
    ap.add_argument("--writers", type=int, default=4, help="sidecar writer threads (default 4)")
    ap.add_argument("--force", action="store_true", help="re-tag files the state file marks as done")
    ap.add_argument("--state", type=Path, default=_default_state(),
                    help="state file used to skip finished files (default: %(default)s)")
    ap.add_argument("--no-state", action="store_true", help="do not read or write the state file")
    ap.add_argument("--limit", type=int, help="stop after this many images (for testing)")
    ap.add_argument("--compile", choices=["auto", "yes", "no"], default="auto",
                    help="torch.compile the model: ~15%% faster after ~1 min warm-up "
                         "(auto: NVIDIA GPUs, runs of 2000+ images)")
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto",
                    help="where to run the model (auto: NVIDIA CUDA, then Apple Metal, then CPU)")
    ap.add_argument("--no-progress", action="store_true",
                    help="plain periodic log lines instead of the live progress bar")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    a = ap.parse_args(argv)

    scales = tuple(int(s) for s in a.scales.split(",") if s.strip())
    if any(s % 384 for s in scales):
        ap.error("--scales must be multiples of 384")
    opts = Options(
        scales=scales,
        hires_margin=a.hires_margin,
        threshold_scale=a.threshold_scale,
        overrides=_load_overrides(a.overrides),
        exclude_tags={t.strip() for t in a.exclude.split(",") if t.strip()},
        exclude_dirs=tuple(a.exclude_dir),
        max_tags=a.max_tags,
        root=a.root,
        sidecar_style=a.sidecar_style,
        write_lr=a.lr_hierarchy,
        batch_size=a.batch_size,
        workers=a.workers,
        writers=a.writers,
        dry_run=a.dry_run,
        force=a.force,
        allow_mono_preview=a.allow_mono,
        state_path=None if (a.no_state or a.dry_run) else a.state,
        limit=a.limit,
        compile=a.compile,
        device=a.device,
    )
    missing = [p for p in a.paths if not p.exists()]
    if missing:
        ap.error(f"not found: {', '.join(map(str, missing))}")
    run(a.paths, opts, show_progress=not a.no_progress)
    return 0


if __name__ == "__main__":
    sys.exit(main())
