"""Reading and merging XMP sidecars with ExifTool.

Rules (see README, "How the tags are stored"):

* The image file itself is never written. Only the sidecar is.
* Existing sidecar content (develop settings, ratings, your own keywords,
  anything from any application) is preserved: we read the keyword fields,
  compute the union, and write back only those fields.
* Keywords go into ``dc:subject`` (the XMP standard, flat) and, for
  hierarchical tags, ``digiKam:TagsList`` (``auto/sailboat``).
  ``lr:hierarchicalSubject`` is optional.
* Tags this tool previously suggested but which are now missing from the
  sidecar were removed by a person, and are never added again.
* Writes are atomic: ExifTool writes a temporary file and renames it over the
  sidecar, which also bumps the directory's modification time so that
  applications doing "fast" folder scans notice the change.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import subprocess
import threading
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

from . import __version__

CONFIG = str(files("pillion").joinpath("data", "exiftool.config"))

READ_FIELDS = [
    "-XMP-dc:Subject",
    "-XMP-digiKam:TagsList",
    "-XMP-lr:HierarchicalSubject",
    "-XMP-pillion:all",
]


def _as_list(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v]
    return [str(v)]


def sidecar_candidates(image: Path) -> tuple[Path, Path]:
    """(photo.jpg.xmp, photo.xmp) — the two naming conventions in use."""
    return image.with_name(image.name + ".xmp"), image.with_suffix(".xmp")


def choose_sidecar(image: Path, style: str) -> Path:
    """Pick which sidecar file to use for ``image``.

    style:
      ext   always photo.jpg.xmp (digiKam and darktable default)
      base  always photo.xmp (XMP specification, Adobe, Capture One)
      auto  whichever already exists (photo.jpg.xmp preferred), else ext
    """
    ext_style, base_style = sidecar_candidates(image)
    if style == "ext":
        return ext_style
    if style == "base":
        return base_style
    if ext_style.exists():
        return ext_style
    if base_style.exists():
        return base_style
    return ext_style


@dataclass
class Existing:
    subject: list[str] = field(default_factory=list)
    tagslist: list[str] = field(default_factory=list)
    hierarchical: list[str] = field(default_factory=list)
    suggested: list[str] = field(default_factory=list)
    model: str | None = None
    settings: str | None = None


@dataclass
class Plan:
    sidecar: Path
    subject: list[str]
    tagslist: list[str]
    hierarchical: list[str] | None
    suggested: list[str]
    confidence: list[str]
    added: list[str]
    skipped_removed: list[str]
    creates: bool
    unchanged: bool = False


PROCESSES: list[subprocess.Popen] = []  # every ExifTool started, so a hard exit can kill them


class ExifTool:
    """A persistent ``exiftool -stay_open`` process. Thread-safe per instance."""

    def __init__(self, executable: str = "exiftool") -> None:
        self._lock = threading.Lock()
        self._p = subprocess.Popen(
            [executable, "-config", CONFIG, "-stay_open", "True", "-@", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=0, start_new_session=True,  # a terminal Ctrl-C must not kill it mid-write
        )
        self._n = 0
        PROCESSES.append(self._p)

    def run(self, args: list[str]) -> tuple[str, str]:
        # Arguments are sent one per line, and keywords come from image files: a
        # line break would add options of the file author's choosing (-if runs code).
        for arg in args:
            if "\n" in arg or "\r" in arg:
                raise ValueError(f"line break in a keyword or file name: {arg!r}")
        with self._lock:
            self._n += 1
            tag = f"{{ready{self._n}}}"
            payload = "\n".join(args + [f"-execute{self._n}"]) + "\n"
            assert self._p.stdin and self._p.stdout and self._p.stderr
            self._p.stdin.write(payload.encode("utf-8"))
            self._p.stdin.flush()
            out = b""
            while not out.rstrip().endswith(tag.encode()):
                chunk = os.read(self._p.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError("exiftool exited unexpectedly")
                out += chunk
            # stderr is drained non-blockingly; exiftool writes little there.
            err = b""
            os.set_blocking(self._p.stderr.fileno(), False)
            try:
                while True:
                    c = self._p.stderr.read()
                    if not c:
                        break
                    err += c
            except (BlockingIOError, TypeError):
                pass
            text = out.decode("utf-8", "replace").rstrip()
            return text[: -len(tag)].rstrip(), err.decode("utf-8", "replace")

    def close(self) -> None:
        try:
            assert self._p.stdin
            self._p.stdin.write(b"-stay_open\nFalse\n")
            self._p.stdin.flush()
            self._p.wait(timeout=10)
        except Exception:
            self._p.kill()

    # --------------------------------------------------------------
    def read(self, path: Path) -> Existing:
        if not path.exists():
            return Existing()
        out, _ = self.run(["-j", "-struct", "-charset", "filename=utf8", *READ_FIELDS, str(path)])
        try:
            d = json.loads(out)[0]
        except (ValueError, IndexError):
            return Existing()
        return Existing(
            subject=_as_list(d.get("Subject")),
            tagslist=_as_list(d.get("TagsList")),
            hierarchical=_as_list(d.get("HierarchicalSubject")),
            suggested=_as_list(d.get("Suggested")),
            model=d.get("Model"),
            settings=d.get("Settings"),
        )


def _dedupe(seq: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def plan_update(image: Path, sidecar: Path, side: Existing, embedded: Existing,
                tags: list[tuple[str, float]], root: str, write_lr: bool) -> Plan:
    """Work out the new keyword lists without touching anything on disk."""
    creates = not sidecar.exists()
    base = side
    if creates or not side.suggested:
        # First visit. digiKam reads a sidecar field in place of the image's, so any
        # keyword field the sidecar lacks is taken from the image before we add to it.
        base = Existing(subject=side.subject or embedded.subject,
                        tagslist=side.tagslist or embedded.tagslist,
                        hierarchical=side.hierarchical or embedded.hierarchical)
    root = root.strip("/")

    def path_of(t: str) -> str:
        return f"{root}/{t}" if root else t

    tagslist = list(base.tagslist)
    subject = list(base.subject)
    hierarchical = list(base.hierarchical)
    if not tagslist:
        # digiKam reads only the first non-empty tag field, starting with
        # TagsList. If we create TagsList, it must also carry the keywords that
        # were already present elsewhere, or digiKam would stop seeing them.
        if hierarchical:
            tagslist = [h.replace("|", "/") for h in hierarchical]
        else:
            tagslist = list(subject)

    previously = set(side.suggested)
    present_paths = set(tagslist)
    present_flat = set(subject)
    # Match on the tag's own name under any parent, so that changing --root
    # (auto/house -> ai/house) doesn't make earlier suggestions look deleted.
    present_leaves = {p.rsplit("/", 1)[-1] for p in tagslist}
    # A tag we suggested earlier that is now missing from the sidecar was removed
    # by a person. Some applications only maintain dc:subject and others only the
    # hierarchical list, so missing from either counts.
    removed = {t for t in previously if t not in present_leaves or t not in present_flat}

    added, skipped = [], []
    for t, _p in tags:
        if t in removed:
            skipped.append(t)
            continue
        p = path_of(t)
        if p not in present_paths:
            tagslist.append(p)
            present_paths.add(p)
            added.append(t)
        if t not in subject:
            subject.append(t)
        if write_lr:
            h = p.replace("/", "|")
            if h not in hierarchical:
                hierarchical.append(h)

    suggested = _dedupe(list(side.suggested) + [t for t, _ in tags if t not in removed])
    confidence = [f"{t}={p:.3f}" for t, p in tags if t not in removed]
    plan = Plan(sidecar, _dedupe(subject), _dedupe(tagslist),
                _dedupe(hierarchical) if (write_lr or base.hierarchical) else None,
                suggested, confidence, added, skipped, creates)
    plan.unchanged = (not creates and plan.subject == side.subject and plan.tagslist == side.tagslist
                      and (plan.hierarchical is None or plan.hierarchical == side.hierarchical)
                      and set(suggested) == set(side.suggested))
    return plan


def write_plan(et: ExifTool, plan: Plan, model_name: str, settings: str) -> None:
    args = ["-overwrite_original", "-charset", "filename=utf8", "-m"]

    def list_args(tag: str, values: list[str]) -> list[str]:
        if not values:
            return [f"-{tag}="]
        return [f"-{tag}={v}" for v in values]

    args += list_args("XMP-dc:Subject", plan.subject)
    args += list_args("XMP-digiKam:TagsList", plan.tagslist)
    if plan.hierarchical is not None:
        args += list_args("XMP-lr:HierarchicalSubject", plan.hierarchical)
    now = _dt.datetime.now().astimezone().strftime("%Y:%m:%d %H:%M:%S%z")
    args += [
        f"-XMP-pillion:Model={model_name}",
        f"-XMP-pillion:Version={__version__}",
        f"-XMP-pillion:Settings={settings}",
        f"-XMP-pillion:TaggedAt={now}",
    ]
    args += list_args("XMP-pillion:Suggested", plan.suggested)
    args += list_args("XMP-pillion:Confidence", plan.confidence)
    args.append(str(plan.sidecar))
    out, err = et.run(args)
    if "1 image files" not in out:
        raise RuntimeError(f"exiftool failed for {plan.sidecar}: {out} {err}".strip())
