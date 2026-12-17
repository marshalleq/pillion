"""Self-check: discover never walks a macOS Photos library, and honours excluded folders.

Run: PYTHONPATH=src python3 tests/test_discover.py
"""
import tempfile
from pathlib import Path

from pillion.pipeline import discover

with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    (root / "a.jpg").touch()
    (root / "Photos Library.photoslibrary" / "originals").mkdir(parents=True)
    (root / "Photos Library.photoslibrary" / "originals" / "b.jpg").touch()
    assert [p.name for p in discover([root])] == ["a.jpg"]
    (root / "skip" / "deep").mkdir(parents=True)
    (root / "skip" / "deep" / "c.jpg").touch()
    assert [p.name for p in discover([root], [root / "skip"])] == ["a.jpg"]
    assert sorted(p.name for p in discover([root])) == ["a.jpg", "c.jpg"]
print("ok")
