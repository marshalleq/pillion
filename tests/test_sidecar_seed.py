"""Self-check: the image's own keywords survive when a sidecar already exists.

Run: PYTHONPATH=src python3 tests/test_sidecar_seed.py
"""
import tempfile
from pathlib import Path

from pillion.sidecar import ExifTool, Existing, plan_update

with tempfile.TemporaryDirectory() as d:
    side_path = Path(d) / "a.cr2.xmp"
    side_path.write_text("")  # exists, e.g. written by darktable
    image = Path(d) / "a.cr2"
    embedded = Existing(subject=["Alex"], tagslist=["People/Alex"])
    tags = [("beach", 0.9)]

    # First visit to a sidecar with no keywords: the image's keywords carry over.
    p = plan_update(image, side_path, Existing(), embedded, tags, "ai", False)
    assert p.tagslist == ["People/Alex", "ai/beach"], p.tagslist
    assert p.subject == ["Alex", "beach"], p.subject

    # Keywords already in the sidecar win over the image's.
    p = plan_update(image, side_path, Existing(subject=["Sam"], tagslist=["People/Sam"]),
                    embedded, tags, "ai", False)
    assert p.tagslist == ["People/Sam", "ai/beach"], p.tagslist

    # Once Pillion has written it, a removed keyword is not brought back.
    ours = Existing(subject=["beach"], tagslist=["ai/beach"], suggested=["beach"])
    p = plan_update(image, side_path, ours, embedded, tags, "ai", False)
    assert p.tagslist == ["ai/beach"], p.tagslist
print("ok")

# A value with a line break would become extra exiftool options (and -if runs code).
et = ExifTool()
try:
    for bad in ("-XMP-dc:Subject=a\n-ver", "-XMP-dc:Subject=a\r-ver"):
        try:
            et.run([bad])
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")
    assert et.run(["-ver"])[0]  # still usable afterwards
finally:
    et.close()
print("ok: line breaks rejected")
