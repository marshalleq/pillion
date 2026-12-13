#!/usr/bin/env python3
"""Self-check for merge_people.py, both directions. Needs ExifTool."""
import json, os, subprocess, sys, tempfile

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "merge_people.py")


def tags(path):
    out = subprocess.check_output(["exiftool", "-j", "-struct", "-XMP-digiKam:TagsList", path])
    v = json.loads(out)[0].get("TagsList", [])
    return sorted(v if isinstance(v, list) else [v])


def sidecar(path, *values):
    subprocess.run(["exiftool", "-q", *(f"-XMP-digiKam:TagsList+={v}" for v in values), path], check=True)


def run(root, work, into):
    subprocess.run([sys.executable, TOOL, root, work, "--into", into, "--apply"],
                   check=True, capture_output=True)


for into in ("ext", "base"):
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "photos")
        os.mkdir(root)
        p = lambda name: os.path.join(root, name)
        for image in ("a.cr2", "a.jpg"):  # they share a.xmp
            open(p(image), "w").close()
        if into == "ext":
            sidecar(p("a.xmp"), "People/Alex", "holiday")
            sidecar(p("a.cr2.xmp"), "ai/beach")
            run(root, os.path.join(d, "w"), into)
            assert tags(p("a.cr2.xmp")) == ["People/Alex", "ai/beach"], tags(p("a.cr2.xmp"))
            assert tags(p("a.jpg.xmp")) == ["People/Alex", "holiday"]  # created as a copy
        else:
            sidecar(p("a.xmp"), "ai/beach")
            sidecar(p("a.cr2.xmp"), "People/Alex")
            sidecar(p("a.jpg.xmp"), "People/Alex", "People/Sam")
            run(root, os.path.join(d, "w"), into)
            assert tags(p("a.xmp")) == ["People/Alex", "People/Sam", "ai/beach"], tags(p("a.xmp"))
# A keyword with a line break must stop the run, not reach exiftool as an option.
with tempfile.TemporaryDirectory() as d:
    root = os.path.join(d, "photos")
    os.mkdir(root)
    open(os.path.join(root, "a.cr2"), "w").close()
    subprocess.run(["exiftool", "-q", "-E", "-XMP-digiKam:TagsList+=People/A&#xa;-ver",
                    os.path.join(root, "a.xmp")], check=True)
    sidecar(os.path.join(root, "a.cr2.xmp"), "ai/beach")
    r = subprocess.run([sys.executable, TOOL, root, os.path.join(d, "w"), "--into", "ext", "--apply"],
                       capture_output=True, text=True)
    assert r.returncode and "line break" in r.stderr, r.stderr
    assert tags(os.path.join(root, "a.cr2.xmp")) == ["ai/beach"]
print("ok")
