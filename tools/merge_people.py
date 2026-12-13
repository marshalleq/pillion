#!/usr/bin/env python3
"""Copy people tags and face regions between photo.xmp and photo.CR2.xmp. Adds only.

usage: merge_people.py ROOT WORKDIR --into {ext,base} [--apply] [--root-person NAME]...

--into ext   copy from photo.xmp into photo.CR2.xmp
--into base  copy from photo.CR2.xmp into photo.xmp
Use the naming your application reads. Without --apply it only reports.
--root-person names a person tag that sits outside People/. Originals of every
changed sidecar are saved in WORKDIR. Needs ExifTool. Close your application and
back up its database first.
"""
import argparse, collections, json, os, subprocess, sys, tarfile

ROOT_PEOPLE = set()  # filled from --root-person
STILLS = {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".cr2", ".cr3", ".nef", ".arw",
          ".dng", ".heic", ".orf", ".rw2", ".raf", ".psd", ".webp"}
READ = ["-XMP-digiKam:TagsList", "-XMP-lr:HierarchicalSubject", "-XMP-dc:Subject",
        "-XMP-mwg-rs:RegionInfo", "-XMP-MP:RegionInfoMP", "-XMP-tiff:Orientation"]


def as_list(v):
    return [] if v is None else [str(x) for x in (v if isinstance(v, list) else [v])]


def one_line(value):
    """A line break would start a new exiftool option in the argument file."""
    if "\n" in value or "\r" in value:
        sys.exit(f"line break in {value!r}: fix that keyword or file name, then run again")
    return value


def people(meta):
    """People tags as digiKam would read them: the first keyword field that has any."""
    tags = as_list(meta.get("TagsList")) or [
        h.replace("|", "/") for h in as_list(meta.get("HierarchicalSubject"))]
    return [one_line(t) for t in tags if t.startswith("People/") or t in ROOT_PEOPLE]


def changes(base, ext):
    """exiftool arguments that add base's people to ext; empty when nothing is missing."""
    args = []
    regions = [f for f in ("RegionInfo", "RegionInfoMP") if f in base and f not in ext]
    if regions:
        group = {"RegionInfo": "XMP-mwg-rs", "RegionInfoMP": "XMP-MP"}
        args += [f"-{group[f]}:{f}" for f in regions]
        if "Orientation" in base and "Orientation" not in ext:
            args.append("-XMP-tiff:Orientation")
    have = set(as_list(ext.get("TagsList")))
    for tag in people(base):
        if tag in have:
            continue
        leaf = tag.rsplit("/", 1)[-1]
        args.append(f"-XMP-digiKam:TagsList+={tag}")
        if leaf not in as_list(ext.get("Subject")):
            args.append(f"-XMP-dc:Subject+={leaf}")
        if ext.get("HierarchicalSubject"):
            args.append(f"-XMP-lr:HierarchicalSubject+={tag.replace('/', '|')}")
    return args


def read(paths, work):
    out = {}
    listing = os.path.join(work, "read.args")
    for i in range(0, len(paths), 2000):
        with open(listing, "w") as f:
            f.write("\n".join(paths[i:i + 2000]) + "\n")
        r = subprocess.run(["exiftool", "-j", "-struct", "-charset", "filename=utf8", *READ,
                            "-@", listing], capture_output=True, text=True)
        got = json.loads(r.stdout or "[]")
        if len(got) != len(paths[i:i + 2000]):
            sys.exit(f"read {len(got)} of {len(paths[i:i + 2000])} sidecars:\n{r.stderr[:2000]}")
        out.update({d["SourceFile"]: d for d in got})
        print(f"  read {len(out)}/{len(paths)}", file=sys.stderr)
    return out


def main(root, work, into, apply):
    os.makedirs(work, exist_ok=True)
    pairs = []  # (source sidecar, target sidecar)
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if not x.startswith(".")]
        names = set(files)
        for f in files:
            stem, suffix = os.path.splitext(f)
            if suffix.lower() not in STILLS:
                continue
            source, target = stem + ".xmp", f + ".xmp"
            if into == "base":
                source, target = target, source
            if source in names:
                pairs.append((one_line(os.path.join(d, source)), one_line(os.path.join(d, target))))
    meta = read(sorted({p for pair in pairs for p in pair if os.path.exists(p)}), work)

    edits, creates, count = [], [], collections.Counter()
    for source, target in sorted(pairs):
        s = meta[source]
        if target not in meta:
            if people(s) or "RegionInfo" in s or "RegionInfoMP" in s:
                creates.append((source, target))
                meta[target] = dict(s)
            continue
        args = changes(s, meta[target])
        if args:
            edits.append((source, target, args))
            count["gain regions"] += any(a in ("-XMP-mwg-rs:RegionInfo", "-XMP-MP:RegionInfoMP") for a in args)
            count["gain people tags"] += any("TagsList+=" in a for a in args)
            # A raw and its JPEG share one photo.xmp, so the next source must see what this one adds.
            t = meta[target] = dict(meta[target])
            t.update({f: s[f] for f in ("RegionInfo", "RegionInfoMP", "Orientation") if f in s and f not in t})
            t["TagsList"] = as_list(t.get("TagsList")) + people(s)
    print(f"{len(pairs)} sidecars to copy from; {len(edits)} additions ({dict(count)}); "
          f"{len(creates)} to create")
    if not apply or not (edits or creates):
        return

    backup = os.path.join(work, "sidecars-before.tar.gz")
    if os.path.exists(backup):
        sys.exit(f"{backup} exists; move it aside so the first backup is not overwritten")
    with tarfile.open(backup, "w:gz") as tar:
        for target in sorted({t for _, t, _ in edits}):
            if os.path.exists(target):
                tar.add(target)
    with open(os.path.join(work, "created.txt"), "w") as f:
        f.write("".join(t + "\n" for _, t in creates))
    for source, target in creates:
        with open(source, "rb") as src, open(target, "xb") as dst:
            dst.write(src.read())

    script = os.path.join(work, "write.args")
    with open(script, "w") as f:
        for source, target, args in edits:
            copy = [a for a in args if "+=" not in a]
            lines = (["-tagsFromFile", source, *copy] if copy else []) + \
                [a for a in args if "+=" in a] + [target, "-execute"]
            f.write("\n".join(lines) + "\n")
    r = subprocess.run(["exiftool", "-@", script, "-common_args", "-overwrite_original",
                        "-charset", "filename=utf8", "-m"], capture_output=True, text=True)
    errors = [line for line in r.stderr.splitlines() if line.startswith("Error")]
    print(f"made {r.stdout.count('1 image files updated')} of {len(edits)} additions; "
          f"created {len(creates)}; errors {len(errors)}; backup {backup}")
    if errors:
        sys.exit("\n".join(errors[:20]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(usage=__doc__.split("usage: ")[1])
    p.add_argument("root")
    p.add_argument("workdir")
    p.add_argument("--into", choices=["ext", "base"], required=True)
    p.add_argument("--apply", action="store_true")
    p.add_argument("--root-person", action="append", default=[])
    a = p.parse_args()
    ROOT_PEOPLE.update(a.root_person)
    main(a.root, a.workdir, a.into, a.apply)
