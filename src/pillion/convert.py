#!/usr/bin/env python3
"""Convert a folder's XMP sidecars between the two naming styles. Adds only, never overwrites.

  pillion-sidecars FOLDER --to ext     photo.xmp      -> photo.CR2.xmp  (digiKam, darktable)
  pillion-sidecars FOLDER --to base    photo.CR2.xmp  -> photo.xmp      (Adobe, Capture One, "commercial")

Copies everything missing from the other style's sidecar: people, face regions, every keyword, ratings,
labels, captions, GPS, develop settings. A value the target already has is kept, and where the two
differ it is listed as a conflict. Without --apply it only reports. Originals of every changed
sidecar are saved to --backup-dir. Needs ExifTool. Close your photo application and back up its
database first.
"""
import argparse, collections, json, os, pathlib, subprocess, sys, tarfile, time

# Fields people logic or the keyword union handles; the generic copy leaves them alone.
HANDLED = ("TagsList", "HierarchicalSubject", "Subject", "RegionInfo", "RegionInfoMP", "Orientation",
           "XMPToolkit", "SourceFile",
           "SensitivityType", "RecommendedExposureIndex")  # ExifTool reads these from XMP but cannot write them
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
    return [one_line(t) for t in tags]


def extras(base_full, ext_full):
    """Properties base has and ext lacks, as exiftool tag names (group included)."""
    return [k for k in base_full if k not in ext_full and k.rsplit(":", 1)[-1] not in HANDLED]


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
    for kw in map(one_line, as_list(base.get("Subject"))):
        if kw not in as_list(ext.get("Subject")) and f"-XMP-dc:Subject+={kw}" not in args:
            args.append(f"-XMP-dc:Subject+={kw}")
    return args


def read(paths, work, fields=READ):
    out = {}
    listing = os.path.join(work, "read.args")
    for i in range(0, len(paths), 2000):
        with open(listing, "w") as f:
            f.write("\n".join(paths[i:i + 2000]) + "\n")
        r = subprocess.run(["exiftool", "-j", "-struct", "-charset", "filename=utf8", *fields,
                            "-@", listing], capture_output=True, text=True)
        got = json.loads(r.stdout or "[]")
        if len(got) != len(paths[i:i + 2000]):
            sys.exit(f"read {len(got)} of {len(paths[i:i + 2000])} sidecars:\n{r.stderr[:2000]}")
        out.update({d["SourceFile"]: d for d in got})
        print(f"  read {len(out)}/{len(paths)}", file=sys.stderr)
    return out


def convert(root, work, into, apply):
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
    found = sorted({p for pair in pairs for p in pair if os.path.exists(p)})
    meta = read(found, work)
    full = read(found, work, ["-G1", "-XMP:all"])

    edits, creates, conflicts, count = [], [], [], collections.Counter()
    shared = collections.Counter(t for _, t in pairs)
    for source, target in sorted(pairs):
        s = meta[source]
        if target not in meta:
            if full[source]:
                creates.append((source, target))
                meta[target] = dict(s)
            continue
        args = changes(s, meta[target])
        more = extras(full[source], full[target])
        for k in full[source]:
            if k in full[target] and full[source][k] != full[target][k] and k.rsplit(":", 1)[-1] not in HANDLED:
                conflicts.append((target, k))
        if args or more:
            edits.append((source, target, args, more))
            count["gain other fields"] += bool(more)
            count["gain regions"] += any(a in ("-XMP-mwg-rs:RegionInfo", "-XMP-MP:RegionInfoMP") for a in args)
            count["gain people tags"] += any("TagsList+=" in a for a in args)
            # A raw and its JPEG share one photo.xmp, so the next source must see what this one adds.
            t = meta[target] = dict(meta[target])
            t.update({f: s[f] for f in ("RegionInfo", "RegionInfoMP", "Orientation") if f in s and f not in t})
            t["TagsList"] = as_list(t.get("TagsList")) + people(s)
            t["Subject"] = as_list(t.get("Subject")) + as_list(s.get("Subject"))
            full[target] = {**full[target], **{k: full[source][k] for k in more}}
    print(f"{len(pairs)} sidecars to copy from; {len(edits)} additions ({dict(count)}); "
          f"{len(creates)} to create")
    for target, k in conflicts[:20]:
        print(f"  conflict (kept the existing value): {target}: {k}")
    if len(conflicts) > 20:
        print(f"  ... and {len(conflicts) - 20} more conflicts")
    for t in sorted(t for t, n in shared.items() if n > 1):
        print(f"  merged several sidecars into one: {t}")
    if not apply or not (edits or creates):
        return

    backup = os.path.join(work, "sidecars-before.tar.gz")
    if os.path.exists(backup):
        sys.exit(f"{backup} exists; move it aside so the first backup is not overwritten")
    with tarfile.open(backup, "w:gz") as tar:
        for target in sorted({t for _, t, _, _ in edits}):
            if os.path.exists(target):
                tar.add(target)
    with open(os.path.join(work, "created.txt"), "w") as f:
        f.write("".join(t + "\n" for _, t in creates))
    for source, target in creates:
        with open(source, "rb") as src, open(target, "xb") as dst:
            dst.write(src.read())

    script = os.path.join(work, "write.args")
    with open(script, "w") as f:
        for source, target, args, more in edits:
            copy = [a for a in args if "+=" not in a]
            lines = (["-tagsFromFile", source, *copy] if copy else []) + \
                [a for a in args if "+=" in a] + [target, "-execute"]
            f.write("\n".join(lines) + "\n")
            if more:  # -wm cg: create missing properties only, never overwrite one that exists
                f.write("\n".join(["-wm", "cg", "-tagsFromFile", source, *[f"-{k}" for k in more],
                                    target, "-execute"]) + "\n")
    r = subprocess.run(["exiftool", "-@", script, "-common_args", "-overwrite_original",
                        "-charset", "filename=utf8", "-m"], capture_output=True, text=True)
    errors = [line for line in r.stderr.splitlines() if line.startswith("Error")]
    print(f"made {r.stdout.count('1 image files updated')} of {len(edits)} additions (more than one write each when copying other properties); "
          f"created {len(creates)}; errors {len(errors)}; backup {backup}")
    if errors:
        sys.exit("\n".join(errors[:20]))


def main(argv=None):
    p = argparse.ArgumentParser(prog="pillion-sidecars", usage="%(prog)s FOLDER --to {ext,base} [--apply]",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("folder", type=pathlib.Path)
    p.add_argument("--to", dest="into", choices=["ext", "base"], required=True,
                   help="ext: photo.CR2.xmp (digiKam, darktable); base: photo.xmp (Adobe, Capture One)")
    p.add_argument("--apply", action="store_true", help="write the changes (default: only report)")
    p.add_argument("--backup-dir", type=pathlib.Path,
                   default=pathlib.Path.home() / ".pillion-backups" / time.strftime("%Y%m%d-%H%M%S"),
                   help="where originals of changed sidecars are saved (default: %(default)s)")
    a = p.parse_args(argv)
    convert(str(a.folder), str(a.backup_dir), a.into, a.apply)


if __name__ == "__main__":
    main()
