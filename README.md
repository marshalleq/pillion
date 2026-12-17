# Pillion

**A sidecar tagger.** Fast, GPU-accelerated automatic tagging for large photo
libraries, written to **standard XMP sidecar files**. Your images are never
modified.

Like a Pillion passenger, it rides alongside your photos rather than inside
them.

## Why this exists

I keep a large photo library in [digiKam](https://www.digikam.org/). Finding
anything in it, including through digiKam 9's new natural-language "AI"
search, comes down to **tags**: the AI search doesn't look at the pictures, it
turns what you type into an ordinary search over tags, labels and dates. If a
photo has no `boat` tag, no search will find the boat.

digiKam can generate those tags itself, but on my machine (RTX 4090, 16-core
Ryzen) its built-in auto-tagger managed **about one image every five
seconds**. For a library of a few hundred thousand photos that's weeks of
scanning. Its models also know only 80 object types (YOLO) or ImageNet's oddly
specific 1,000 classes, and with digiKam's default settings it writes the tags
**into the image files**.

Pillion does the same job differently:

* **Around 20 images a second or more**: I measured 21–22 a second from local
  NVMe and about 20 a second straight off a NAS over 25 GbE, roughly a hundred
  times faster.
* **A much better model:** [RAM++](https://github.com/xinyu1205/recognize-anything)
  ("Recognize Anything Plus") knows 4,585 tags, including scenes and events
  (`sailboat`, `harbor`, `beach`, `sunset`, `wedding`, `snow`), not just
  objects.
* **Sidecars, not your images:** tags go into a standard `.xmp` file next to
  each photo. digiKam (and anything else that reads XMP sidecars) imports them
  from there, and the tags travel with the files.

I designed it around digiKam, so the advice in this README about tags (the
`ai/` hierarchy, which fields come first, sidecar naming, import settings) is
written from digiKam's point of view, and I've documented exactly how digiKam
handles metadata because the details matter. But nothing in the files is
digiKam-only: it's plain XMP, so other software that reads keyword sidecars
can search the same tags. See [Other applications](#other-applications) for
how each reads and writes them.

> **⚠ Back up your photo application's database, and your existing `.xmp`
> sidecars, before you do anything with this.** Importing tags into digiKam
> *replaces* what it holds for a photo. Get a setting wrong and you can lose
> people's names, face regions, ratings and more, across every computer that
> shares the database.
>
> **If your photos already have sidecars** (`IMG_1234.xmp` *or*
> `IMG_1234.CR2.xmp`), [read this before your first run](#-before-you-run-existing-sidecars).

> **Status:** early (0.1). It works end to end and I've run it against my own
> library, but it is new software: try it on a copy of a folder first, and
> read the [warnings](#warnings).

## Principles

* **Metadata lives beside the file.** Tags go into an XMP sidecar, never into
  the image and never directly into an application's database. Sidecars are
  portable: copy the folder and the tags come with it.
* **Never destroy anything.** Existing sidecars are merged, not replaced.
  Develop settings, ratings, labels and your own keywords are preserved.
* **Use open standards where they exist,** and say clearly where they don't.
* **Be fast enough for real libraries:** hundreds of thousands of photos,
  multi-hundred-megabyte scans and raw files, on network storage.

## Features

* **RAM++ Swin-L tagger** on the GPU (PyTorch: NVIDIA CUDA on Linux, Apple
  Metal on Apple Silicon Macs), 4,585 tags with per-tag calibrated thresholds.
* **Multi-resolution tagging.** RAM++ was trained on 384×384 px images.
  Pillion also runs the same weights natively at 1152×1152 px and fuses
  the results, so small objects (a leash, a street pole, a ceiling fan) are
  found without losing the overall scene. There is no tiling, so nothing is
  cut in half at a tile edge. See [Resolution](#resolution-and-accuracy).
* **Remembers what it suggested.** Every tag the tool adds is recorded in the
  sidecar. If you delete a tag in your photo manager, re-running the tagger,
  even with a newer model, will **not** add it back.
* **Records provenance.** Model, settings, date and per-tag confidence are
  stored in a small XMP namespace of their own, so machine tags can always be
  told apart from yours and re-tagged selectively later.
* **Fast decoding for every format:**
  * JPEG, PNG, TIFF, WebP, AVIF and JPEG 2000 via **libvips** with
    shrink-on-load. A 100 MB scan that contains a reduced-size copy decodes in
    about 30 ms, and a 600 MB TIFF without one streams through in constant
    memory.
  * Raw files (CR2, CR3, NEF, ARW, RAF, DNG, ORF, RW2 and others) via
    **LibRaw**. The embedded JPEG preview is used when it is big enough and
    **in colour**. Black-and-white previews, which cameras produce when
    shooting in a monochrome picture style, are detected, and the raw data is
    decoded instead so colour-dependent tags are still found.
  * HEIC/HEIF (phones, cameras) via **pillow-heif**.
  * PPM/PNM/BMP and misnamed files via Pillow as a fallback.
* **Parallel pipeline.** A pool of decode processes keeps the GPU busy, and
  sidecar writes run in separate threads.
* **Atomic, minimal writes.** ExifTool writes a temporary file and renames it
  into place, and a sidecar is only rewritten if something actually changed.
* **Resumable.** A small state file lets re-runs skip finished files in
  seconds, and interrupting a run is safe.
* **Live progress display** with images per second, tags added, failures,
  elapsed time, ETA and the latest photo's tags. When the output isn't a
  terminal (cron, logs) it prints a plain summary line every 10 seconds
  instead.
* **Dry-run mode** shows exactly what would be added.

## Requirements

* **Linux with an NVIDIA GPU** is what I develop and run it on. At least 8 GB
  of GPU memory is strongly recommended (12 GB or more for the default
  384+1152 mode).
* **macOS on Apple Silicon** (M1 or later) is supported through PyTorch's
  Metal (MPS) backend and picked automatically. It's newer and less tested
  than Linux; see [macOS](#macos) below.
* Windows is untested, though the code is portable Python.
* Without a GPU it falls back to the CPU, which works but manages well under
  one image a second. Intel Macs are CPU-only (PyTorch no longer publishes
  Intel Mac builds).
* [ExifTool](https://exiftool.org/) on the `PATH`. Fedora:
  `dnf install perl-Image-ExifTool`; Debian/Ubuntu:
  `apt install libimage-exiftool-perl`; macOS: `brew install exiftool`.
* [uv](https://docs.astral.sh/uv/) (or pip) and Python 3.12 or newer.

libvips, LibRaw and libheif come bundled in the Python wheels.

## Quick start

```bash
git clone https://github.com/marshalleq/pillion
cd pillion
uv sync

# see what it would do, without writing anything
uv run pillion --dry-run ~/Pictures/2019

# tag a folder (recursively)
uv run pillion ~/Pictures/2019
```

The first run downloads the RAM++ weights (about 3 GB) from Hugging Face.

### macOS

Install ExifTool and uv (`brew install exiftool uv`), then follow the same
steps. `uv sync` installs the standard PyTorch build, which includes Metal
support, instead of the CUDA one, and Pillion runs on the Apple GPU without any
extra options; the first log line says `on mps`. A few things differ from
Linux:

* **Speed.** Expect it to be many times slower than a recent NVIDIA card. On an
  M1 Pro (32 GB): `--scales 384` about 7.5 images a second, `--scales 384,768`
  about 1.8, and the default `384,1152` about 1.18 (on a real
  library run). The high-resolution passes are what cost the time.
  `torch.compile` is left off (it isn't a reliable win on Metal), and
  `--scales 384` makes a much quicker first pass.
* **Spare RAM needed.** Plan on about 12 GB free for the default settings. On an
  M1 Pro with 32 GB, a run at the default settings and the default batch of 4
  peaked at about 11 GB (about 4.6 GB resident, the rest GPU memory the Mac
  shares). The RAM++ weights alone are about 3 GB. I haven't measured
  `--scales 384` on its own, which should need less. Your other apps count too:
  if the Mac starts swapping, quit some, or lower `--batch-size` or `--scales`.
* **Memory.** The GPU shares the Mac's RAM, so the batch size defaults to 4
  here (16 elsewhere). At the default resolution a batch of 16 outgrew 32 GB
  and made the Mac swap heavily. A batch of 4 is no slower than 2, and 8 was
  slower still.
* **Unsupported operations** fall back to the CPU automatically
  (`PYTORCH_ENABLE_MPS_FALLBACK=1` is set for you) instead of failing.
* **One machine at a time.** If you share a library between a Mac and a Linux
  box, don't tag the same folders from both at once. Each machine keeps its own
  state file, so the second one re-reads files the first has finished. It
  leaves their sidecars untouched (nothing new to write), but it spends the
  time running the model again.
* **Your Pictures folder is safe to point it at.** Pillion never looks inside
  an Apple Photos library (any folder ending in `.photoslibrary`), which Photos
  manages itself, so you can tag everything else in one go:

  ```sh
  uv run pillion --dry-run ~/Pictures   # preview first
  uv run pillion ~/Pictures
  ```

  It also skips hidden folders, and `.git`, `@eaDir`, `#recycle`,
  `$RECYCLE.BIN`, `.Trash` and similar system folders.

### Common options

| Option | Meaning |
|---|---|
| `--dry-run` | Print what would be added; write nothing. |
| `--scales 384` | Fastest: a single 384 px pass, roughly 7× faster than the default. |
| `--scales 384,768` | Middle ground: finds some small objects, roughly 2× faster than the default. |
| `--scales 384,1152` | Default: best small-object recall. |
| `--threshold-scale 1.1` | Fewer, surer tags (multiplies RAM++'s per-tag thresholds). |
| `--exclude blanket,stand` | Never write these tags. |
| `--exclude-dir DIR` | Skip this folder and everything under it. Repeat for several (`--exclude-dir ~/Pictures/Scans --exclude-dir ~/Pictures/Exports`). |
| `--overrides my.txt` | Per-tag thresholds (`tag<TAB>threshold`), applied on top of the built-in ones. |
| `--root ai` | Parent tag for the hierarchy (default `ai`, giving `ai/sailboat`). Use `--root ''` for none. |
| `--sidecar-style ext\|base\|auto` | Sidecar file naming (default `ext`); see below. |
| `--lr-hierarchy` | Also write `lr:hierarchicalSubject` (see below). |
| `--workers N` | Decode processes (default: CPU threads minus 2). |
| `--compile yes\|no\|auto` | `torch.compile` the model: about 15 % faster after about a minute of warm-up (auto: runs of 2,000+ images, NVIDIA only). |
| `--device auto\|cuda\|mps\|cpu` | Where to run the model (auto: NVIDIA CUDA, then Apple Metal, then CPU). |
| `--force` | Re-tag files already marked done. |
| `--limit N` | Stop after N images (for testing). |
| `--no-progress` | Plain log lines instead of the live progress bar. |

Run `pillion --help` for everything.

**Stopping.** Press Ctrl-C once to stop cleanly: it writes the sidecars for
images already tagged, then exits within seconds. Press it a second time to quit
immediately. Either way it is safe, and a re-run carries on where it stopped.

## How the tags are stored

### Sidecar file name

Two naming conventions are in common use:

| Style | Example | Used by |
|---|---|---|
| `base` | `IMG_1234.xmp` | The **XMP specification** (Part 3: same name, `.xmp` extension), Adobe Lightroom and Bridge, Capture One |
| `ext` | `IMG_1234.CR2.xmp` | digiKam (default), darktable |

`base` is what the standard describes, but it has a known flaw: `IMG_1234.CR2`
and `IMG_1234.JPG` (raw+JPEG pairs, or a raw and its edited TIFF) share one
sidecar. `ext` avoids that.

The default is `ext`, matching digiKam and darktable. Use `--sidecar-style
base` if your other software expects `IMG_1234.xmp` (Lightroom, Bridge,
Capture One), or `--sidecar-style auto` to use whichever sidecar already
exists next to each image (preferring `ext`, creating `ext` when there is
none). When several images share one `base`-style sidecar, their tags are
merged into it; writes to the same sidecar are serialised, so nothing is lost.

### ⚠ Before you run: existing sidecars

**Back up your database and your sidecars first.**

Sidecars come in two namings, and Pillion can write either:

| Naming | `--sidecar-style` | digiKam's *"compatible with commercial programs"* |
|---|---|---|
| `IMG_1234.CR2.xmp` | `ext` (default) | unticked (default) |
| `IMG_1234.xmp` | `base` | ticked |

**Use the style your application already reads.** If you do, Pillion merges
into your existing sidecars and nothing below happens.

If you use the other one, Pillion creates a second sidecar and leaves the first
untouched, **and copies nothing from it**: a new sidecar is seeded from the
keywords inside the image only. Your people tags and face regions stay in the
old file. This applies in both directions. Then:

* **Importing Pillion's tags removes the names.** You switch digiKam to the new
  naming and reread metadata. A reread replaces, so people and face regions
  that exist only in the old files are removed from the database.
* **Two computers sharing one database undo each other.** If one has the
  option ticked and another does not, each decides that files the other
  recorded have changed. With *"Rescan file when files are modified"* on, a
  startup scan then replaces the tags: one side drops your new tags, the other
  drops your people. It also makes the scan very slow, because every such file
  is read again.

`--sidecar-style auto` does not protect you: where both files exist it writes
`IMG_1234.CR2.xmp`, and where neither exists it creates that one, whichever
your application reads.

**Do this first:**

1. Check that sidecar option on **every** computer that opens the database. It
   must be the same on all of them.
2. See which namings your folders already have, and run Pillion with the
   matching `--sidecar-style`.
3. If you want to change naming, or Pillion has already written the other one,
   [convert the folder](#converting-sidecars-between-naming-styles) with digiKam
   closed, before anything rereads the files.
4. Reread one album and check it before doing the whole library.

If it has already happened, stop digiKam on every computer and turn off
*"Scan for new items at startup"* and *"Rescan file when files are modified"*.
The names are still in your old sidecars: run the conversion, then reread.

### Converting sidecars between naming styles

`pillion-sidecars` converts a folder's sidecars from one naming style to the
other, in either direction, without touching your images:

| `--to` | Result | For |
|---|---|---|
| `ext` | `IMG_1234.CR2.xmp` | digiKam (default), darktable |
| `base` | `IMG_1234.xmp` | Adobe, Capture One and other "commercial" programs, and digiKam with *"compatible with commercial programs"* ticked |

Use it when you switch application or setting, or when Pillion and your
application ended up using different names.

**Steps**

1. Close your photo application on every computer, and back up its database.
2. Preview. This only reports and writes nothing:

   ```sh
   uv run pillion-sidecars /path/to/photos --to ext
   ```

   The last line says how many sidecars it read, how many it would add to, and
   how many new files it would create. Any conflicts are listed above it.
3. Apply:

   ```sh
   uv run pillion-sidecars /path/to/photos --to ext --apply
   ```

4. Make your application read the new names (for digiKam, tick or untick
   *"compatible with commercial programs"* to match `--to`), then reread
   metadata for one album and check it before doing the whole library.
5. Run it again with no `--apply`. It should say `0 additions` and `0 to create`.

**What it does**

* Copies everything the target is missing: people, face regions, every keyword,
  ratings, labels, captions, GPS and develop settings.
* Only adds. A value the target already has is kept. If the two files disagree,
  the report lists it as a conflict, so you can decide by hand.
* If the target file doesn't exist, it is created as a copy of the source.
* Leaves the old-style files where they are. Delete them yourself when you're
  happy, or leave them: the application ignores them.
* Saves the original of every sidecar it changes in `--backup-dir` (default
  `~/.pillion-backups/<date-time>`), so a re-run never overwrites an earlier
  backup. To undo, restore with `tar -xzf sidecars-before.tar.gz -C /` (the paths inside are absolute). Files it
  created are listed in `created.txt`; delete those to undo them.
* Needs ExifTool on the `PATH`, like the tagger.

**Going `--to base` takes more care.** A raw file and its JPEG (`a.CR2` and
`a.JPG`) each have their own `.ext` sidecar but share one `a.xmp`, so:

* Their sidecars are merged into one. The report lists each such file, and the
  keywords and people from both are combined.
* Where they disagree on a rating, label or caption, the first one converted
  wins. Check the conflict lines in the report.
* Per-file details such as orientation can differ between the raw and the JPEG,
  and only one can be kept.

Going back with `--to ext` later gives both files the same combined metadata.

### Fields written

| Field | Content | Why |
|---|---|---|
| `dc:subject` | `sailboat` | The standard XMP keyword field (Dublin Core). Flat, and read by practically everything. |
| `digiKam:TagsList` | `ai/sailboat` | Hierarchical tags. digiKam reads this field first (see [below](#how-digikam-reads-metadata)). |
| `lr:hierarchicalSubject` | `ai\|sailboat` | **Optional** (`--lr-hierarchy`). |
| `pillion:*` | provenance | Model, settings, date, the list of tags this tool has suggested, and their confidences. |

**On standards:** XMP itself is an ISO standard (ISO 16684-1), and
`dc:subject` is the standard place for keywords. **There is no standard field
for hierarchical keywords.** The two de facto fields are Adobe's
`lr:hierarchicalSubject` (read by Lightroom, darktable, digiKam, Capture One
and others) and digiKam's own `digiKam:TagsList`. Pillion always writes
`dc:subject`, writes `digiKam:TagsList` for the hierarchy because digiKam
gives it priority, and writes Adobe's field only if you ask for it. If a
sidecar already contains `lr:hierarchicalSubject`, that field is kept in step
so the fields don't disagree.

### Provenance namespace

Namespace URI `https://github.com/marshalleq/pillion/ns/1.0/`, prefix
`pillion`:

| Property | Example |
|---|---|
| `Model` | `ram_plus_swin_large_14m` |
| `Version` | `0.1.0` |
| `Settings` | `scales=384+1152;margin=0.05;threshold=1.0;max=30` |
| `TaggedAt` | `2026-12-13T17:07:33+00:00` |
| `Suggested` (bag) | every tag this tool has ever added to this photo |
| `Confidence` (bag) | `sailboat=0.931` and so on, for the latest run |

Applications that don't know the namespace leave it alone. Exiv2, the metadata
library digiKam uses, has been tested to preserve it when it rewrites a
sidecar.

### What happens on a re-run

For each photo the tool reads the sidecar and then:

1. Keeps everything that is already there.
2. Treats any tag in `Suggested` that is **missing from `TagsList` or
   `dc:subject`** as deleted by a person, and never adds it again.
3. Adds the new tags from this run, except deleted ones.
4. Leaves the file untouched if nothing changed. Its modification time is not
   bumped, so photo managers don't re-read it needlessly.

It **never removes** a tag, including its own earlier suggestions.

When it creates a **new** sidecar for an image whose file already contains
embedded keywords (for example because digiKam previously wrote tags into the
JPEG), those keywords are copied into the new sidecar first. Otherwise an
application that prefers sidecar keywords would stop seeing them.

## Using it with digiKam

Getting tags *into* digiKam is the part that needs care, so this section is
long. Everything here was checked against the digiKam 9.2.0 source code.
Settings are quoted as they appear in *Settings → Configure digiKam*.

### How digiKam reads metadata

* **digiKam keeps its own database** (SQLite or MySQL/MariaDB), and searches
  that, not your files. File metadata is something it imports from, and
  optionally writes back to.
* **It ignores sidecars unless told otherwise.** *Metadata → Sidecars → "Read
  from sidecar files"* is **off** by default. With it on, digiKam merges the
  sidecar over the image's own metadata, and treats a photo as changed when
  either the image or its sidecar is newer than its database record.
* **It looks for one sidecar name only:** `IMG_1234.CR2.xmp` by default, or
  `IMG_1234.xmp` if *"Sidecar file names are compatible with commercial
  programs"* is ticked. See [Sidecar naming in digiKam](#sidecar-naming-in-digikam).
* **Scans.** digiKam finds changes by scanning folders: at startup (*Miscellaneous
  → Behavior → "Scan for new items at startup"*), from *Tools → Maintenance*,
  or as they happen if *Collections → "Monitor the albums for external changes"*
  is on. With *"Fast scan (detects new, deleted and renamed items)"* it skips
  folders whose own modification time hasn't changed; creating or replacing a
  sidecar changes it, so folders Pillion has written to are always looked at.
* **New photos and known photos are treated differently.** This is the
  important one:
  * A photo digiKam has **never seen** is read in full, tags included.
  * For a photo **already in its database**, a changed sidecar is noticed, but
    with *Metadata → Behavior → "Rescan file when files are modified"* **off**
    (the default) digiKam only refreshes basic file information. **It does not
    read the tags**, so tags added to the sidecar never reach the database.
  * With that option **on**, or with *Album → "Reread Metadata From Files"*,
    *Item → "Reread Metadata From Selected Files"*, or *Tools → Maintenance →
    "Sync Metadata and Database"* set to *"From image metadata to database"*,
    digiKam does a **clean rescan**.
* **A clean rescan replaces; it doesn't add.** It first **removes** the
  photo's tags, rating, colour and pick labels, GPS position, captions, titles
  and face rectangles from the database (each one whose *"Write This
  Information to the Metadata"* box is ticked), then reads them back from the
  image and sidecar. Anything that existed only in the database is gone.
  digiKam's own tooltip puts it plainly: "information in the database will be
  overwritten with data from the files' metadata".
* **It reads only the first keyword field that has anything in it.** It tries
  `digiKam:TagsList`, then `lr:hierarchicalSubject`, then others including
  `dc:subject`, and stops at the first non-empty one, unless *Metadata →
  Advanced → "Read all metadata for tags"* is ticked. That's why Pillion
  keeps `TagsList` complete: when it creates `TagsList` in a sidecar that had
  keywords only in `dc:subject` or `lr:hierarchicalSubject`, it copies those
  in too.

### How digiKam writes metadata

* **It only writes what you tell it to.** Each kind of information has a box
  under *Metadata → Behavior → "Write This Information to the Metadata"*
  ("Image tags", rating, labels, faces and so on); all start **unticked**.
* **It writes the whole tag list, not just the change.** When you add or
  remove a tag, digiKam writes the photo's complete tag list from its
  database, **replacing** the keyword fields in the file. Any tag in the file
  that isn't in the database is removed. This is behind [warning 1](#warnings).
* **Immediately,** unless *"Use lazy synchronization"* is on, which queues
  writes until you apply them.
* **Where it writes** is set on *Metadata → Sidecars*:
  * *"Write to sidecar files"* unticked (the default): into the image file only.
  * *"Write to XMP sidecar for read-only item only"*: into the image file, and
    also into the sidecar if the image can't be written **or a sidecar already
    exists**. So once Pillion has created sidecars, this mode writes to both.
  * *"Write to XMP sidecar only"*: **recommended**; images are never touched.
  * *"Write to item and XMP Sidecar"*: both.
* **Raw files** are only written to if *"Write metadata to RAW files"* is
  ticked; otherwise their changes go to the sidecar.
* When digiKam writes a sidecar, fields it doesn't manage (such as
  Pillion's `pillion:*` provenance) are kept.

### Recommended digiKam settings

For metadata that lives beside the file:

* *Metadata → Sidecars:* tick **"Read from sidecar files"** and **"Write to
  sidecar files"**, and choose **"Write to XMP sidecar only"**.
* *Metadata → Behavior:* tick **"Image tags"**, and the other kinds of
  information you want kept in files (rating, labels, faces, captions…). Untick
  *"Update file modification timestamp when files are modified"* if you don't
  want image timestamps touched.
* Leave *"Use lazy synchronization"* off unless you specifically want it.

The point of ticking everything you care about is that **your files then
hold everything your database does**, which is what makes a clean rescan safe.

### Getting Pillion's tags into digiKam

**Photos digiKam hasn't seen yet** (new imports, a new collection): run
Pillion first, then let digiKam find them. Their tags come in with
everything else. Nothing else to do.

**Photos already in digiKam** need a clean rescan, which replaces their
database metadata with what's in the files. Do it like this:

1. **Close digiKam and run Pillion.**
2. **Back up the digiKam database.**
3. **Test on one album** that has hand-made tags, ratings, labels and faces:
   *Album → "Reread Metadata From Files"*. Check that nothing you made by hand
   is missing and that the `ai/` tags arrived.
4. If it's clean, import everything: *Tools → Maintenance → "Sync Metadata and
   Database"*, *"From image metadata to database"*, or tick *"Rescan file when
   files are modified"* and restart digiKam. (You can untick it again
   afterwards.)

If the test loses something, your database holds metadata your files don't.
The fix is to write the database out to the files **before** running
Pillion: *Tools → Maintenance → "Sync Metadata and Database"*, *"From
database to image metadata"*, with the recommended settings above. Doing it
*after* Pillion would replace Pillion's tags with the database's list (see
[warning 1](#warnings)).

**After the first import** the loop is simple: you edit tags in digiKam, it
writes the sidecar; you run Pillion on new photos before digiKam sees them,
or repeat the steps above for photos it already has.

### Sidecar naming in digiKam

digiKam reads and writes **one** naming style, chosen by *Metadata → Sidecars
→ "Sidecar file names are compatible with commercial programs"*:

* Unticked (default): `IMG_1234.CR2.xmp`.
* Ticked: `IMG_1234.xmp`, the XMP-specification and Adobe style.

If your library contains Lightroom-era `IMG_1234.xmp` files and this option is
off, digiKam is ignoring them. Turning it on makes digiKam read them, for
photos it already knows only through a clean rescan as described above, and
note the raw+JPEG sharing caveat above. Use `--sidecar-style` to match
whatever you choose.

### digiKam's own auto-tags

digiKam 9 has a built-in auto-tagger (*Tools → Maintenance*, auto-tags
assignment) using YOLO (80 object classes) or EfficientNet (ImageNet's 1,000
classes), and files its tags under `auto/`.

Pillion deliberately uses a different parent, `ai/`, for two reasons:

* **digiKam's auto-tagger can delete everything under `auto/`.** In its
  "Replace existing" mode, it removes every tag under `auto/` from each photo
  it processes before adding its own. If Pillion's tags lived there, one such
  run would wipe them, digiKam would write the removals to the sidecars, and
  Pillion would then (correctly, from its point of view) treat them as tags you
  deleted and never add them back.
* **Clean separation.** You can delete digiKam's `auto/` tree in one go
  without touching Pillion's tags, and it's always obvious which tool made a
  tag.

Use `--root` to choose another name. Note that digiKam's auto-tagger saves
tags through the normal metadata path, so it writes **into your image files**
unless the write mode is "Write to XMP sidecar only".

## Warnings

1. **⚠ Don't edit tags in digiKam on photos whose new tags it hasn't imported
   yet.** digiKam writes its complete tag list from its database, so editing a
   photo *after* Pillion wrote its sidecar but *before* digiKam imported it
   replaces Pillion's tags with digiKam's older list. Pillion then treats
   those tags as ones you deleted and won't add them back. Safe order: close
   digiKam, run Pillion, import ([see above](#getting-pillions-tags-into-digikam)),
   then edit. The same goes for any application that caches metadata and
   writes it back.
2. **⚠ Importing tags for photos digiKam already has can delete
   database-only metadata.** Its normal scan won't import them at all, and
   every way that does (a clean rescan) replaces the photo's tags, ratings,
   labels, GPS, captions and face rectangles with what's in the files. Back up
   the database and test one album first.
3. **⚠ By default digiKam ignores sidecars,** and when it writes, it writes
   into your image files. Change both on *Metadata → Sidecars* (see
   [Recommended digiKam settings](#recommended-digikam-settings)).
4. **⚠ digiKam reads only the first non-empty tag field.** A tool that writes
   only `dc:subject` into a sidecar that already has `digiKam:TagsList` is
   ignored by digiKam. Pillion keeps the fields consistent; other tools
   may not.
5. **⚠ Remove tags in digiKam, not by editing sidecars.** digiKam won't notice
   a removal made outside it until a clean rescan, which replaces everything
   else too (see 2). Removing a tag in digiKam updates the database and the
   sidecar together, and Pillion respects the removal.
6. **⚠ Nothing is copied from one sidecar naming to the other**, including
   people and face regions. See
   [before you run](#-before-you-run-existing-sidecars).
7. **⚠ Shared sidecars.** With `base`-style naming, `IMG_1.CR2` and
   `IMG_1.JPG` share `IMG_1.xmp`, so tags from both end up in one file.

## Resolution and accuracy

RAM++ uses a Swin-L image encoder trained on 384×384 px images. The whole
photo is squashed to that size, so a 6000 px-wide photo is reduced about 16×.

**How small is too small?** There's no exact rule for a tagger like RAM++, but
object-detection research gives a guide. The COCO benchmark calls objects
under 32×32 px "small", and detectors do markedly worse on them than on large
objects; below roughly 10–20 px recognition largely fails. As a rule of thumb,
an object needs to be **at least about 30–40 px** across in the model's input
to be tagged reliably:

| Model input | Object must span roughly |
|---|---|
| 384 px | 8–10 % of the image width or more |
| 1152 px | 3 % of the image width or more |

**What Pillion does.** Swin uses fixed 12×12 attention windows with
relative position bias, so the same weights run natively at any multiple of
384 px (768, 1152, 1536), with no retraining and no tiling. Swin also shifts
its windows between layers, so an object that straddles a window boundary is
still seen whole. In testing:

* At **1152 px** the model finds small things that 384 px misses: a leash, a
  puddle, a street pole, a ceiling fan, a cigarette.
* But it **loses scene-level and large-object tags** (`house`, `suburb`,
  `family photo`, once even a dog filling a third of the frame) and gains some
  false positives, because the model never saw objects at those scales during
  training.

So the default runs both and **fuses** them: a tag counts if the 384 px pass
finds it, or if the high-resolution pass finds it with a little extra
confidence (`--hires-margin`, default 0.05). This keeps the scene tags and
adds the clearly visible small details.

**Calibration status:** the margin was set by inspecting a few dozen photos,
not against a labelled benchmark. A proper evaluation (for example on
OpenImages) is on the roadmap. Until then, `--scales 384` behaves like
upstream RAM++ (apart from the threshold override below).

**Known RAM++ quirk:** `blanket` fires on many unrelated photos, so its
threshold is raised to 0.92 in `data/tag_overrides.txt`.

## Performance

Measured on my Linux machine, an RTX 4090 with a Ryzen 9 9950X3D (16 cores),
PyTorch 2.11, fp16. I haven't benchmarked Apple Silicon yet; numbers from M-series
Macs are welcome.

| Stage | Throughput |
|---|---|
| RAM++ at 384 px | ~170 images/s (~190 with `--compile`) |
| RAM++ at 1152 px | ~23 images/s (~27 with `--compile`) |
| Default (384 + 1152), end to end, JPEGs on local NVMe | ~21–22 images/s steady state (with `--compile`) |
| Default, end to end, raw/JPEG over NFS (25 GbE, ZFS raidz) | ~16–20 images/s |
| JPEG decode to 1152 px | ~50 ms per image per core |
| Raw with colour preview | ~25 ms |
| Raw needing a full decode (monochrome preview) | ~300 ms |
| 100–190 MB scanner TIFF containing a reduced-size copy | ~30 ms |
| 612 MB TIFF without one | ~1.7 s (local NVMe) |

In the default mode **the GPU is the bottleneck**, not decoding; the CPUs sit
partly idle. That's also why GPU image decoding (nvJPEG, nvImageCodec) isn't
used: it would take GPU time away from the model. With `--scales 384` the
balance flips and decoding and storage become the limit.

Rough planning numbers: the default mode handles about 60,000–70,000 photos an
hour, `--scales 384,768` about twice that, and `--scales 384` five to seven
times that, until storage becomes the limit.

### Smaller machines

Most people don't have a 4090, and Pillion doesn't need one:

* **GPU memory:** the default mode at `--batch-size 16` uses about 11 GB
  on the GPU. On a 12–16 GB card use `--batch-size 8`; on 8 GB use
  `--batch-size 4`, or `--scales 384`, which needs far less.
* **Older or mid-range GPUs:** throughput scales roughly with the card's
  half-precision (fp16) speed, so a mid-range current card might manage a
  quarter to a half of the 4090 figures. That's still many times faster than
  digiKam's built-in tagger.
* **No GPU:** it runs on the CPU, but expect well under one image a second at
  the default scales. Use `--scales 384` and let it run overnight, or run it on
  a machine with a GPU against the same network share.
* **Apple Silicon:** see [macOS](#macos).

I'm measuring these on other hardware I have; numbers will go here:

| Machine | `--scales 384` | Default (384 + 1152) |
|---|---|---|
| RTX 4090, Ryzen 9 9950X3D | ~170 images/s | ~21–22 images/s |
| RTX 5060 Ti 16 GB, Threadripper 2950X | to be measured | to be measured |
| Apple M1 Pro, 32 GB | to be measured | to be measured |
| Ryzen 7 5800X, no GPU | to be measured | to be measured |

To measure your own: `pillion --dry-run --no-state --limit 500 /some/folder`
prints images per second at the end without writing anything. Results from
other hardware are very welcome.

### Getting the best speed

* **Choose the scales for the job:** `--scales 384` for a quick first pass, the
  default for the best tags.
* **`--compile`** is switched on automatically for runs of 2,000+ images on
  NVIDIA GPUs (you'll see "compiling it" in the first lines); use
  `--compile yes` to force it for smaller runs.
* **Workers:** the default (CPU threads minus 2) suits most machines. If GPU
  utilisation (`nvidia-smi`) drops well below 90 % during a run, decoding or
  storage is the limit; more workers only help when the CPUs are what's
  limiting.
* **Batch size:** 16 suits a 24 GB GPU at 1152 px. Reduce it if you run out of
  memory; `--scales 384` can use 64.
* **Keep the state file** (default
  `~/.local/state/pillion/state.sqlite`) so re-runs skip finished files
  without touching the network.

## Storage and network tuning

Large photo libraries often live on a NAS, and network storage is usually the
first thing to limit any tool that reads every file. The advice below is
general good practice; the one measured result is marked as such.

### What actually gets read

* **JPEG, HEIC, PNG:** the whole file (they are small).
* **Raw files:** usually only the header and embedded preview, a few MB of a
  25–60 MB file. A monochrome preview forces a full read.
* **TIFF:** only the reduced-resolution copy if the file has one (many
  scanner and Lightroom TIFFs do), otherwise the whole file, sequentially.
* **Sidecars:** read and written. Each is small but there are many, so
  metadata latency matters.

### Linux NFS client

Mount options (NFS 4.2):

```
vers=4.2,rsize=1048576,wsize=1048576,hard,noatime,nconnect=8
```

* `rsize/wsize=1M`: the largest request size, so fewer round trips.
* `nconnect=8` (kernel 5.3+): several TCP connections per mount, which helps
  on fast links where one connection can't fill the pipe.
* `hard`: never return I/O errors to applications on a network blip.
* `noatime`: no access-time updates.

All mounts from the same server share one client connection, so `nconnect`
only takes effect when *every* mount from that server is unmounted and
remounted. Set it on all of them, and the simplest way to apply it is a
reboot.

**Raise read-ahead. This one matters a lot.** Modern kernels default NFS
read-ahead to 128 KB regardless of `rsize`. With a 1 MB `rsize`, every read is
chopped into 128 KB requests, each paying a full round trip and each too small
for the server to recognise as sequential. *Measured on my 25 GbE link to a ZFS
raidz pool of hard disks:* raising read-ahead to 15 MB increased the average
read size from 106 KB to 447 KB and **cut average read latency from 10.7 ms to
1.3 ms**, and the disks stopped seeking.

```bash
# find the backing-device id of the mount and raise read-ahead to 15 MB
bdi=$(awk '$5=="/mnt/photos"{print $3}' /proc/self/mountinfo)
echo 15360 | sudo tee /sys/class/bdi/$bdi/read_ahead_kb
```

This doesn't survive a reboot or remount. To make it permanent, use a systemd
oneshot unit ordered after `remote-fs.target` that does the same for every
`nfs4` mount. A udev rule on `SUBSYSTEM=="bdi"` would also hit local disks,
where 15 MB of read-ahead isn't wanted. Check the effect in
`/proc/self/mountstats`: the average read size (bytes divided by ops on the
`READ:` line) should rise towards `rsize`.

### Copying and moving files on the server

NFS 4.2 has a server-side `COPY` operation, used automatically by
`cp` and anything else that calls `copy_file_range()`: the data never crosses
the network. Moving or renaming within one export has always happened on the
server. If the server's filesystem supports block cloning (OpenZFS 2.2+ with
the `block_cloning` pool feature, Btrfs, XFS with reflink), a server-side copy
within the same pool becomes a near-instant clone that uses no extra space.
On OpenZFS, check `zpool get feature@block_cloning <pool>`; on some versions
block cloning also needs the `zfs_bclone_enabled` module parameter.

### NFS directory delegations (upcoming)

Directory delegations let a client cache a directory's contents and be told
by the server when it changes, instead of re-reading it, which suits tools
that scan large folder trees. Server-side support for Linux nfsd was under
review in 2026 ([LWN](https://lwn.net/Articles/1023521/)). It needs support in
both the client and server kernels; check your kernel's release notes before
relying on it.

### NFS server (export)

* In `/etc/exports`, use `rw,no_subtree_check`. `async` makes many small
  sidecar writes much faster but can lose the most recent writes if the server
  crashes; weigh that against your backups. `sync` is the safe default.
* Give `nfsd` enough threads for parallel clients (`threads=` in
  `/etc/nfs.conf`, for example 16–64 on a busy server).

### ZFS (server side)

* `recordsize=1M` on the photo dataset, so large files are read in large
  blocks. Set it before copying data in; it applies to new writes.
* `atime=off`, `xattr=sa`, `compression=lz4`. Photos don't compress, but
  sidecars and metadata do, and lz4 costs almost nothing.
* A **special vdev** (mirrored SSDs) with `special_small_blocks=64K` puts
  metadata and small files, including every `.xmp` sidecar, on flash. On
  hard-disk pools this greatly speeds up directory scans and sidecar reads and
  writes.
* Plenty of RAM for the ARC helps repeated scans. L2ARC helps less than a
  special vdev for this workload.

### SMB (Samba server, Linux and macOS clients)

* **Protocol:** SMB3 (`server min protocol = SMB3` if all your clients allow
  it).
* **Directory leases:** the client caches a folder's listing and the server
  tells it when the folder changes, so listing the same folder again needs no
  round trips at all. Samba 4.22+ supports this with
  `smb3 directory leases = yes`; the Linux client supports it (kernel 6.17
  added the `max_cached_dirs` mount option and the `dir_cache_timeout` module
  parameter). If listings ever fail to show changes made directly on the
  server, try turning directory leases off; stale-cache fixes were still
  landing in 2026.
* **Server-side copy:** SMB3 copy offload keeps copies on the server (Linux
  client: also between different mounts of the same server, since kernel
  6.17). Combined with block cloning on the server's filesystem (see above),
  copies within a pool are near-instant.
* **Multichannel:** `server multi channel support = yes` (Samba 4.15+). Linux
  clients mount with `multichannel,max_channels=4`; macOS uses multichannel
  automatically when the server offers it.
* **Signing costs throughput.** macOS clients sign by default. On a trusted
  LAN, `server signing = disabled` on the server and `signing_required=no` in
  `/etc/nsmb.conf` on the Mac can remove a large bottleneck. Understand the
  security trade-off first.
* **Large I/O:** Linux CIFS mounts negotiate up to 4 MB `rsize/wsize` with
  SMB3 (check with `mount`). On the server, set `use sendfile = yes`,
  `aio read size = 1` and `aio write size = 1`.
* **macOS clients:** `vfs objects = fruit streams_xattr` with
  `fruit:metadata = stream` and `fruit:posix_rename = yes`.

### Network

* **Jumbo frames** (MTU 9000) end to end (NIC, switch, server) reduce CPU
  overhead per byte on 10 GbE and faster links. Every device on the path must
  agree, or you get mysterious stalls.
* On 10/25 GbE, make sure the NIC uses multiple queues (RSS) and that the link
  doesn't share a congested switch uplink.
* **Slower links:** see [Slower networks](#slower-networks-1-gbe-25-gbe-and-wi-fi)
  above.

### Slower networks: 1 GbE, 2.5 GbE and Wi-Fi

For most people the network is 1 GbE, 2.5 GbE (common on newer PCs, Macs and
NAS boxes) or Wi-Fi. What matters is how many bytes each image costs, which I
measured on my library:

| File | Bytes read per image |
|---|---|
| Phone or camera JPEG | the whole file, typically 2–10 MB |
| Raw (CR2, CR3, NEF …) with a colour preview | about a quarter to a third of the file: ~2 MB for CR3, ~7 MB for CR2 |
| DNG, PNG | the whole file |
| Scanner TIFF | the whole file unless it has a reduced-size copy; 25–130 MB in my scans |

Divide what the link can really deliver by those sizes to get the most images
a second the network allows:

| Link | Real throughput | JPEG (~5 MB) | Raw (~7 MB read) | Scan TIFF (~100 MB) |
|---|---|---|---|---|
| Wi-Fi 5 | ~30–50 MB/s | ~6–10/s | ~4–7/s | ~0.3–0.5/s |
| Wi-Fi 6/6E, good signal | ~60–100 MB/s | ~12–20/s | ~9–14/s | ~0.6–1/s |
| 1 GbE | ~110 MB/s | ~22/s | ~16/s | ~1/s |
| 2.5 GbE | ~280 MB/s | ~56/s | ~40/s | ~2.8/s |
| 10 GbE | ~1,100 MB/s | ~220/s | ~160/s | ~11/s |

(These are network ceilings. The overall speed is the lower of this and what
your GPU manages: ~22 images/s for a 4090 in the default mode.)

What that means in practice:

* **2.5 GbE is plenty for photos** in the default mode; only large scans are
  limited by the network.
* **1 GbE** keeps up with a fast GPU for JPEG and raw in the default mode, but
  `--scales 384` will be network-bound, and scans crawl. Tag scan folders
  overnight, or run Pillion on the NAS.
* **Wi-Fi works**, just slower and less predictably. Use a wired connection for
  the first big run if you can, and keep Wi-Fi for topping up new photos.
* **Read-ahead** (see [Linux NFS client](#linux-nfs-client)): the large value
  I use helps big sequential files on a fast link. For a mostly-raw library on
  1 GbE or Wi-Fi it may fetch more than Pillion needs, since only part of each
  raw file is read. Compare a few MB against 15 MB with a `--dry-run --limit
  500` before settling on it.
* **Fastest of all: run it where the files are.** A NAS with a GPU, or a
  desktop with the library on a local disk, takes the network out of the
  picture entirely.

### Rule of thumb

Watch three numbers during a run: GPU utilisation (`nvidia-smi`), CPU idle
(`top`) and network throughput (`nload`, `iftop`). Whichever saturates first is
your bottleneck; tune that and nothing else.

## Other applications

Pillion was built for digiKam, but it writes plain XMP that any program can
read. What decides whether another application picks the tags up is:

1. **Does it read sidecars at all,** and for which file types?
2. **Which sidecar name does it look for:** `IMG_1234.CR2.xmp` (`ext`, the
   default) or `IMG_1234.xmp` (`base`)? See [Sidecar file name](#sidecar-file-name).
3. **Which keyword field does it read:** flat `dc:subject` (always written),
   digiKam's `digiKam:TagsList` (always written), or Adobe's
   `lr:hierarchicalSubject` (written with `--lr-hierarchy`)?
4. **Does it write the sidecar back,** and if so does it keep fields it doesn't
   know about? Pillion itself always merges and preserves everything already
   in a sidecar, but other programs may not.

Here's what I know so far. Only digiKam is tested by me; the rest comes from
each project's documentation or user reports, so try it on a copy first.

| Application | Reads Pillion's tags? | Use | Notes |
|---|---|---|---|
| **digiKam** | Yes, tested | defaults | Reads `digiKam:TagsList` first, so tags arrive as `ai/…`. Everything in [Using it with digiKam](#using-it-with-digikam) applies. |
| **Immich** | Yes, documented | defaults | Reads `digiKam:TagsList`, then `lr:hierarchicalSubject`, then keywords, using the first one present, so tags arrive as hierarchical `ai/…` tags. Prefers `IMG_1234.jpg.xmp`. Rerun its metadata extraction job after tagging. Immich can also write sidecars when you edit tags in it, so check how that's configured for your library. |
| **darktable** | Should, untested | `ext` or `base` | darktable's own sidecars use the same `ext` name, so it will treat Pillion's file as its own and also write its edit history into it. With `--sidecar-style base` darktable instead imports `IMG_1234.xmp` once as a foreign sidecar and never writes to it; add `--lr-hierarchy`, because darktable takes the hierarchy from `lr:hierarchicalSubject` and otherwise falls back to the flat keywords. |
| **PhotoPrism** | Partly, documented | defaults | Reads `dc:subject` from sidecars into its searchable subject/keywords. Its XMP reader handles a limited set of fields and doesn't use the hierarchy. |
| **Lightroom Classic** | Raw files only | `base` + `--lr-hierarchy` | Only reads sidecars for raw files, named `IMG_1234.xmp`. For JPEG, TIFF and DNG it reads metadata from inside the file, which Pillion never touches. Use *Metadata → Read Metadata from Files*. |
| **Capture One** | Should, untested | `base` | Documents reading `.xmp` sidecars (keywords included); see its *Auto Sync Sidecar XMP* preference. |
| **XnView MP** | Unreliable | – | Users report it doesn't pick up keywords from sidecars it didn't write, apart from via *View → Update database from files*. |
| **Anything using ExifTool or Exiv2** | Yes | any | Both read and write all of these fields, including Pillion's own namespace. |

Reports for other applications (and corrections) are very welcome.

## Roadmap

* **Watch mode in a Docker image,** so new photos are tagged as they arrive,
  running on the NAS or any machine with a GPU, with the model either in the
  container or behind a model router (e.g. LiteLLM).
* **Portable state:** a config file with a configurable state-database
  location, library-relative paths, and rebuilding state from existing
  sidecars, so work done on one machine is never redone on another.
* **Optional remote models** through an OpenAI-compatible endpoint (LiteLLM,
  Ollama, vLLM), so a vision-language model elsewhere on the network can add
  captions or extra tags.

Design notes for these are in [docs/design-docker-and-routing.md](docs/design-docker-and-routing.md).
* Calibrate the multi-resolution fusion against a labelled benchmark.
* Optional natural-language captions (`dc:description`) from a vision-language
  model.
* TensorRT / fp8 inference.
* Video keyframes.
* Propose the sidecar-first workflow and the provenance namespace to the
  digiKam developers.

## Licence and credits

Apache License 2.0; see `LICENSE` and `NOTICE`. Pillion includes a
modified copy of the RAM++ inference code (Apache-2.0) and its Swin Transformer
(MIT, Microsoft). The RAM++ weights are downloaded from Hugging Face
(Apache-2.0).

RAM++: Huang, X. et al., *Open-Set Image Tagging with Multi-Grained Text
Supervision*, [arXiv:2310.15200](https://arxiv.org/abs/2310.15200).
