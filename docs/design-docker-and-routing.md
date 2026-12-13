# Design notes: Docker, model routing and portable state

Status: **concept only**, nothing here is built yet. These are notes so the
decisions don't get lost.

## 1. Docker image with a watch mode

Run Pillion as a long-lived container (typically on the NAS, next to the
files) that tags new photos as they arrive, instead of a one-off command.

## 2. Where the model runs: local or router

One tagger, two places the model can live, chosen in config:

* **Local:** the container runs RAM++ on its own GPU (or CPU), exactly as the
  command-line tool does today.
* **Router:** the container holds no model. It sends images to an endpoint
  behind a model router (e.g. LiteLLM), and the router decides which machine
  runs it, with load-balancing and fallback across GPU hosts. The *same*
  model and code would be served there; we download the same weights and put
  them behind the router.

Things to settle later:

* **A router only forwards.** RAM++ still needs a small serving process (same
  model, thresholds and multi-scale fusion as the CLI) that the router points
  at.
* **Interface.** RAM++ is a tagger, not a chat or embedding model. Either give
  it a chat-completions-shaped API (image in, JSON tags out) so a router like
  LiteLLM can route, balance and fall back on it like any other model, or use
  a non-LLM serving standard (Triton, KServe's open inference protocol) via
  pass-through, at the cost of most routing features.
* **Bandwidth improves.** The client decodes next to the files and sends one
  resized image (1152 px, ~300 KB as JPEG; the server derives 384 px) rather
  than reading 7–100 MB originals over the network. Good for 1 GbE and Wi-Fi.
* **Identical results.** The server must apply the same thresholds and
  fusion and report its model and settings, which already go into each
  sidecar's `pillion:Model` / `pillion:Settings`.
* **Batching.** Throughput depends on batches of ~16; a server shared by
  several clients needs dynamic batching.

## 3. Portable memory of what's been done

A container (or another machine) shouldn't redo work done elsewhere. Two
layers:

* **The sidecars are the source of truth, and they travel with the photos.**
  Each records `pillion:Model`, `pillion:Settings`, `pillion:TaggedAt` and
  `pillion:Suggested`. Any machine can tell from the sidecar alone that a
  photo is done (and with which settings) without running the model.
* **The state database is only an accelerator,** so re-runs don't open every
  sidecar. Today it's per machine (`~/.local/state/pillion/state.sqlite`).

What's needed, in both the local and Docker cases:

* **A config file** (e.g. `~/.config/pillion/config.toml`, or `/config` in
  the container) holding defaults, the model location (local or router
  endpoint) and the **state database location**, so it can live on shared
  storage or a mounted volume.
* **Paths relative to a library root,** not absolute. The same photo is
  `/Volumes/pictures/...` here, `/photos/...` in a container and something
  else on a Mac. Store entries relative to a configured root (plus size and
  mtime) so one database works from every machine.
* **Rebuild from sidecars:** a command that fills a fresh state database by
  reading existing sidecars only (cheap, no GPU), so a new container or
  machine can catch up without sharing a database at all.
* **Concurrency:** if a database is shared, writers on different machines
  must not corrupt it (SQLite over NFS is risky). Rebuild-from-sidecars or
  a per-machine database plus rebuild sidesteps this.

## 4. Ongoing use with digiKam (watch mode)

The first import of an existing library is the hard case: digiKam only
reads tags from a sidecar in full for photos it has never seen, and for photos
it already has, every import is a clean rescan that replaces database
metadata with the files'. For ongoing use it gets much simpler:

* **Tag before digiKam sees the photo.** Watch a staging/inbox folder, tag
  photos as they land, then move them into the library (by hand or by a
  rule once tagged). digiKam reads new photos in full, so the tags arrive with
  no import step. This should be the default watch-mode workflow.
* **Photos already in digiKam.** Once digiKam writes everything to sidecars
  ("Write to XMP sidecar only" with the information boxes ticked), the files
  hold everything the database does, so a clean rescan loses nothing. Then
  "Rescan file when files are modified" can stay on permanently and digiKam
  picks up Pillion's changes at each startup.
* **No live pickup over the network.** digiKam's album monitoring relies on
  local file-change notifications, which don't fire on a client when another
  machine (e.g. a container on the NAS) writes the file. Changes arrive at
  the next startup scan or a manual maintenance sync.
* **Open: edit-order guard.** If the user edits a photo in digiKam after
  Pillion wrote its sidecar but before digiKam re-read it, digiKam writes
  its older tag list over Pillion's. Pillion can't tell that from a
  deliberate deletion. A possible heuristic: if *every* tag Pillion
  suggested disappeared at once while other tags remain, treat it as an
  overwrite and restore, or flag it. Needs thought before building.
* **Two digiKam instances on one replicated database** (e.g. Linux and Mac):
  whichever starts first does the rescan and replication carries it across.
  Untested.
