# Known issues

## A sidecar that already exists can hide the photo's own keywords

**Status:** fixed for new runs. Libraries already tagged by 0.1.0 still need the
repair pass below.

Pillion reads the keywords inside an image only when it *creates* a sidecar
(`pipeline.py`, the `embedded = ...` line). If a sidecar already exists but has
no keyword fields (darktable writes such sidecars), Pillion adds
`digiKam:TagsList` containing only its own tags. digiKam reads the sidecar's
list in place of the image's, so keywords stored only in the image, including
people's names, disappear on the next metadata reread.

**Fix (done):** the first time Pillion touches a sidecar, take any keyword field the
sidecar lacks from the image.

**Still open:** a repair pass for libraries already tagged by 0.1.0. The fix
alone does not revisit them: copy each image's missing `TagsList` entries and
face regions into its existing sidecar.
