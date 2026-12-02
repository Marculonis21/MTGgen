# MTGgen

Machine Learning service study for generating custom MTG card art using
flow/diffusion models.

## Data preparation

Artwork comes from Scryfall's `unique_artwork` bulk export, one `art_crop` image per
illustration.

```
uv run mtggen-fetch --snapshot_id latest   # download bulk file + images, build manifest.jsonl
uv run mtggen-stats --snapshot_id <id>     # stats.json + figures in data/snapshots/<id>/stats/
```

A snapshot lives in `data/snapshots/<id>/` (`bulk/`, `images/`, `manifest.jsonl`, `stats/`).
The manifest has one record per illustration (name, type line, colors, layout, printing,
image path, width, height). Colors are the card's `colors` as MTG defines them, so lands are
colorless. Name, type and colors come from the face that holds the illustration. For adventure,
prepare and flip cards that is the front half.

### Training size

Training uses **one landscape size for every card**. The goal is to keep as much of the
original information as possible, so the size follows the source art. There are two candidates,
and the choice between them is made later, with the model architecture:

| Size | Ratio | Use when |
|---|---|---|
| **608×448** | 1.36 | The architecture accepts multiples of 16 or 32 (e.g. patch-based transformers). Loses the least. |
| **576×448** | 1.29 | The architecture needs multiples of 64 (e.g. UNets with several downsampling steps). Loses a few percent more to the crop. |

Chosen from the stats of the 2026-11-30 snapshot (57,059 artworks, `stats/stats.json`):

- **The art is small and landscape.** 78% is within ±5% of 1.37:1 and another 15.5% is near
  1.24:1. The most common sizes are 626×457 (59%), 616×452 and 571×460, and the median short
  side is 457 px. That also caps the useful resolution at about 600×450.
- **A square target is a poor fit.** A 512×512 crop would discard about 27% of a typical
  image, and only 7% of artworks are 512 px or more on the short side.
- **Both candidates stay close to native resolution.** Measured on the training set below
  (51,439 artworks), a typical 626×457 image is scaled by only 0.98, and the crop removes
  0.9% (608×448) or 6.1% (576×448) of its area at the median.
- **Almost nothing is enlarged.** 12.9% (576×448) and 15.9% (608×448) of artworks need any
  upscaling, mostly the 571-px-wide group by about 1.01×. Only 0.4–0.5% are enlarged by more
  than 1.1×.

| Target | Median scale | Upscaled | Upscaled > 1.1× | Crop lost, median | Crop lost, 95th pct |
|---|---|---|---|---|---|
| 512×384 | 0.84 | 0% | 0% | 2.7% | 7.1% |
| **576×448** | 0.98 | 12.9% | 0.4% | 6.1% | 6.7% |
| **608×448** | 0.98 | 15.9% | 0.5% | 0.9% | 8.5% |
| 640×448 | 1.02 | 94.9% | 12.8% | 4.1% | 13.1% |
| 640×480 | 1.05 | 96.3% | 12.9% | 2.7% | 7.1% |
| 704×512 | 1.12 | 97.7% | 96.1% | 0.4% | 9.7% |

Not chosen:

- **512×384** needs no upscaling, but it shrinks every typical image by about 16% (about 29%
  fewer pixels), so it throws away detail the source has.
- **640 wide and up** enlarges more than 95% of the artworks. The extra pixels are interpolated
  and carry no information.

Each image is prepared by scaling it so it covers the target (keeping its aspect ratio), then
cropping the target size from the center. It is not a square crop and it does not stretch the
image.

Filter for training: keep artworks with an aspect ratio of about **1.2–1.65**. That is 51,439 of
the 57,059 artworks (90%), or 95% of those that are not `art_series`. Portrait, near-square
and banner art would otherwise lose a third or more of the image to the crop. The manifest
itself is never changed: the filter is applied when the training set is built (the `width`,
`height` and `layout` fields are enough). Artworks that only exist on `art_series` cards (type
line `Card`) have no useful name or type and are also left out. The numbers in the table are
for that training set.
