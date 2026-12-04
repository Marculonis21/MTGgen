"""The training data: which Artworks are used and how each image is prepared.

Shared by every later stage (captioning, training) so they all see the same
Artworks and the same pixels. The manifest is only read, never changed: the
training filter is applied here, when records are loaded.

    build_dataset: manifest -> training filter -> one shuffle (seed)
                   -> holdout split -> caption join + filter -> sample -> ArtworkDataset(s)

The functions decide *which* Artworks are used; `ArtworkDataset` decides *how*
each one is loaded, for a torch DataLoader. Stages call `build_dataset`; the
other functions are its steps.

Every random choice comes from one shuffle of all training Artworks: the holdout
is its head, and `sample` takes the next ones in that order.
"""

import json
import random
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypedDict

from PIL import Image, ImageOps
from torch.utils.data import Dataset

# Training filter (README, "Training size"): portrait, near-square and banner art
# would lose a third or more of the image to the crop.
MIN_ASPECT = 1.2
MAX_ASPECT = 1.65

# The training size is not final yet (608×448 or 576×448); 608×448 loses the least.
DEFAULT_SIZE = (608, 448)

DEFAULT_SEED = 42
HOLDOUT_SIZE = 500


def load_manifest(snapshot: Path) -> list[dict[str, Any]]:
    assert (snapshot / "manifest.jsonl").exists(), "Snapshot must be available at this point."

    with (snapshot / "manifest.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_training(record: dict[str, Any]) -> bool:
    """Landscape art close to the training aspect ratio, and not from an art_series card."""
    if record["layout"] == "art_series": return False
    aspect: float = record["width"] / record["height"]
    return MIN_ASPECT <= aspect <= MAX_ASPECT


def training_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if is_training(r)]


def load_captions(snapshot: Path, run_name: str = "full-8b") -> dict[str, dict[str, Any]]:
    """Caption rows of one captioning run, by artwork id. The file is only read."""
    path = snapshot / "captions" / f"{run_name}.jsonl"
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {row["id"]: row for row in rows}


# Captions that drifted into another script partway through
NON_LATIN = re.compile(
    "[Ѐ-ӿ؀-ۿᄀ-ᇿ　-ヿ㐀-䶿"
    "一-鿿가-힯＀-￯]"
)


def is_clean_caption(row: dict[str, Any]) -> bool:
    """Both captions present, in Latin script, and without the "planeswalker" type-line leak."""
    texts = [row.get("short"), row.get("long")]
    clean = [t for t in texts if isinstance(t, str) and t.strip()]
    if len(clean) != len(texts): return False
    return not any(NON_LATIN.search(t) or "planeswalker" in t.lower() for t in clean)


def with_captions(
    records: list[dict[str, Any]],
    captions: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Records joined with their `short` and `long` captions; flawed or missing ones are dropped."""
    joined = []
    for r in records:
        row = captions.get(r["id"])
        if row is None or not is_clean_caption(row): continue
        # add captions to original row items
        joined.append({**r, "short": row["short"].strip(), "long": row["long"].strip()})
    return joined


def load_image(
    snapshot: Path,
    record: dict[str, Any],
    size: tuple[int, int] = DEFAULT_SIZE,
) -> Image.Image:
    """The Artwork as training sees it: an RGB image of exactly `size` (width, height).

    Scaled to cover `size` keeping its aspect ratio, then cropped from the center
    (README, "Training size"). Never stretched.
    """
    with Image.open(snapshot / record["image_path"]) as img:
        rgb = img.convert("RGB")
    return ImageOps.fit(rgb, size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


class Item(TypedDict):
    record: dict[str, Any]
    image: Any  # a PIL image, or whatever the `transform` outputs


class ArtworkDataset(Dataset[Item]):
    """Artworks as {"record", "image"} items, cropped the same way for every stage.

    The crop to `size` (`load_image`) always happens. `transform` is for what a
    stage adds on top, e.g. a tensor conversion and augmentation for training.
    Without it the image stays a PIL image, which is what the captioner needs;
    batch such items with `DataLoader(..., collate_fn=list)`.
    """

    def __init__(
        self,
        snapshot: Path,
        records: list[dict[str, Any]],
        size: tuple[int, int] = DEFAULT_SIZE,
        transform: Callable[[Image.Image], Any] | None = None,

    ) -> None:
        self.snapshot = snapshot
        self.records = records
        self.size = size
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Item:
        record = self.records[index]
        image: Any = load_image(self.snapshot, record, self.size)

        if self.transform is not None:
            image = self.transform(image)

        return {"record": record, "image": image}


def build_dataset(
    snapshot: Path,
    captions: str | None = None,
    holdout: int | None = None,
    sample: int | None = None,
    seed: int = DEFAULT_SEED,
    size: tuple[int, int] = DEFAULT_SIZE,
    transform: Callable[[Image.Image], Any] | None = None,
) -> ArtworkDataset | tuple[ArtworkDataset, ArtworkDataset]:
    """The Artworks a stage works on: one dataset, or (train, holdout) when `holdout` is set.

    captions: captioning run name (e.g. "full-8b") to join `short` and `long` captions
        and drop flawed ones; None for stages that run before captions exist.
    holdout: that many Artworks set aside from the head of the shuffle. They are drawn
        before the caption filter, so a different caption run doesn't move them.
    sample: keep only that many of the (train) Artworks, the next ones in the shuffle.
    """
    records = training_records(load_manifest(snapshot))
    random.Random(seed).shuffle(records)

    held, data = records[:holdout or 0], records[holdout or 0:]
    if captions is not None:
        rows = load_captions(snapshot, captions)
        data = with_captions(data, rows)
        held = with_captions(held, rows)
    data = data[:sample]

    dataset = ArtworkDataset(snapshot, data, size, transform)
    if not holdout: return dataset

    holdout_dataset = ArtworkDataset(snapshot, held, size, transform)
    return dataset, holdout_dataset
