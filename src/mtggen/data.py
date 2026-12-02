"""The training data: which Artworks are used and how each image is prepared.

Shared by every later stage (captioning, training) so they all see the same
Artworks and the same pixels. The manifest is only read, never changed: the
training filter is applied here, when records are loaded.

    manifest.jsonl -> load_manifest -> training_records -> select -> ArtworkDataset

The functions decide *which* Artworks are used; `ArtworkDataset` decides *how*
each one is loaded, for a torch DataLoader.
"""

import json
import random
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


def select(
    records: list[dict[str, Any]],
    sample: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """A subset of `records`, `sample` picks that many at random
    """
    if sample is None: return records

    sampled_records = random.Random(seed).sample(records, min(sample, len(records)))
    return sampled_records


def load_image(snapshot: Path, record: dict[str, Any], size: tuple[int, int] = DEFAULT_SIZE) -> Image.Image:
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
