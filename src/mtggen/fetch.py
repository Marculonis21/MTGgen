"""The fetch stage: the bulk file and every Artwork's art_crop image, into the Snapshot.

Files are downloaded to a `.part` file and moved into place only once complete
(and, for images, once they open), so anything at its final path is finished.
That's what lets an interrupted fetch resume by skipping files already on disk.
"""

import glob
import time
import gzip
from datetime import datetime 
from collections.abc import Callable, Iterator, Sequence
import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

import http.client
import urllib.error
import urllib.request
from urllib.parse import urlparse
from contextlib import contextmanager
import json
import shutil

from rich.progress import Progress
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_DIR = PROJECT_ROOT / "data" / "snapshots"

COLOR_ORDER = "WUBRG"

# One shared image whose art shows the front half; the other half is a spell or alternate form.
FRONT_HALF_LAYOUTS = {"adventure", "prepare", "flip"}

class DownloadError(RuntimeError):
    """A download failed. `retryable` says whether trying again might help."""

    def __init__(self, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable

@dataclass(frozen=True)
class FetchSettings:
    api_url: str = "https://api.scryfall.com"
    user_agent: str = "MTGgen/0.1"
    request_delay: float = 0.1  
    retries: int = 3  
    retry_backoff: float = 1.0

@dataclass(frozen=True)
class BulkEntry:
    date: str  
    uri: str

    @property
    def filename(self) -> str:
        return Path(urlparse(self.uri).path).name

@dataclass
class FetchSummary:
    downloaded: int = 0
    on_disk: int = 0
    failed: dict[str, str] = field(default_factory=dict) # URI → last error

    @property
    def total(self) -> int:
        """Artworks handled so far (`no_image` counts bulk entries, so it isn't included)."""
        return self.downloaded + self.on_disk + len(self.failed)

    def describe(self) -> str:
        return (
            f"{self.downloaded} downloaded, {self.on_disk} on disk, "
            f"{len(self.failed)} failed"
        )

class Retrier:
    """Runs an attempt, retrying retryable DownloadErrors with exponential backoff."""

    def __init__(self, retries: int, backoff: float) -> None:
        self.retries = retries
        self.backoff = backoff

    def __call__(self, attempt: Callable[[], None]) -> None:
        delay = self.backoff
        for tries_left in range(self.retries, -1, -1):
            try:
                return attempt()
            except DownloadError as error:
                if not error.retryable or tries_left == 0: raise
            time.sleep(delay)
            delay *= 2

class ScryfallSource:
    """Scryfall Api source: the bulk-data API and images."""

    def __init__(self, api_url: str, user_agent: str, request_delay: float) -> None:
        self.api_url = api_url.rstrip("/")
        self.user_agent = user_agent
        self.request_delay = request_delay
        self._last_request = float("-inf")
        self.show_download_progress = True

    def fetch_bulk_unique_artwork(self) -> BulkEntry:
        with self._open(f"{self.api_url}/bulk-data", accept="application/json") as response:
            index = json.load(response)
            entries = index.get("data")
            for entry in entries:
                if entry.get("type") == "unique_artwork":
                    return BulkEntry(datetime.fromisoformat(entry['updated_at']).date().isoformat(),entry["jsonl_download_uri"])

            raise DownloadError("Unique_artwork missing from bulk.",retryable=False)

    def download(self, uri: str, dest: Path) -> None:

        progress = Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            disable=not self.show_download_progress
            # transient=True
        )
        with self._open(uri) as downloaded, dest.open("wb") as to_file, progress:
            total = int(downloaded.headers.get("Content-Length", 0)) or None
            with progress.wrap_file(downloaded, total=total, description=dest.name) as wrapped:
                shutil.copyfileobj(wrapped, to_file, 1 << 20)

    @contextmanager
    def _open(self, uri: str, accept: str = "*/*") -> Iterator[http.client.HTTPResponse]:
        """Open `uri` after waiting out `request_delay`.

        No Accept-Encoding is sent, so bulk files arrive as Scryfall's gzipped original.
        """

        wait = self._last_request + self.request_delay - time.monotonic()
        if wait > 0: time.sleep(wait)

        request = urllib.request.Request(
            uri, headers={"User-Agent": self.user_agent, "Accept": accept}
        )
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                yield response
        except urllib.error.HTTPError as error:
            retryable = error.code == 429 or error.code >= 500
            raise DownloadError(f"{uri}: HTTP {error.code}", retryable) from None
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as error:
            raise DownloadError(f"{uri}: {error}", retryable=True) from None

def fetch_snapshot(snapshot_id: str) -> tuple[Path, Path, bool]:
    """Fetch into `snapshots`. Returns Path to the snapshot and bulk and False if some images still failed after retries."""

    settings = FetchSettings()
    retry = Retrier(settings.retries, settings.retry_backoff)

    source = ScryfallSource(settings.api_url, settings.user_agent, settings.request_delay)
    bulk = source.fetch_bulk_unique_artwork()
    
    bulk_path: Path | None = None

    if snapshot_id != "latest":
        log(f"Trying to load bulk: {snapshot_id}")
        test_path = SNAPSHOT_DIR / snapshot_id / "bulk"
        finds = glob.glob(str(test_path / "*.jsonl.gz"))
        if finds:
            bulk_path = Path(finds[-1])
            log(f"Bulk found for snapshot: {snapshot_id}")

    if snapshot_id == "latest" or not bulk_path:
        bulk = source.fetch_bulk_unique_artwork()
        snapshot_id = bulk.date
        log(f"Loading *latest* bulk: {snapshot_id}")

        bulk_path = SNAPSHOT_DIR / snapshot_id / "bulk" / bulk.filename

    if bulk_path.exists():
        log("Bulk file: already exists")
    else:
        log(f"Downloading bulk file {bulk.uri}")
        bulk_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            retry(lambda: download(source, bulk.uri, bulk_path, check=check_bulk))
        except DownloadError as error:
            raise DownloadError(f"Failed bulk file download: {error}", retryable=False) from None

    cards = read_bulk(bulk_path)

    image_links = artwork_images(cards)
    log(f"images: {len(image_links)} images from {len(cards)} cards")

    images_path = SNAPSHOT_DIR / snapshot_id / "images"
    images_path.mkdir(exist_ok=True)

    # disable progress for this part
    source.show_download_progress = False

    summary = FetchSummary()
    with Progress() as progress:
        task = progress.add_task(
            f"images ({summary.describe()})",
            total=len(image_links),
        )
        for illustration_id, uri in image_links.items():
            dest = images_path / Path(illustration_id).with_suffix(".jpg")
            if dest.exists():
                summary.on_disk += 1
            else:
                try:
                    retry(lambda: download(source, uri, dest, check=lambda x: None))  
                    # retry(lambda: download(source, uri, dest, check=check_image))  
                    summary.downloaded += 1
                except DownloadError as error:
                    summary.failed[uri] = str(error)

            progress.update(task, advance=1, description=f"images ({summary.describe()})")

    log(f"images: done, {summary.describe()}")
    for uri, reason in summary.failed.items():
        log(f"  failed: {uri}: {reason}")
    return (SNAPSHOT_DIR / snapshot_id), bulk_path, not summary.failed


def artwork_images(cards: list[dict[str, Any]]) -> dict[str, str]:
    """Each Artwork's illustration ID → its art_crop URI.

    A card whose faces each have their own image gives one Artwork per face.
    """
    return {
        illustration_id: face["image_uris"]["art_crop"]
        for illustration_id, (_, face) in artworks(cards).items()
    }


def artworks(cards: list[dict[str, Any]]) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    """Each Artwork's illustration ID → the (card, face) it is described by.

    The face is the part of the card holding the illustration (the card itself for
    single-faced cards). One illustration can appear on several cards, mostly an
    `art_series` card repeating a real card's art; the real card is preferred because
    art-series cards have no useful name or type. Otherwise the first one wins.
    """
    found: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for card in cards:
        for face in artwork_faces(card):
            illustration_id = face.get("illustration_id")
            art_crop = face.get("image_uris", {}).get("art_crop")
            if not (illustration_id and art_crop): 
                continue
            known = found.get(illustration_id)
            if known is None or (known[0]["layout"] == "art_series" != card["layout"]):
                found[illustration_id] = (card, face)
    return found


def artwork_faces(card: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The parts of a bulk entry that are Artworks: each face if faces have their own image."""
    faces = card.get("card_faces", [])

    # multi-face cards do not have their own image uris -- have card_faces tag with list of faces and their uris
    if "image_uris" not in card and any("image_uris" in face for face in faces):
        yield from faces
    else:
        yield card


def is_partial(path: Path) -> bool:
    """A download still in progress, or left behind by an interrupted one."""
    return path.suffix == ".part"


def download(source: ScryfallSource, uri: str, dest: Path, check: Callable[[Path], None]) -> None:
    part = dest.with_name(dest.name + ".part")
    try:
        source.download(uri, part)
        check(part)
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)

def check_image(path: Path) -> None:
    try:
        with Image.open(path) as img:
            img.load()  # decodes everything, so a truncated file fails too
    except Exception as error:  # Pillow raises many kinds of errors for a bad file
        raise DownloadError(f"Unreadable image ({error})", retryable=True) from None

def read_bulk(path: Path) -> list[dict[str, Any]]:
    """The cards in a bulk file: gzipped JSON Lines, one card per line."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def check_bulk(path: Path) -> None:
    try:
        read_bulk(path)
    except (OSError, EOFError, ValueError) as error:  # bad gzip, bad JSON
        raise DownloadError(f"Unreadable bulk file ({error})", retryable=True) from None

def face_field(card: dict[str, Any], face: dict[str, Any], key: str, default: Any = None) -> Any:
    """`key` from the face if it has it, else from the card (transform cards have no top-level type_line)."""
    return face[key] if key in face else card.get(key, default)

def build_record(
    snapshot: Path, illustration_id: str, card: dict[str, Any], face: dict[str, Any]
) -> dict[str, Any]:
    """One manifest record, from an explicit list of fields (no artist data, ADR 0001).

    Name, type and colors come from the face holding the illustration, falling back
    to the card. Colors are `colors` (as MTG defines color). 
    The printing is the card the illustration was taken from. 
    """

    # Name and type describe the front half for these layouts, not "Creature // Spell".
    # Colors still come from `face`: the half's own entry has none, the card's are the front's.
    face = card["card_faces"][0] if card["layout"] in FRONT_HALF_LAYOUTS and face is card else face

    image_path = snapshot / "images" / f"{illustration_id}.jpg"
    with Image.open(image_path) as img:
        width, height = img.size

    return {
        "id": illustration_id,
        "name": face_field(card, face, "name"),
        "type_line": face_field(card, face, "type_line"),
        "color": sorted(face_field(card, face, "colors", []), key=COLOR_ORDER.index),
        "layout": card["layout"],
        "printing": {
            "scryfall_id": card["id"],
            "set": card["set"],
            "collector_number": card["collector_number"],
        },
        "image_path": str(image_path),
        "width": width,
        "height": height,
    }

def build_manifest(snapshot: Path, bulk: Path) -> list[dict[str, Any]]:
    """One record per Artwork whose image is on disk, in the bulk file's order."""
    records = []

    cards = read_bulk(bulk)
    for illustration_id, (card, face) in artworks(cards).items():
        if not (snapshot / "images" / f"{illustration_id}.jpg").exists(): 
            continue

        record = build_record(snapshot, illustration_id, card, face)
        records.append(record)

    return records

def write_manifest(snapshot: Path, records: list[dict[str, Any]]) -> Path:
    manifest = snapshot / "manifest.jsonl"
    with manifest.open("w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return manifest

def log(message: str) -> None:
    print(f"fetch: {message}", flush=True)

def fetch(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fetch snapshot from Scryfall.")
    parser.add_argument("--snapshot_id", type=str, default="latest", help="Snapshot ID, such as 'latest' for loading the latest bulk update (daily) or specific snapshot ID to be loaded or saved as.")
    args = parser.parse_args(argv)

    snapshot_path, bulk_path, success = fetch_snapshot(args.snapshot_id)

    if not success:
        return

    records = build_manifest(snapshot_path, bulk_path)
    manifest = write_manifest(snapshot_path, records)
    log(f"manifest: {len(records)} records -> {manifest}")






