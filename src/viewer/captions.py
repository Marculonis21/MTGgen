"""Compare caption runs in the browser: each Artwork next to every run's captions.

    mtggen-view-caption [--snapshot_id ID]

Serves `captions.html` on http://127.0.0.1:8000 and opens it. Runs are the
`<snapshot>/captions/*.jsonl` files `mtggen-caption` writes; each (run file, hint)
pair is one variant. A snapshot is read the first time the page asks for it and
kept in memory, so restart to pick up runs added since.

The page only asks for small JSON; the runs stay here:

    /api/snapshots                          snapshot ids, and the one to open first
    /api/summary?snapshot=                  per-variant counts and caption lengths
    /api/cards?snapshot=&filter=&q=&variant=   ids of the matching cards, in run order
    /api/card?snapshot=&id=                 manifest record and every variant's row
    /image?snapshot=&id=                    the Artwork's image file
"""

import argparse
import json
import mimetypes
import statistics
import threading
import webbrowser
from collections.abc import Sequence
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

from mtggen import data
from mtggen.fetch import SNAPSHOT_DIR
from mtggen.stats import latest_snapshot

HOST, PORT = "127.0.0.1", 8000
PAGE = Path(__file__).with_name("captions.html")

# Target lengths in words, as the caption prompt asks for them (mtggen.caption.INSTRUCTION).
WORD_RANGES = {"short": (15, 25), "long": (60, 120)}
FILTERS = ("all", "complete", "unparsed", "length")


def words(text: str | None) -> int:
    return len(text.split()) if text else 0


def off_length(row: dict[str, Any]) -> bool:
    """A parsed row with a caption outside its target length."""
    if row["error"] is not None: return False
    return any(not lo <= row[f"{kind}_words"] <= hi for kind, (lo, hi) in WORD_RANGES.items())


@dataclass
class Variant:
    """One run file's rows for one hint mode."""

    run: str
    hint: bool
    model: str
    size: list[int]
    rows: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.run}|{'hint' if self.hint else 'nohint'}"

    def summary(self) -> dict[str, Any]:
        parsed = [r for r in self.rows.values() if r["error"] is None]
        lengths = {}
        for kind, (lo, hi) in WORD_RANGES.items():
            counts = [r[f"{kind}_words"] for r in parsed]
            lengths[kind] = {
                "median": statistics.median(counts) if counts else None,
                "in_range": sum(lo <= n <= hi for n in counts),
            }
        return {
            "key": self.key, "run": self.run, "hint": self.hint, "model": self.model,
            "size": self.size, "rows": len(self.rows), "parsed": len(parsed), **lengths,
        }


class Snapshot:
    """A snapshot's manifest and all of its caption runs, read once."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.manifest = {r["id"]: r for r in data.load_manifest(path)}
        self.variants: dict[str, Variant] = {}

        for run_file in sorted((path / "captions").glob("*.jsonl")):
            with run_file.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip(): continue
                    row = json.loads(line)
                    row["short_words"], row["long_words"] = words(row["short"]), words(row["long"])
                    variant = Variant(run_file.stem, row["hint"], row["model"], row["size"])
                    variant = self.variants.setdefault(variant.key, variant)
                    variant.rows[row["id"]] = row

        # Cards in the order the runs list them; with a shared --seed that is the sample order.
        self.order = list(dict.fromkeys(i for v in self.variants.values() for i in v.rows))
        self.search_text = {
            i: f"{self.manifest.get(i, {}).get('name', '')} "
               f"{self.manifest.get(i, {}).get('type_line', '')} {i}".lower()
            for i in self.order
        }

    def summary(self) -> dict[str, Any]:
        return {
            "snapshot": self.path.name,
            "artworks": len(self.manifest),
            "cards": len(self.order),
            "word_ranges": WORD_RANGES,
            "variants": [v.summary() for v in self.variants.values()],
        }

    def cards(self, variant_keys: Sequence[str], mode: str, query: str) -> list[str]:
        """Ids of the cards that pass `mode` in the given variants and contain `query`."""
        variants = [self.variants[k] for k in variant_keys if k in self.variants]
        query = query.strip().lower()
        ids = []
        for card_id in self.order:
            rows = [v.rows.get(card_id) for v in variants]
            if mode == "complete" and any(r is None for r in rows): continue
            if mode == "unparsed" and not any(r and r["error"] is not None for r in rows): continue
            if mode == "length" and not any(r and off_length(r) for r in rows): continue
            if query and query not in self.search_text[card_id]: continue
            ids.append(card_id)
        return ids

    def card(self, card_id: str) -> dict[str, Any]:
        if card_id not in self.manifest and card_id not in self.search_text:
            raise LookupError(f"no card {card_id} in {self.path.name}")
        return {
            "id": card_id,
            "record": self.manifest.get(card_id),
            "rows": {key: v.rows.get(card_id) for key, v in self.variants.items()},
        }

    def image(self, card_id: str) -> Path:
        record = self.manifest.get(card_id)
        if record is None: raise LookupError(f"no card {card_id} in {self.path.name}")
        return self.path / str(record["image_path"])


class Snapshots:
    """Local snapshots, each loaded on first use. Shared by the server's threads."""

    def __init__(self) -> None:
        self.loaded: dict[str, Snapshot] = {}
        self.lock = threading.Lock()

    @staticmethod
    def names() -> list[str]:
        return sorted((p.parent.name for p in SNAPSHOT_DIR.glob("*/manifest.jsonl")), reverse=True)

    def get(self, name: str) -> Snapshot:
        if name not in self.names(): raise LookupError(f"no snapshot {name} in {SNAPSHOT_DIR}")
        with self.lock:
            if name not in self.loaded:
                log(f"reading {name}")
                self.loaded[name] = Snapshot(SNAPSHOT_DIR / name)
            return self.loaded[name]


class ViewServer(ThreadingHTTPServer):
    def __init__(self, default: str) -> None:
        super().__init__((HOST, PORT), Handler)
        self.default = default
        self.snapshots = Snapshots()


class BadRequest(Exception):
    pass


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        server = cast(ViewServer, self.server)
        url = urlparse(self.path)
        params = parse_qs(url.query)

        def param(name: str, default: str | None = None) -> str:
            values = params.get(name)
            if values: return values[0]
            if default is None: raise BadRequest(f"missing ?{name}=")
            return default

        snapshots = server.snapshots
        try:
            if url.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/snapshots":
                self.send_json({"snapshots": snapshots.names(), "default": server.default})
            elif url.path == "/api/summary":
                self.send_json(snapshots.get(param("snapshot")).summary())
            elif url.path == "/api/cards":
                mode = param("filter", "all")
                if mode not in FILTERS: raise BadRequest(f"filter must be one of {FILTERS}")
                snapshot = snapshots.get(param("snapshot"))
                ids = snapshot.cards(params.get("variant", []), mode, param("q", ""))
                self.send_json({"ids": ids})
            elif url.path == "/api/card":
                self.send_json(snapshots.get(param("snapshot")).card(param("id")))
            elif url.path == "/image":
                path = snapshots.get(param("snapshot")).image(param("id"))
                kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                self.send(path.read_bytes(), kind)
            else:
                self.send_json({"error": f"no page {url.path}"}, HTTPStatus.NOT_FOUND)
        except BadRequest as e:
            self.send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
        except (LookupError, FileNotFoundError) as e:
            self.send_json({"error": str(e)}, HTTPStatus.NOT_FOUND)

    def send(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send(body, "application/json; charset=utf-8", status)

    def log_message(self, format: str, *args: Any) -> None:
        pass  # one line per image request would bury the startup messages


def log(message: str) -> None:
    print(f"view-caption: {message}", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare caption runs in the browser.")
    parser.add_argument("--snapshot_id", type=str, default=None,
                        help="Snapshot the page opens on (default: the newest local one).")
    args = parser.parse_args(argv)

    default = args.snapshot_id or latest_snapshot()
    try:
        server = ViewServer(default)
    except OSError as e:
        raise SystemExit(
            f"view-caption: can't listen on {HOST}:{PORT} ({e.strerror}). "
            "Is another viewer already running?"
        ) from e

    try:
        server.snapshots.get(default)  # read up front, so the first page load is quick
    except LookupError as e:
        server.server_close()
        raise SystemExit(f"view-caption: {e}") from e

    url = f"http://{HOST}:{PORT}/"
    log(f"serving {url} (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
