"""Compare sample grids in the browser: one picture at a time, every variant next to each other.

    mtggen-view-samples [--dir samples]

Serves `samples.html` on http://127.0.0.1:8001 and opens it. Each subfolder of --dir is a run:
an output folder of `mtggen-generate`, or a training run's samples/ folder. Each of its PNG
grids is one variant, and the page shows single tiles cut out of them.

Only runs with the same prompts can be compared, so runs are grouped into prompt sets: the
fixed sample prompts, and one set per custom card (`--type` in settings.json). The folder is
read again on every page load.

    /api/sets               prompt sets with their prompts, runs and variants
    /tile?variant=&tile=    one tile of a grid, as PNG
"""

import argparse
import io
import json
import re
import webbrowser
from collections.abc import Sequence
from functools import lru_cache
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

from PIL import Image

import mtggen
from mtggen import data
from mtggen.fetch import PROJECT_ROOT, SNAPSHOT_DIR
from mtggen.prompts import color_text
from viewer import captions

HOST, PORT = "127.0.0.1", 8001
PAGE = Path(__file__).with_name("samples.html")
SAMPLE_PROMPTS = Path(mtggen.__file__).with_name("sample_prompts.json")
COLUMNS = 4  # tiles per row, as mtggen.train.grid lays them out


def fixed_prompts() -> list[dict[str, Any]]:
    """The fixed sample prompts as the model got them. Real cards need a local snapshot; without
    one, only their note from sample_prompts.json is shown."""
    entries = json.loads(SAMPLE_PROMPTS.read_text(encoding="utf-8"))
    ids = {e["id"] for e in entries if "id" in e}
    records: dict[str, dict[str, Any]] = {}

    manifests = sorted(SNAPSHOT_DIR.glob("*/manifest.jsonl"))
    if manifests:
        snapshot = manifests[-1].parent
        records = {r["id"]: r for r in data.load_manifest(snapshot) if r["id"] in ids}
        try:
            rows = data.load_captions(snapshot)
        except FileNotFoundError:
            rows = {}
        for card_id, record in records.items():
            row = rows.get(card_id, {})
            record["short"], record["long"] = row.get("short"), row.get("long")

    result = []
    for entry in entries:
        fields = records.get(entry["id"], {"name": entry["note"]}) if "id" in entry else entry
        mode = entry.get("caption", "both")
        result.append({
            "kind": entry["kind"],
            "name": fields["name"],
            "type": fields.get("type_line"),
            "color": color_text(fields["color"]) if "color" in fields else None,
            "short": fields.get("short") if mode in ("both", "short") else None,
            "long": fields.get("long") if mode in ("both", "long") else None,
        })
    return result


def custom_prompts(settings: dict[str, Any]) -> list[dict[str, Any]]:
    """One entry per image of a custom card: the same prompt, another seed."""
    return [{"kind": f"custom card, seed {i + 1}", "name": settings.get("name"),
             "type": settings["type"], "color": color_text(settings.get("color") or ""),
             "short": settings.get("caption"), "long": None}
            for i in range(settings["count"])]


def label(stem: str) -> str:
    """lora-large-r64-step-0008000@1__none__s0.3 -> lora-large-r64 8000@1 → none s0.3"""
    if stem == "reference": return "original art"
    if stem.startswith("step-"): return re.sub(r"^step-0*(\d)", r"step \1", stem)
    first, *refine = re.sub(r"-step-0*(\d)", r" \1", stem).split("__")
    return f"{first} → {' '.join(refine)}" if refine else first


@lru_cache(maxsize=12)  # ~50 MB per decoded 2x grid
def load_grid(path: Path, mtime: float) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def cut_tile(path: Path, tile: int, tiles: int) -> bytes:
    if not 0 <= tile < tiles: raise LookupError(f"no tile {tile} in {path.name}")
    sheet = load_grid(path, path.stat().st_mtime)
    width, height = sheet.width // COLUMNS, sheet.height // -(-tiles // COLUMNS)
    left, top = tile % COLUMNS * width, tile // COLUMNS * height
    out = io.BytesIO()
    sheet.crop((left, top, left + width, top + height)).save(out, "PNG", compress_level=1)
    return out.getvalue()


class ViewServer(ThreadingHTTPServer):
    def __init__(self, folder: Path) -> None:
        super().__init__((HOST, PORT), Handler)
        self.folder = folder
        self.fixed = fixed_prompts()
        self.variants: dict[str, tuple[Path, int]] = {}  # key -> (grid file, number of tiles)

    def scan(self) -> list[dict[str, Any]]:
        """The prompt sets in the folder, newest run first."""
        sets: dict[str, dict[str, Any]] = {}
        variants: dict[str, tuple[Path, int]] = {}

        runs = []
        for run in self.folder.iterdir():
            grids = sorted(run.glob("*.png"), key=lambda p: (p.stem != "reference", p.stem))
            if grids: runs.append((max(p.stat().st_mtime for p in grids), run, grids))

        for _, run, grids in sorted(runs, reverse=True):
            settings_file = run / "settings.json"  # training runs have none
            settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}

            if settings.get("type"):
                card = [settings.get(k) for k in ("name", "type", "color", "caption")]
                key = json.dumps(card)
                prompts = custom_prompts(settings)
                title = f"card: {settings.get('name') or settings['type']}"
            else:
                key, prompts, title = "fixed", self.fixed, f"{len(self.fixed)} fixed prompts"

            group = sets.setdefault(key, {"key": key, "title": title, "prompts": [], "runs": []})
            group["prompts"] = max(group["prompts"], prompts, key=len)

            rows = []
            for path in grids:
                variant = f"{run.name}/{path.stem}"
                variants[variant] = (path, len(prompts))
                rows.append({"key": variant, "run": run.name, "label": label(path.stem)})
            group["runs"].append({"name": run.name, "negative": settings.get("negative"),
                                  "variants": rows})

        self.variants = variants
        return list(sets.values())


class Handler(captions.Handler):
    """The caption viewer's handler (`send`, `send_json`) with this viewer's routes."""

    def do_GET(self) -> None:
        server = cast(ViewServer, self.server)
        url = urlparse(self.path)
        params = {name: values[0] for name, values in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/sets":
                self.send_json({"folder": str(server.folder), "sets": server.scan()})
            elif url.path == "/tile":
                path, tiles = server.variants[params["variant"]]
                self.send(cut_tile(path, int(params["tile"]), tiles), "image/png")
            else:
                self.send_json({"error": f"no page {url.path}"}, HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page moved on before the tile was sent
        except (LookupError, ValueError, OSError) as e:
            self.send_json({"error": str(e)}, HTTPStatus.NOT_FOUND)


def log(message: str) -> None:
    print(f"view-samples: {message}", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare sample grids in the browser.")
    parser.add_argument("--dir", type=Path, default=PROJECT_ROOT / "samples",
                        help="Folder with one subfolder of grids per run (default: samples/).")
    args = parser.parse_args(argv)
    if not args.dir.is_dir(): raise SystemExit(f"view-samples: no folder {args.dir}")

    try:
        server = ViewServer(args.dir.resolve())
    except OSError as e:
        raise SystemExit(
            f"view-samples: can't listen on {HOST}:{PORT} ({e.strerror}). "
            "Is another viewer already running?"
        ) from e

    url = f"http://{HOST}:{PORT}/"
    log(f"serving {url} (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
