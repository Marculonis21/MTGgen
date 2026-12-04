"""The caption stage: a short and a long description of each training Artwork, by a VLM.

The model sees the image exactly as training will (`data.ArtworkDataset`). Each run
writes `<snapshot>/captions/<run_name>.jsonl`, one line per (Artwork, hint mode):

    {"id", "model", "hint", "size", "short", "long", "error", "raw"}

`error` is null when the answer parsed. Otherwise it is "unparsed" and `raw`
holds the model's text, which is how refusals show up. If the file exists the run
stops, unless `--resume` says to continue it or `--overwrite` to start it over.

Only `Captioner` needs vLLM (the `train` extra), so everything else runs
without a GPU.
"""

import argparse
import json
from collections.abc import Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from PIL import Image
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from torch.utils.data import DataLoader

from mtggen import data
from mtggen.fetch import SNAPSHOT_DIR
from mtggen.stats import latest_snapshot

INSTRUCTION = """\
Describe this fantasy illustration for an image-generation training dataset.

Write two descriptions of what is visible in the image:
- "short": one sentence of 15-25 words naming the main subject and the setting.
- "long": 60-120 words covering the subject and what it is doing, the setting, \
the lighting, the color palette, the mood and the composition.

Rules:
- Describe only what is visible. Do not invent story or lore.
- Do not say that this is card art, and do not name any franchise, game, card, \
character or artist.
- Describe violent or dark content plainly and accurately, without softening it.
- Do not mention text, borders or frames.

Answer with only a JSON object: {"short": "...", "long": "..."}"""

HINT = """\
Context, only for identifying what is shown: the card is named "{name}" and its \
type line is "{type_line}". Use it to tell what the creatures or objects are, \
but do not repeat the name or the type line."""

HINT_MODES = {"none": (False,), "metadata": (True,), "both": (False, True)}


def build_prompt(record: dict[str, Any], hint: bool) -> str:
    if not hint: return INSTRUCTION
    context = HINT.format(name=record["name"], type_line=record["type_line"])
    return f"{context}\n\n{INSTRUCTION}"


def parse_captions(text: str) -> dict[str, str] | None:
    """The two captions from the model's answer, or None if it isn't the JSON asked for."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start: return None

    try:
        answer = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None

    # check that it is actually a dict (*how to measure the size of your dict*)
    if not isinstance(answer, dict): 
        return None

    captions = {key: answer.get(key) for key in ("short", "long")}

    # check that we have non-empty strings
    if not all(isinstance(v, str) and v.strip() for v in captions.values()): 
        return None

    return {key: str(value).strip() for key, value in captions.items()}

def require_vllm() -> None:
    """Stop with a hint if the `caption` extra isn't installed (checked without importing it)."""
    if find_spec("vllm") is None:
        raise SystemExit(
            "caption: vLLM is not installed. It is part of the optional `train` extra, "
            "installed with:\n\n    uv sync --extra train\n"
        )


class Captioner:
    """A vision-language model served by vLLM, answering one image + prompt per request."""

    def __init__(
        self, model: str, max_tokens: int, max_model_len: int, gpu_memory_utilization: float
    ) -> None:
        # Imported here so the rest of the module works without the `train` extra.
        from transformers import AutoProcessor  # type: ignore[import-not-found, unused-ignore]
        from vllm import LLM, SamplingParams  # type: ignore[import-not-found, unused-ignore]

        self.processor = AutoProcessor.from_pretrained(model)  # type: ignore[no-untyped-call, unused-ignore]
        self.llm = LLM(
            model=model,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            limit_mm_per_prompt={"image": 1},
        )
        self.params = SamplingParams(temperature=0.2, max_tokens=max_tokens)

    def __call__(self, requests: list[tuple[Image.Image, str]]) -> list[str]:
        inputs = [
            {"prompt": self.chat_prompt(prompt), "multi_modal_data": {"image": image}}
            for image, prompt in requests
        ]
        outputs = self.llm.generate(inputs, self.params, use_tqdm=False)
        return [output.outputs[0].text for output in outputs]

    def chat_prompt(self, text: str) -> str:
        content = [{"type": "image"}, {"type": "text", "text": text}]
        messages = [{"role": "user", "content": content}]
        prompt: str = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return prompt


def caption_records(
    captioner: Captioner,
    dataset: data.ArtworkDataset,
    hints: Sequence[bool],
    out: Path,
    model: str,
    size: tuple[int, int],
    batch_size: int,
    num_workers: int,
    done: int = 0,
) -> None:
    """Caption the dataset's Artworks once per hint mode, `batch_size` Artworks per vLLM call.

    With `done` > 0 (a resumed run) the rows are appended and the progress bar starts there.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=list)

    progress = Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("[red]{task.fields[unparsed]} unparsed"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    )
    with out.open("a" if done else "w", encoding="utf-8") as f, progress:
        task = progress.add_task(
            "captioning", total=done + len(dataset), completed=done, unparsed=0
        )
        unparsed = 0
        for items in loader:
            requests = [(item, hint) for item in items for hint in hints]
            texts = captioner([(item["image"],
                                build_prompt(item["record"], hint))
                               for item, hint in requests])

            for (item, hint), text in zip(requests, texts, strict=True):
                row = result_row(item["record"], hint, text, model, size)
                if row["error"] is not None:
                    unparsed += 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

            progress.update(task, advance=len(items), unparsed=unparsed)


def result_row(
    record: dict[str, Any], hint: bool, text: str, model: str, size: tuple[int, int]
) -> dict[str, Any]:
    captions = parse_captions(text)
    return {
        "id": record["id"],
        "model": model,
        "hint": hint,
        "size": list(size),
        "short": captions["short"] if captions else None,
        "long": captions["long"] if captions else None,
        "error": None if captions else "unparsed",
        "raw": None if captions else text,
    }


def load_done(out: Path, model: str, size: tuple[int, int], hints: Sequence[bool]) -> set[str]:
    """Ids of the Artworks `out` already has a row for in every hint mode, for `--resume`.

    A run killed mid-batch can leave a torn last line, or (with `--hint both`) an Artwork
    with only some of its rows. Those rows are dropped, rewriting the file without them,
    so the Artwork is captioned again in full.
    """
    rows, dropped = [], 0
    with out.open(encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                dropped += 1

    for row in rows:
        if row["model"] != model or row["size"] != list(size) or row["hint"] not in hints:
            raise SystemExit(
                f"caption: {out} has rows from {row['model']}, size {row['size']}, "
                f"hint {row['hint']}. Resume with the same --model, --size and --hint."
            )

    seen: dict[str, set[bool]] = {}
    for row in rows:
        seen.setdefault(row["id"], set()).add(row["hint"])
    done = {card_id for card_id, have in seen.items() if have >= set(hints)}

    kept = [row for row in rows if row["id"] in done]
    dropped += len(rows) - len(kept)
    if dropped:
        tmp = out.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in kept)
        tmp.replace(out)
        log(f"dropped {dropped} incomplete rows from {out.name}")
    return done


def parse_size(value: str) -> tuple[int, int]:
    width, _, height = value.partition("x")
    return int(width), int(height)


def log(message: str) -> None:
    print(f"caption: {message}", flush=True)

def caption(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Caption a Snapshot's training Artworks.")
    parser.add_argument("--snapshot_id", type=str, default=None,
                        help="Snapshot to caption (default: the newest local one).")
    parser.add_argument("--model", type=str, required=True,
                        help="Hugging Face id or local path, e.g. Qwen/Qwen3-VL-8B-Instruct.")
    parser.add_argument("--run_name", type=str, required=True,
                        help="Output file name, <snapshot>/captions/<run_name>.jsonl.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the output file if it already exists.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an existing output file, skipping Artworks it already has. "
                             "Give the same --model, --size, --hint, --sample and --seed.")
    parser.add_argument("--sample", type=int, default=None,
                        help="Caption this many Artworks, picked at random (default: all).")
    parser.add_argument("--seed", type=int, default=42, help="Seed for --sample.")
    parser.add_argument("--hint", choices=sorted(HINT_MODES), default="metadata",
                        help="Pass the card name and type line: none, metadata, or both runs.")
    parser.add_argument("--size", type=parse_size, default=data.DEFAULT_SIZE,
                        help="Training image size WIDTHxHEIGHT the model sees (default: 608x448).")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Artworks per vLLM call (x2 requests with --hint both); "
                             "results are saved after each.")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader processes loading and cropping images.")
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    args = parser.parse_args(argv)
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite can't be used together")
    require_vllm()

    snapshot = SNAPSHOT_DIR / (args.snapshot_id or latest_snapshot())
    out = snapshot / "captions" / f"{args.run_name}.jsonl"
    if out.exists() and not (args.overwrite or args.resume):
        raise SystemExit(
            f"caption: {out} already exists. Choose another --run_name, "
            "pass --resume to continue it, or --overwrite to replace it."
        )

    dataset = data.build_dataset(snapshot, sample=args.sample, seed=args.seed, size=args.size)
    assert isinstance(dataset, data.ArtworkDataset)  # single, no holdout 
    log(f"{len(dataset)} Artworks from {snapshot.name}, hint: {args.hint}, size: {args.size}")

    done: set[str] = set()
    if args.resume and out.exists():
        done = load_done(out, args.model, args.size, HINT_MODES[args.hint])
        dataset.records = [r for r in dataset.records if r["id"] not in done]
        log(f"resuming: {len(done)} already captioned, {len(dataset)} to go")
        if not dataset.records:
            log(f"nothing left to caption -> {out}")
            return

    captioner = Captioner(
        args.model, args.max_tokens, args.max_model_len, args.gpu_memory_utilization
    )

    caption_records(
        captioner, dataset, HINT_MODES[args.hint], out,
        args.model, args.size, args.batch_size, args.num_workers, len(done),
    )
    log(f"done -> {out}")
