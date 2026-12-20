"""Proof-of-concept generation service (docs/service-poc.md): a card form in the browser, the
two-pass generation behind it.

    mtggen-serve-poc [--config ...] [--lora PATH@SCALE] [--refine PATH@SCALE] [--strength S]
                     [--rewriter MODEL|none]

Runs on the GPU node, in an interactive job set up by jobs/setup_interactive.sh. Loads SD3.5, both
LoRAs and the caption rewriter once, compiles with a few warm-up renders, then serves
`server_poc.html` on http://127.0.0.1:8003 of the node only; reach it from the PC with
`mtggen-connect-poc <node>`. One task holds the GPU at a time, in a background thread: a
request's pass 1 (all seeds in one batch), or the refine of one image the user picked.

    GET  /api/config        defaults for the form, and the id of a request still running
    POST /api/generate      start a request (JSON body) -> {"id": ...}; 409 while busy
    POST /api/refine        refine one image, {"id", "n"} -> {"id": ...}; 409 while busy
    GET  /api/status?id=    stage and step progress, then the images
    GET  /image?id=&n=[&refined=1]  one pass-1 (or refined) image, as PNG

Each request is saved like an `mtggen-generate` run, in `data/generated/serve-<time>/`:
settings.json (with timings and peak VRAM), the pass-1 grid that `mtggen-view-samples` can read,
and the single images in images/ (refined ones as seed-*-refined.png).
"""

import argparse
import json
import os
import random
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

import torch
from diffusers.utils import logging as diffusers_logging
from PIL import Image
from transformers import T5Tokenizer
from transformers.utils import logging as transformers_logging

from mtggen import prompts, rewrite, train_config
from mtggen.fetch import PROJECT_ROOT
from mtggen.generate import (
    GENERATED_DIR,
    MAX_BATCH,
    Generator,
    Lora,
    parse_lora,
    parse_strength,
)
from mtggen.rewrite import Rewriter
from mtggen.train import grid
from viewer.captions import BadRequest
from viewer.captions import Handler as BaseHandler

HOST, PORT = "127.0.0.1", 8003
PAGE = Path(__file__).with_name("server_poc.html")
MAX_COUNT = MAX_BATCH  # so pass 1 of a request is one batch

# The chosen settings (README, "Findings so far"), where setup_interactive.sh puts the checkpoints.
RUNS = Path(os.environ.get("SCRATCHDIR", ".")) / "runs"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "lora-large-r64.toml"
DEFAULT_LORA = f"{RUNS}/lora-large-r64/checkpoints/step-0008000@1"
DEFAULT_REFINE = f"{RUNS}/lora-large-2x-r64/checkpoints/step-0008000@0.2"
DEFAULT_STRENGTH = 0.4
# The base model draws the card name as text when it can (samples/served-20261220-v1).
DEFAULT_NEGATIVE = "text, letters, signature, watermark"


@dataclass
class Job:
    """One request: what was asked, and how far its current task got.

    Tasks: [rewrite ->] pass 1 -> done, then any number of "refine" tasks, one per picked image,
    each going back to done. A failed pass 1 ends in "error"; a failed refine goes back to done
    with `error` set, since the pass-1 images are still good.
    """

    id: str
    folder: Path
    request: dict[str, Any]
    stage: str = "pass 1"
    step: int = 0          # denoising steps of the current pipeline call
    steps: int = 0
    started: float = field(default_factory=time.monotonic)  # of the current task
    finished: float | None = None
    error: str | None = None
    previews: list[Path] = field(default_factory=list)      # pass 1, one per seed
    refined: dict[int, Path] = field(default_factory=dict)  # by image index
    refining: int | None = None
    timings: dict[str, Any] = field(default_factory=dict)

    @property
    def seeds(self) -> list[int]:
        return [self.request["seed"] + i for i in range(self.request["count"])]

    def progress(self, step: int, steps: int) -> None:
        self.step, self.steps = step, steps

    def status(self) -> dict[str, Any]:
        end = self.finished or time.monotonic()
        return {"id": self.id, "stage": self.stage, "step": self.step, "steps": self.steps,
                "count": self.request["count"], "elapsed": round(end - self.started, 1),
                "error": self.error, "rewritten": self.request.get("rewritten"),
                "refining": self.refining,
                "images": [{"n": n, "seed": seed, "refined": n in self.refined}
                           for n, seed in enumerate(self.seeds[:len(self.previews)])]}


def text(body: dict[str, Any], key: str, required: bool = False) -> str | None:
    value = body.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required: raise BadRequest(f"{key} is required")
        return None
    if not isinstance(value, str): raise BadRequest(f"{key} must be text")
    return value.strip()


def number(body: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    value = body.get(key)
    if value is None or value == "": return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise BadRequest(f"{key} must be a number") from None
    if not lo <= result <= hi: raise BadRequest(f"{key} must be between {lo:g} and {hi:g}")
    return result


class PocServer(ThreadingHTTPServer):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__((HOST, PORT), Handler)
        self.cfg = train_config.load(args.config)
        self.lora: Lora = args.lora
        self.refine: Lora = args.refine
        self.strength: float = args.strength
        self.config_path: Path = args.config
        self.rewriter_id: str | None = None if args.rewriter == "none" else args.rewriter
        self.rewriter: Rewriter | None = None
        self.jobs: dict[str, Job] = {}
        self.running: Job | None = None  # the job whose task holds the GPU
        self.lock = threading.Lock()

    def load(self) -> None:
        log("loading the models and LoRAs")
        self.tokenizer: Any = T5Tokenizer.from_pretrained(self.cfg.model, subfolder="tokenizer_3")
        self.generator = Generator(self.cfg, [self.lora, self.refine])
        if self.rewriter_id:
            log(f"loading the prompt rewriter {self.rewriter_id}")
            self.rewriter = Rewriter(self.rewriter_id)
        # Their warnings would bury the server's lines. The known one: CLIP cuts at 77 tokens.
        diffusers_logging.set_verbosity_error()
        transformers_logging.set_verbosity_error()
        log("compiling: a few short warm-up renders")
        t = time.monotonic()
        self.generator.warm_up(self.lora, self.refine, self.strength)
        log(f"compiled in {time.monotonic() - t:.0f} s")

    def defaults(self) -> dict[str, Any]:
        running = self.running
        return {"lora": self.lora.label, "refine": self.refine.label,
                "lora_scale": self.lora.scale, "refine_scale": self.refine.scale,
                "strength": self.strength, "max_count": MAX_COUNT,
                "negative": DEFAULT_NEGATIVE, "rewriter": self.rewriter_id,
                "running": running.id if running else None}

    def parse(self, body: dict[str, Any]) -> dict[str, Any]:
        """The request's fields, checked; BadRequest says what is wrong."""
        card_type = prompts.normalize_type_line(text(body, "type", required=True) or "")
        color = (text(body, "color", required=True) or "").upper()
        if color != "C" and (set(color) - set(prompts.COLOR_NAMES)):
            raise BadRequest("color takes the letters W, U, B, R and G, or C alone for colorless")
        seed = body.get("seed")
        request = {
            "type": card_type, "color": color,
            "name": text(body, "name"), "caption": text(body, "caption"),
            "count": int(number(body, "count", 4, 1, MAX_COUNT)),
            "seed": int(number(body, "seed", 0, 0, 2**31)) if seed not in (None, "")
                    else random.randrange(2**31),
            "negative": text(body, "negative"),
            "lora_scale": number(body, "lora_scale", self.lora.scale, 0, 2),
            "refine_scale": number(body, "refine_scale", self.refine.scale, 0, 2),
            "strength": number(body, "strength", self.strength, 0.01, 1),
            # Only a caption is rewritten; without one the card fields go in as they are.
            "rewrite": bool(body.get("rewrite")) and self.rewriter is not None
                       and text(body, "caption") is not None,
        }
        self.check_length(request)
        return request

    def check_length(self, request: dict[str, Any]) -> None:
        tokens = len(self.tokenizer(self.card(request).t5).input_ids)
        if tokens > self.cfg.t5_max_tokens:
            raise BadRequest(f"the prompt is {tokens} T5 tokens, the limit is "
                             f"{self.cfg.t5_max_tokens}. Shorten the caption.")

    @staticmethod
    def card(request: dict[str, Any]) -> prompts.EncoderPrompts:
        """The encoder prompts: the rewritten short and long captions once there are any,
        otherwise the user's caption for every encoder."""
        color = prompts.color_text(request["color"])
        rewritten = request.get("rewritten")
        if rewritten:
            return prompts.generation_prompts(request["type"], color, request["name"],
                                              rewritten["short"], rewritten["long"])
        return prompts.generation_prompts(request["type"], color, request["name"],
                                          request["caption"])

    def start(self, request: dict[str, Any]) -> Job | None:
        """Start the request's pass 1 in the background, or None while the GPU is busy."""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name, n = f"serve-{stamp}", 1
        while name in self.jobs or (GENERATED_DIR / name).exists():
            n += 1
            name = f"serve-{stamp}-{n}"
        job = Job(name, GENERATED_DIR / name, request)
        stage = "rewrite" if request["rewrite"] else "pass 1"
        if not self.launch(job, stage, lambda: self.compose(job)): return None
        self.jobs[job.id] = job
        return job

    def start_refine(self, job: Job, n: int) -> bool:
        """Refine image `n` of a finished pass 1 in the background; False while the GPU is busy.
        An image already refined is left as it is."""
        if not 0 <= n < len(job.previews) or job.stage == "error":
            raise BadRequest(f"{job.id} has no image {n} to refine")
        if n in job.refined: return True
        return self.launch(job, "refine", lambda: self.refine_one(job, n), refining=n)

    def launch(self, job: Job, stage: str, task: Callable[[], None],
               refining: int | None = None) -> bool:
        """Run `task` on a thread if nothing else is running."""
        with self.lock:
            if self.running is not None: return False
            self.running = job
            job.stage, job.refining, job.error = stage, refining, None
            job.step = job.steps = 0
            job.started, job.finished = time.monotonic(), None
        threading.Thread(target=self.run_task, args=(job, task), daemon=True).start()
        return True

    def run_task(self, job: Job, task: Callable[[], None]) -> None:
        try:
            task()
            job.stage = "done"
        except Exception as e:  # shown on the page; the server keeps running
            job.error = f"{type(e).__name__}: {e}"
            job.stage = "done" if job.previews else "error"
            log(f"{job.id}: failed, {job.error}")
        finally:
            job.finished = time.monotonic()
            job.refining = None
            if job.folder.exists(): self.save(job)
            with self.lock:
                self.running = None
        if job.error is None:
            log(f"{job.id}: done in {job.finished - job.started:.0f} s -> {job.folder}")

    def compose(self, job: Job) -> None:
        """Rewrite the caption if asked, then pass 1 for every seed, as one batch."""
        r = job.request
        (job.folder / "images").mkdir(parents=True)
        torch.cuda.reset_peak_memory_stats()

        if r["rewrite"]:
            assert self.rewriter is not None  # parse() allows a rewrite only with one
            t = time.monotonic()
            r["rewritten"] = self.rewriter(r["type"], prompts.color_text(r["color"]),
                                           r["name"], r["caption"])
            job.timings["rewrite_s"] = round(time.monotonic() - t, 2)
            log(f"{job.id}: rewritten in {job.timings['rewrite_s']} s")
            self.check_length(r)
            job.stage = "pass 1"

        card = self.card(r)
        log(f"{job.id}: {r['count']} x {card.t5!r}")
        lora = Lora(self.lora.path, r["lora_scale"])
        t = time.monotonic()
        images = self.generator.compose(lora, [card] * r["count"], job.seeds, r["negative"],
                                        on_step=job.progress)
        job.timings["pass1_s"] = round(time.monotonic() - t, 2)
        for image, seed in zip(images, job.seeds, strict=True):
            path = job.folder / "images" / f"seed-{seed}.png"
            image.save(path)
            job.previews.append(path)
        grid(images).save(job.folder / f"{lora.label}.png")

    def refine_one(self, job: Job, n: int) -> None:
        r = job.request
        seed = job.seeds[n]
        refine = Lora(self.refine.path, r["refine_scale"])
        image = Image.open(job.previews[n]).convert("RGB")
        t = time.monotonic()
        [result] = self.generator.refine([image], refine, [self.card(r)], [seed], r["strength"],
                                         r["negative"], on_step=job.progress)
        job.timings.setdefault("refine_s", {})[str(seed)] = round(time.monotonic() - t, 2)
        path = job.folder / "images" / f"seed-{seed}-refined.png"
        result.save(path)
        job.refined[n] = path

    def save(self, job: Job) -> None:
        r = job.request
        settings = {
            **r, "config": str(self.config_path),
            # As mtggen-generate writes them, so mtggen-view-samples can read the folder: the
            # grid is pass 1 only. Refined images are single files, images/seed-*-refined.png.
            "loras": [Lora(self.lora.path, r["lora_scale"]).label], "refine": [],
            "refine_with": Lora(self.refine.path, r["refine_scale"]).label,
            "refined_seeds": sorted(job.seeds[n] for n in job.refined),
            "timings": job.timings,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "error": job.error,
        }
        (job.folder / "settings.json").write_text(json.dumps(settings, indent=1))


class Handler(BaseHandler):
    """The caption viewer's handler (`send`, `send_json`) with this server's routes."""

    def do_GET(self) -> None:
        server = cast(PocServer, self.server)
        url = urlparse(self.path)
        params = {name: values[0] for name, values in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/config":
                self.send_json(server.defaults())
            elif url.path == "/api/status":
                self.send_json(server.jobs[params["id"]].status())
            elif url.path == "/image":
                job, n = server.jobs[params["id"]], int(params["n"])
                path = job.refined[n] if params.get("refined") else job.previews[n]
                self.send(path.read_bytes(), "image/png")
            else:
                self.send_json({"error": f"no page {url.path}"}, HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (LookupError, ValueError, OSError) as e:
            self.send_json({"error": f"not found: {e}"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        server = cast(PocServer, self.server)
        path = urlparse(self.path).path
        if path not in ("/api/generate", "/api/refine"):
            self.send_json({"error": f"no page {self.path}"}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict): raise BadRequest("the body must be a JSON object")
            if path == "/api/generate":
                job = server.start(server.parse(body))
            else:
                job = server.jobs.get(str(body.get("id")))
                if job is None: raise BadRequest(f"no request {body.get('id')!r}")
                if not server.start_refine(job, int(body.get("n", -1))): job = None
        except (BadRequest, json.JSONDecodeError, ValueError, TypeError) as e:
            self.send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            return
        if job is None:
            self.send_json({"error": "busy: a request is still running"}, HTTPStatus.CONFLICT)
        else:
            self.send_json({"id": job.id})


def log(message: str) -> None:
    print(f"serve-poc: {message}", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Serve the proof-of-concept generation page.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                   help="Training config for the model, size, steps and guidance "
                        "(default: configs/lora-large-r64.toml).")
    p.add_argument("--lora", type=parse_lora, default=DEFAULT_LORA, metavar="LORA",
                   help="Pass 1 LoRA, PATH[@SCALE] or none "
                        "(default: $SCRATCHDIR/runs/lora-large-r64 step 8000 @1).")
    p.add_argument("--refine", type=parse_lora, default=DEFAULT_REFINE, metavar="LORA",
                   help="Refine LoRA, PATH[@SCALE] or none "
                        "(default: $SCRATCHDIR/runs/lora-large-2x-r64 step 8000 @0.2).")
    p.add_argument("--strength", type=parse_strength, default=DEFAULT_STRENGTH,
                   help=f"Refine strength (default: {DEFAULT_STRENGTH}).")
    p.add_argument("--rewriter", default=rewrite.DEFAULT_MODEL,
                   help="Text LLM that rewrites captions into the training-caption style, "
                        f"or none (default: {rewrite.DEFAULT_MODEL}).")
    args = p.parse_args(argv)

    try:
        server = PocServer(args)
    except OSError as e:
        raise SystemExit(f"serve-poc: can't listen on {HOST}:{PORT} ({e.strerror}). "
                         "Is another server already running?") from e

    server.load()
    log(f"serving http://{HOST}:{PORT}/ on {os.uname().nodename} (Ctrl+C to stop)")
    log(f"on the PC: mtggen-connect-poc {os.uname().nodename}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
