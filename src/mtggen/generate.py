"""The generate stage: compare LoRA checkpoints and test two-pass generation (README, "Generation").

    mtggen-generate --config configs/lora-large-r64.toml --out_name compare \\
        --loras none <run>/checkpoints/step-0007500 <run>/checkpoints/step-0010500
    mtggen-generate --config configs/lora-large-r64.toml --out_name refine \\
        --loras <run>/checkpoints/step-0007500 \\
        --refine none <run>/checkpoints/step-0007500@0.5 --refine_strength 0.35 0.45

A LoRA is written PATH or PATH@SCALE (scale 1 by default); "none" is the base model.

Pass 1 renders the fixed sample prompts once per --loras entry, with the training grids' seeds
and settings, so a checkpoint's grid is comparable to the one from its run (--seed picks other
seeds). With --type and --color (and optionally --name, --caption) it renders that card --count
times instead. Pass 2 (--refine) upscales those images 2x and partly redraws them (img2img), once
per --refine entry and strength.

Outputs in `data/generated/<out_name>/`: settings.json and one grid per variant,
`<lora>.png` and `<lora>__<refine lora>__s<strength>.png`.
"""

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import torch
from diffusers.utils import logging as diffusers_logging
from PIL import Image
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from transformers import T5Tokenizer
from transformers.utils import logging as transformers_logging

from mtggen import data, prompts, train_config
from mtggen.fetch import PROJECT_ROOT, SNAPSHOT_DIR
from mtggen.stats import latest_snapshot
from mtggen.train import Models, grid, load_sample_prompts
from mtggen.train_config import TrainConfig

GENERATED_DIR = PROJECT_ROOT / "data" / "generated"
LORA_FILE = "pytorch_lora_weights.safetensors"  # what save_lora_weights writes in a checkpoint
UPSCALE = 2
# Images per pipeline call. By estimate, 8 pass-1 images fit next to the models on an A40
MAX_BATCH = 8


class Lora(NamedTuple):
    path: Path | None  # None = the base model
    scale: float

    @property
    def label(self) -> str:
        """runs/lora-large-r64/checkpoints/step-0007500 at 0.5 -> lora-large-r64-step-0007500@0.5"""
        if self.path is None: return "none"
        return f"{self.path.parent.parent.name}-{self.path.name}@{self.scale:g}"


def parse_lora(value: str) -> Lora:
    if value == "none": return Lora(None, 0.0)
    path, _, scale = value.partition("@")
    checkpoint = Path(path).resolve()
    if not (checkpoint / LORA_FILE).exists():
        raise argparse.ArgumentTypeError(f"no {LORA_FILE} in {checkpoint}")
    try:
        return Lora(checkpoint, float(scale or 1.0))
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad LoRA scale in {value!r}") from None


def parse_strength(value: str) -> float:
    strength = float(value)
    if not 0 < strength <= 1: raise argparse.ArgumentTypeError("a strength is in (0, 1]")
    return strength


OnStep = Callable[[int, int], None]  # (step done, steps in this call)
OnDone = Callable[[int], None]       # images finished by the batch that just ended


class Generator:
    """SD3.5 with every needed LoRA loaded once; each call picks the LoRA it uses.

    Images are rendered in batches of up to MAX_BATCH, each with its own seed, so a seed gives
    the same starting noise as when it is rendered alone.
    """

    def __init__(self, cfg: TrainConfig, loras: Sequence[Lora]) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda")

        models = Models(cfg.model, self.device, torch.bfloat16, cfg.t5_max_tokens)
        self.transformer = models.transformer.eval()
        # Two recipes over the same loaded models, so they share the weights and the active LoRA.
        self.text2img = models.pipeline(self.transformer)
        self.img2img = models.img2img_pipeline(self.transformer)
        # One image at a time through the VAE, so its memory doesn't grow with the batch.
        models.vae.enable_slicing()

        paths = dict.fromkeys(lora.path for lora in loras if lora.path)
        self.adapters = {path: f"lora{i}" for i, path in enumerate(paths)}
        for path, name in self.adapters.items():
            self.text2img.load_lora_weights(str(path), weight_name=LORA_FILE, adapter_name=name)
        self.compile()

    def compile(self) -> None:
        """Regional compilation: each transformer block is compiled, not the whole model, so it
        compiles once for all 38 blocks. Done after the LoRAs are loaded, so they are compiled in.
        A new LoRA scale, batch size or image size compiles again on first use (tens of seconds),
        which `warm_up` does at startup for the server's defaults."""
        torch._dynamo.config.recompile_limit = 64
        for block in self.transformer.transformer_blocks:
            block.compile()

    def run(self, pipe: Any, lora: Lora, ps: Sequence[prompts.EncoderPrompts],
            seeds: Sequence[int], negative: str | None, steps: int | None = None,
            on_step: OnStep | None = None, on_done: OnDone | None = None,
            images: Sequence[Image.Image] | None = None, **kwargs: Any) -> list[Image.Image]:
        """One image per (prompt, seed), MAX_BATCH per pipeline call. `images` are img2img's
        inputs, one per seed; `kwargs` go to every call."""
        if len(ps) != len(seeds):
            raise ValueError(f"{len(ps)} prompts for {len(seeds)} seeds; one prompt per seed")
        # Switch the shared transformer to this LoRA (nothing is reloaded).
        if lora.path is None:
            self.transformer.disable_lora()
        else:
            self.transformer.enable_lora()
            self.transformer.set_adapters(self.adapters[lora.path], lora.scale)

        def callback(pipe: Any, i: int, t: Any, tensors: dict[str, Any]) -> dict[str, Any]:
            if on_step: on_step(i + 1, pipe.num_timesteps)
            return tensors

        out: list[Image.Image] = []
        for start in range(0, len(seeds), MAX_BATCH):
            part = slice(start, start + MAX_BATCH)
            if images is not None: kwargs["image"] = images[part]
            generators = [torch.Generator(self.device).manual_seed(seed) for seed in seeds[part]]
            batch = ps[part]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = pipe(prompt=[p.clip_l for p in batch],
                              prompt_2=[p.clip_g for p in batch],
                              prompt_3=[p.t5 for p in batch],
                              negative_prompt=[negative] * len(batch) if negative else None,
                              num_inference_steps=steps or self.cfg.outputs.sample_steps,
                              guidance_scale=self.cfg.outputs.guidance,
                              max_sequence_length=self.cfg.t5_max_tokens,
                              generator=generators, callback_on_step_end=callback, **kwargs)
            out += result.images
            if on_done: on_done(len(batch))
        return out

    def compose(self, lora: Lora, ps: Sequence[prompts.EncoderPrompts], seeds: Sequence[int],
                negative: str | None = None, steps: int | None = None,
                on_step: OnStep | None = None, on_done: OnDone | None = None,
                ) -> list[Image.Image]:
        """Pass 1: text to image at the training size, one image per (prompt, seed)."""
        width, height = self.cfg.size
        return self.run(self.text2img, lora, ps, seeds, negative, steps, on_step, on_done,
                        width=width, height=height)

    def refine(self, images: Sequence[Image.Image], lora: Lora,
               ps: Sequence[prompts.EncoderPrompts], seeds: Sequence[int], strength: float,
               negative: str | None = None, steps: int | None = None,
               on_step: OnStep | None = None, on_done: OnDone | None = None,
               ) -> list[Image.Image]:
        """Pass 2: upscale, add noise up to `strength`, denoise the remaining steps."""
        u_width, u_height = images[0].width * UPSCALE, images[0].height * UPSCALE
        upscaled = [image.resize((u_width, u_height), Image.Resampling.LANCZOS)
                    for image in images]
        return self.run(self.img2img, lora, ps, seeds, negative, steps, on_step, on_done,
                        images=upscaled, strength=strength, width=u_width, height=u_height)

    def warm_up(self, lora: Lora, refine: Lora | None, strength: float) -> None:
        """Compile what the defaults use, with a few steps: pass 1 at batch 1 and 2 (after two
        sizes the batch dimension is compiled as dynamic) and a refine of one image."""
        p = prompts.generation_prompts("Creature — Wolf", "black")
        composed = self.compose(lora, [p], [0], steps=2)
        self.compose(lora, [p, p], [0, 1], steps=2)
        if refine is not None:
            self.refine(composed, refine, [p], [0], strength, steps=max(2, round(2 / strength)))


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render the fixed sample prompts with one or more LoRA checkpoints, "
                    "optionally refined at 2x size. A LoRA is PATH, PATH@SCALE or none.")
    p.add_argument("--config", type=Path, required=True,
                   help="Training config to take the model, size, seed, steps and guidance from.")
    p.add_argument("--out_name", type=str, required=True,
                   help="Output folder data/generated/<out_name>/.")
    p.add_argument("--loras", type=parse_lora, nargs="+", required=True, metavar="LORA",
                   help="Pass 1: checkpoint folders to compare.")
    p.add_argument("--refine", type=parse_lora, nargs="+", default=[], metavar="LORA",
                   help="Pass 2: LoRAs to refine every pass-1 image with (default: no pass 2).")
    p.add_argument("--refine_strength", type=parse_strength, nargs="+", default=[0.4],
                   help="Pass 2: how much is redrawn, 0-1 (default: 0.4).")
    p.add_argument("--negative", type=str, default=None,
                   help='Negative prompt, e.g. "text, letters, signature, watermark".')
    p.add_argument("--type", type=str, default=None,
                   help='Render this card instead of the fixed sample prompts, e.g. "Land". '
                        "Needs --color.")
    p.add_argument("--color", type=str, default=None,
                   help="The card's colors as WUBRG letters, e.g. WU, or C for colorless. "
                        "Needs --type.")
    p.add_argument("--name", type=str, default=None, help="The card's name (optional).")
    p.add_argument("--caption", type=str, default=None,
                   help="Description of the card's art (optional).")
    p.add_argument("--count", type=int, default=4,
                   help="Images of the --type card, one seed each (default: 4).")
    p.add_argument("--seed", type=int, default=None,
                   help="Base seed; image i uses seed + i (default: the config's seed, "
                        "as in the training grids).")
    p.add_argument("--snapshot_id", type=str, default=None,
                   help="Snapshot the sample prompts' cards come from (default: newest local).")
    args = p.parse_args(argv)
    custom = any(v is not None for v in (args.type, args.color, args.name, args.caption))
    if custom and not (args.type and args.color):
        p.error("a custom card needs both --type and --color")
    if args.color:
        args.color = args.color.upper()
        if args.color != "C" and set(args.color) - set(prompts.COLOR_NAMES):
            p.error("--color takes the letters W, U, B, R and G, or C alone for colorless")
    if args.count < 1: p.error("--count must be at least 1")
    return args


def check_t5_length(cfg: TrainConfig, prompt: str) -> None:
    """Stop if T5 would cut the prompt. Loads only the tokenizer, so it fails before the models."""
    tokenizer: Any = T5Tokenizer.from_pretrained(cfg.model, subfolder="tokenizer_3")
    tokens = len(tokenizer(prompt).input_ids)
    if tokens > cfg.t5_max_tokens:
        raise SystemExit(f"generate: the prompt is {tokens} T5 tokens, the limit is "
                         f"{cfg.t5_max_tokens}. Shorten --caption.")


def generate(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = train_config.load(args.config)
    out = GENERATED_DIR / args.out_name
    if out.exists():
        raise SystemExit(f"generate: {out} already exists. Choose another --out_name.")

    if args.type:
        card = prompts.generation_prompts(args.type, prompts.color_text(args.color),
                                          args.name, args.caption)
        check_t5_length(cfg, card.t5)
        sample_prompts = [card] * args.count
    else:
        args.snapshot_id = args.snapshot_id or latest_snapshot()  # recorded in settings.json
        snapshot = SNAPSHOT_DIR / args.snapshot_id
        records = data.with_captions(data.training_records(data.load_manifest(snapshot)),
                                     data.load_captions(snapshot, cfg.captions))
        sample_prompts, _ = load_sample_prompts(records)

    if args.seed is None: args.seed = cfg.seed  # recorded in settings.json
    generator = Generator(cfg, [*args.loras, *args.refine])

    out.mkdir(parents=True)
    settings = {**vars(args), "loras": [lora.label for lora in args.loras],
                "refine": [lora.label for lora in args.refine]}
    (out / "settings.json").write_text(json.dumps(settings, indent=1, default=str))

    # Their warnings break the progress bars. The known one: CLIP cuts long captions at 77 tokens.
    diffusers_logging.set_verbosity_error()
    transformers_logging.set_verbosity_error()

    progress = Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    )
    seeds = [args.seed + i for i in range(len(sample_prompts))]

    def advance(description: str) -> OnDone:
        task = progress.add_task(description, total=len(sample_prompts))
        return lambda n: progress.advance(task, n)

    with progress:
        for lora in args.loras:
            composed = generator.compose(lora, sample_prompts, seeds, args.negative,
                                         on_done=advance(lora.label))
            grid(composed).save(out / f"{lora.label}.png")

            for refine in args.refine:
                for strength in args.refine_strength:
                    name = f"{lora.label}__{refine.label}__s{strength:g}"
                    refined = generator.refine(composed, refine, sample_prompts, seeds, strength,
                                               args.negative, on_done=advance(name))
                    grid(refined).save(out / f"{name}.png")

    print(f"generate: done -> {out}", flush=True)


if __name__ == "__main__":
    generate()
