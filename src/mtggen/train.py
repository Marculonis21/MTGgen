"""The train stage: fine-tune SD3.5 Medium with LoRA (docs/training-spec.md).

    accelerate launch --num_processes 1 -m mtggen.train --config configs/lora-r64.toml
    accelerate launch --num_processes 1 -m mtggen.train --config configs/lora-r64.toml --resume

Settings come from the config file (`train_config`); the run name defaults to its file name.

1. Prep: VAE latents of every training and holdout Artwork are cached once per snapshot and
   size in `<snapshot>/latents/<W>x<H>/<id>.pt`; Artworks already there are skipped.
2. Training: rectified flow on the cached latents. The text encoders run live, because prompt
   dropout (`prompts.training_prompts`) makes every step's text different.
3. Outputs in `data/runs/<run_name>/`: config.toml (the copy the run uses), holdout.json
   (the holdout ids and their snapshot), metrics.jsonl, samples/step-*.png (plus
   reference.png with the original art), checkpoints/step-*/.

A run stops at `max_hours` (keep it under the job's walltime) or --max_steps and saves a
checkpoint; `--resume` continues from the latest one, with the run folder's config copy.
"""

import argparse
import json
import math
import random
import shutil
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator  # type: ignore[import-untyped]
from accelerate.utils import DataLoaderConfiguration, set_seed  # type: ignore[import-untyped]
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    SD3Transformer2DModel,
    StableDiffusion3Img2ImgPipeline,
    StableDiffusion3Pipeline,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params
from diffusers.utils.state_dict_utils import convert_unet_state_dict_to_peft
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPTextModelWithProjection, CLIPTokenizer, T5EncoderModel, T5Tokenizer

from mtggen import data, prompts, train_config
from mtggen.fetch import PROJECT_ROOT, SNAPSHOT_DIR
from mtggen.stats import latest_snapshot
from mtggen.train_config import Flow, TrainConfig

RUNS_DIR = PROJECT_ROOT / "data" / "runs"
SAMPLE_PROMPTS = Path(__file__).with_name("sample_prompts.json")

# Attention projections of every MMDiT block (attn and Medium's extra attn2), image and text side.
LORA_TARGETS = [
    "to_q", "to_k", "to_v", "to_out.0",
    "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
]

CLIP_MAX_TOKENS = 77

# --- Models ---------------------------------------------------------------------------------

class Models:
    """The frozen parts of SD3.5 plus the transformer that is trained."""

    def __init__(self, model_id: str, device: torch.device, dtype: torch.dtype, t5_max_tokens: int) -> None:
        def part(cls: Any, sub: str, **kw: Any) -> Any:
            return cls.from_pretrained(model_id, subfolder=sub, **kw)

        self.tok_l = part(CLIPTokenizer, "tokenizer")
        self.tok_g = part(CLIPTokenizer, "tokenizer_2")
        self.tok_t5 = part(T5Tokenizer, "tokenizer_3")  # transformers 5: the fast tokenizer
        self.clip_l = part(CLIPTextModelWithProjection, "text_encoder", torch_dtype=dtype)
        self.clip_g = part(CLIPTextModelWithProjection, "text_encoder_2", torch_dtype=dtype)
        self.t5 = part(T5EncoderModel, "text_encoder_3", torch_dtype=dtype)
        self.vae = part(AutoencoderKL, "vae", torch_dtype=torch.float32)
        self.scheduler = part(FlowMatchEulerDiscreteScheduler, "scheduler")
        self.transformer = part(SD3Transformer2DModel, "transformer", torch_dtype=dtype)

        self.t5_max_tokens = t5_max_tokens

        for frozen in (self.clip_l, self.clip_g, self.t5, self.vae, self.transformer):
            frozen.requires_grad_(False)
            frozen.to(device)
        for encoder in (self.clip_l, self.clip_g, self.t5, self.vae):
            encoder.eval()
        self.device = device

    @torch.no_grad()
    def encode_text(self, batch: Sequence[prompts.EncoderPrompts]) -> tuple[torch.Tensor, torch.Tensor]:
        """(prompt_embeds, pooled) the way StableDiffusion3Pipeline builds them: CLIP-L and CLIP-G
        penultimate hidden states side by side, zero-padded to T5's width, followed by T5's."""

        def clip(tokenizer: Any, encoder: Any, texts: list[str]) -> tuple[torch.Tensor, Any]:
            ids = tokenizer(texts, padding="max_length", max_length=CLIP_MAX_TOKENS, truncation=True, return_tensors="pt").input_ids.to(self.device)
            out = encoder(ids, output_hidden_states=True)
            return out.hidden_states[-2], out[0]

        def t5(texts: list[str]) -> Any:
            ids = self.tok_t5(texts, padding="max_length", max_length=self.t5_max_tokens,
                                 truncation=True, return_tensors="pt").input_ids.to(self.device)
            tokens = self.t5(ids)[0]
            return tokens

        l_tokens, l_pooled = clip(self.tok_l, self.clip_l, [p.clip_l for p in batch])
        g_tokens, g_pooled = clip(self.tok_g, self.clip_g, [p.clip_g for p in batch])
        t5_tokens = t5([p.t5 for p in batch])

        clip_tokens = torch.cat([l_tokens, g_tokens], dim=-1)
        clip_tokens = F.pad(clip_tokens, (0, t5_tokens.shape[-1] - clip_tokens.shape[-1]))
        return torch.cat([clip_tokens, t5_tokens], dim=-2), torch.cat([l_pooled, g_pooled], dim=-1)

    def pipeline(self, transformer: Any) -> Any:
        pipe: Any = StableDiffusion3Pipeline(  # type: ignore[no-untyped-call]
            transformer=transformer,
            scheduler=FlowMatchEulerDiscreteScheduler.from_config(  # type: ignore[no-untyped-call]
                self.scheduler.config),
            vae=self.vae,
            text_encoder=self.clip_l, tokenizer=self.tok_l,
            text_encoder_2=self.clip_g, tokenizer_2=self.tok_g,
            text_encoder_3=self.t5, tokenizer_3=self.tok_t5,
        )
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def img2img_pipeline(self, transformer: Any) -> Any:
        """Image-to-image with the same loaded models as `pipeline`; nothing is copied."""
        pipe: Any = StableDiffusion3Img2ImgPipeline(  # type: ignore[no-untyped-call]
            **self.pipeline(transformer).components)
        pipe.set_progress_bar_config(disable=True)
        return pipe


# --- Prep: latent cache ---------------------------------------------------------------------

def to_tensor(image: Image.Image) -> torch.Tensor:
    """PIL RGB -> float tensor (3, H, W) in [-1, 1], the VAE's input range."""
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1)


def latent_path(latent_dir: Path, record: dict[str, Any]) -> Path:
    return latent_dir / f"{record['id']}.pt"


@torch.no_grad()
def prepare_latents(
    accel: Accelerator,
    models: Models,
    snapshot: Path,
    records: list[dict[str, Any]],
    size: tuple[int, int],
    batch_size: int,
    num_workers: int,
) -> Path:
    """Encode every record not yet cached. Each process takes its own share."""
    latent_dir = snapshot / "latents" / f"{size[0]}x{size[1]}"

    latent_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in records if not latent_path(latent_dir, r).exists()]
    log(accel, f"latents: {len(records) - len(todo)} cached, {len(todo)} to encode -> {latent_dir}")

    mine = todo[accel.process_index::accel.num_processes]
    dataset = data.ArtworkDataset(snapshot, mine, size, transform=to_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=list)

    with progress_bar(accel) as progress:
        task = progress.add_task("latents (process 0 only)", total=len(mine))
        for items in loader:
            images = torch.stack([item["image"] for item in items]).to(accel.device)
            means = models.vae.encode(images).latent_dist.mean
            for item, mean in zip(items, means, strict=True):
                path = latent_path(latent_dir, item["record"])
                tmp = path.with_suffix(".tmp")
                torch.save(mean.to(torch.float16).cpu().clone(), tmp)
                tmp.replace(path)  # a torn file never looks cached
            progress.update(task, advance=len(items))
    accel.wait_for_everyone()

    return latent_dir


class LatentDataset(Dataset[dict[str, Any]]):
    def __init__(self, records: list[dict[str, Any]], latent_dir: Path) -> None:
        self.records = records
        self.latent_dir = latent_dir

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        latent = torch.load(latent_path(self.latent_dir, record), weights_only=True)
        return {"record": record, "latent": latent}


def collate_latents(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], torch.Tensor]:
    return [item["record"] for item in items], torch.stack([item["latent"] for item in items])


def check_clip_lengths(accel: Accelerator, models: Models, records: list[dict[str, Any]]) -> None:
    """Log how many full CLIP prompts (all metadata + short caption) CLIP would truncate."""
    texts = [prompts.build_prompt(r["type_line"], prompts.color_text(r["color"]), r["name"],
                                  r["short"]) for r in records]
    lengths = sorted(len(ids) for ids in models.tok_l(texts).input_ids)
    over = sum(n > CLIP_MAX_TOKENS for n in lengths)
    log(accel, f"CLIP prompt tokens: median {lengths[len(lengths) // 2]}, max {lengths[-1]}, "
               f"{over} of {len(lengths)} over {CLIP_MAX_TOKENS} (truncated)")


# --- Samples --------------------------------------------------------------------------------

def load_sample_prompts(
    records: list[dict[str, Any]],
) -> tuple[list[prompts.EncoderPrompts], list[dict[str, Any] | None]]:
    """The fixed sample prompts, and for each the Artwork it comes from (None if invented)."""

    entries = json.loads(SAMPLE_PROMPTS.read_text(encoding="utf-8"))

    ids = {r["id"]: r for r in records}

    encoder_prompts, sources = [], []
    for entry in entries:
        record = None  # reset every entry, or an invented one would reuse the previous card
        if "id" in entry:
            record = ids.get(entry["id"])
            if record is None:
                raise SystemExit(f"train: sample prompt Artwork {entry['id']} is not in the data")

        fields = record or entry

        # "both" (the default, used by invented cards), "short", "long" or "none"
        mode = entry.get("caption", "both")
        short = fields.get("short") if mode in ("both", "short") else None
        long = fields.get("long") if mode in ("both", "long") else None

        encoder_prompts.append(prompts.generation_prompts(fields["type_line"], 
                                                          prompts.color_text(fields["color"]), 
                                                          fields["name"],
                                                          short, 
                                                          long))
        sources.append(record)

    return encoder_prompts, sources


def grid(images: list[Image.Image], cols: int = 4) -> Image.Image:
    w, h = images[0].size
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (cols * w, rows * h), "black")
    for i, image in enumerate(images):
        sheet.paste(image, ((i % cols) * w, (i // cols) * h))
    return sheet


@torch.no_grad()
def render_samples(
    accel: Accelerator,
    models: Models,
    transformer: Any,
    sample_prompts: list[prompts.EncoderPrompts],
    out: Path,
    cfg: TrainConfig,
    progress: Progress,
) -> None:
    """One grid of the fixed prompts, with fixed seeds so grids compare across steps.

    Its bar goes into the training loop's `progress`, since rich shows one live display at a time.
    """
    if accel.is_main_process:
        model = accel.unwrap_model(transformer)
        model.eval()
        pipe = models.pipeline(model)
        width, height = cfg.size
        images = []
        task = progress.add_task(f"samples {out.stem}", total=len(sample_prompts))
        for i, p in enumerate(sample_prompts):
            generator = torch.Generator(accel.device).manual_seed(cfg.seed + i)
            with torch.autocast(accel.device.type, dtype=torch.bfloat16):
                result = pipe(prompt=p.clip_l, prompt_2=p.clip_g, prompt_3=p.t5,
                              width=width, height=height,
                              num_inference_steps=cfg.outputs.sample_steps,
                              guidance_scale=cfg.outputs.guidance,
                              max_sequence_length=cfg.t5_max_tokens, generator=generator)
            images.append(result.images[0])
            progress.update(task, advance=1)
        progress.remove_task(task)
        out.parent.mkdir(parents=True, exist_ok=True)
        grid(images).save(out)
        model.train()
        log(accel, f"samples -> {out}")
    accel.wait_for_everyone()


# --- Training -------------------------------------------------------------------------------

def sample_sigmas(n: int, flow: Flow, shift: float, device: torch.device) -> Any:
    """SD3's timestep sampling: logit-normal u in (0, 1), then the resolution shift."""
    u = torch.sigmoid(torch.randn(n, device=device) * flow.logit_std + flow.logit_mean)
    return shift * u / (1 + (shift - 1) * u)


def batches(loader: Any, accel: Accelerator, step: int, grad_accum: int) -> Iterator[Any]:
    """Endless micro-batches, epoch after epoch, starting where optimizer step `step` left off.

    Each epoch's order is fixed by the seedable sampler (`set_epoch`), so a resumed run skips
    exactly the batches it already trained on.
    """

    steps_per_epoch = len(loader) // grad_accum
    epoch, done = divmod(step, steps_per_epoch)
    while True:
        loader.set_epoch(epoch)
        yield from accel.skip_first_batches(loader, done * grad_accum) if done else loader
        epoch, done = epoch + 1, 0


def progress_bar(accel: Accelerator) -> Progress:
    """A rich progress bar, drawn by process 0 only (the others would repeat it)."""
    return Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        disable=not accel.is_main_process,
    )


def latest_checkpoint(run_dir: Path) -> Path | None:
    checkpoints = sorted((run_dir / "checkpoints").glob("step-*"))

    if checkpoints: 
        return checkpoints[-1]
    return None


def log(accel: Accelerator, message: str) -> None:
    if accel.is_main_process: print(f"train: {message}", flush=True)


def append_metrics(run_dir: Path, row: dict[str, Any]) -> None:
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fine-tune SD3.5 Medium with LoRA on a Snapshot. Settings come from "
                    "--config; the flags are what changes per job.")
    p.add_argument("--config", type=Path, default=None,
                   help="Training config, e.g. configs/lora-r64.toml. A resumed run uses the "
                        "copy in its run folder instead.")
    p.add_argument("--run_name", type=str, default=None,
                   help="Output folder data/runs/<run_name>/ (default: the config's file name).")
    p.add_argument("--resume", action="store_true",
                   help="Continue the run from its latest checkpoint.")
    p.add_argument("--snapshot_id", type=str, default=None,
                   help="Snapshot to train on (default: the run's own, else the newest local).")
    p.add_argument("--max_steps", type=int, default=None,
                   help="Stop after this many steps, e.g. for a short test run.")
    args = p.parse_args(argv)
    if args.config is None and args.run_name is None:
        p.error("give --config (and optionally --run_name), or --run_name with --resume")
    return args


def resolve_run(args: argparse.Namespace) -> tuple[Path, Path]:
    """(run folder, config file to use). A new run must not exist yet; a resumed one must."""
    run_dir = RUNS_DIR / (args.run_name or args.config.stem)
    saved = run_dir / "config.toml"
    if args.resume:
        if not saved.exists(): raise SystemExit(f"train: nothing to resume in {run_dir}")
        return run_dir, saved
    if saved.exists():
        raise SystemExit(f"train: {run_dir} already exists. Pass --resume to continue it, "
                         "or choose another --run_name.")
    if args.config is None: raise SystemExit("train: a new run needs --config")
    return run_dir, args.config


def train(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_dir, config_path = resolve_run(args)
    cfg = train_config.load(config_path)
    blank_image = Image.new("RGB", cfg.size, "gray")  # reference.png tile for invented cards

    # The holdout ids, and the snapshot they belong to (a resumed run keeps training on it).
    holdout_file = run_dir / "holdout.json"
    saved_snapshot = (json.loads(holdout_file.read_text())["snapshot"] if holdout_file.exists() else None)
    snapshot = SNAPSHOT_DIR / (args.snapshot_id or saved_snapshot or latest_snapshot())

    accel = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=cfg.training.grad_accum,
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=cfg.seed),
    )

    set_seed(cfg.seed, device_specific=True)
    torch.backends.cuda.matmul.allow_tf32 = True

    log(accel, f"run {run_dir.name}, config {config_path}")

    # Data prep
    (train_set, holdout_set) = data.build_dataset(snapshot, captions=cfg.captions, holdout=data.HOLDOUT_SIZE, seed=cfg.seed, size=cfg.size)
    # assert isinstance(split, tuple)  # holdout set -> (train, holdout)
    # train_set, holdout_set = split

    log(accel, f"{len(train_set)} train / {len(holdout_set)} holdout Artworks from {snapshot.name}")
    if accel.is_main_process and not args.resume:
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(config_path, run_dir / "config.toml")
        holdout_file.write_text(json.dumps({"snapshot": snapshot.name, "ids": [r["id"] for r in holdout_set.records]}, indent=1))

    models = Models(cfg.model, accel.device, torch.bfloat16, cfg.t5_max_tokens)
    if accel.is_main_process:
        check_clip_lengths(accel, models, train_set.records)

    latent_dir = prepare_latents(accel, 
                                 models, 
                                 snapshot, 
                                 train_set.records + holdout_set.records, 
                                 cfg.size, 
                                 cfg.outputs.prep_batch_size, 
                                 cfg.training.num_workers)

    vae_shift, vae_scale = models.vae.config.shift_factor, models.vae.config.scaling_factor
    shift = cfg.flow.shift if cfg.flow.shift is not None else models.scheduler.config.shift

    sample_prompts, sample_sources = load_sample_prompts(train_set.records + holdout_set.records)

    if accel.is_main_process:
        originals = [data.load_image(snapshot, r, cfg.size) if r else blank_image for r in sample_sources]
        (run_dir / "samples").mkdir(exist_ok=True)
        grid(originals).save(run_dir / "samples" / "reference.png")

    # --- LoRA on the transformer
    transformer = models.transformer
    if cfg.training.gradient_checkpointing: 
        transformer.enable_gradient_checkpointing()

    transformer.add_adapter(
        LoraConfig(r=cfg.training.rank, 
                   lora_alpha=cfg.training.rank, 
                   init_lora_weights="gaussian", 
                   target_modules=LORA_TARGETS)
    )

    # LoRA weights train in fp32
    cast_training_params(transformer, dtype=torch.float32)  
    transformer.train()

    def save_hook(models_: list[Any], weights: list[Any], output_dir: str) -> None:
        """Checkpoints hold only the LoRA weights, not the frozen 2.5B base."""
        if accel.is_main_process:
            for model in models_:
                StableDiffusion3Pipeline.save_lora_weights(
                    output_dir,
                    transformer_lora_layers=get_peft_model_state_dict(accel.unwrap_model(model))
                )
        weights.clear()

    def load_hook(models_: list[Any], input_dir: str) -> None:
        model = accel.unwrap_model(models_.pop())
        state = StableDiffusion3Pipeline.lora_state_dict(input_dir)
        state = {k.removeprefix("transformer."): v for k, v in state.items()
                 if k.startswith("transformer.")}
        peft_state = convert_unet_state_dict_to_peft(state)  # type: ignore[no-untyped-call]
        set_peft_model_state_dict(model, peft_state, adapter_name="default")
        cast_training_params(model, dtype=torch.float32)

    accel.register_save_state_pre_hook(save_hook)
    accel.register_load_state_pre_hook(load_hook)

    params = [p for p in transformer.parameters() if p.requires_grad]
    log(accel, f"LoRA rank {cfg.training.rank}: {sum(p.numel() for p in params) / 1e6:.1f}M parameters")

    optimizer = torch.optim.AdamW(params, lr=cfg.training.lr)
    # accelerate steps a prepared scheduler once per process, hence the warmup x num_processes.
    lr_schedule = get_scheduler(
        "constant_with_warmup", 
        optimizer,
        num_warmup_steps=cfg.training.warmup_steps * accel.num_processes
    )

    loader = DataLoader(
        LatentDataset(train_set.records, latent_dir), 
        batch_size=cfg.training.batch_size,
        shuffle=True, 
        num_workers=cfg.training.num_workers, 
        collate_fn=collate_latents,
        drop_last=True, 
        pin_memory=True
    )

    transformer, optimizer, loader, lr_schedule = accel.prepare(transformer, optimizer, loader, lr_schedule)

    # --- resume
    step = 0
    if args.resume and (checkpoint := latest_checkpoint(run_dir)) is not None:
        accel.load_state(str(checkpoint))
        step = int(checkpoint.name.removeprefix("step-"))
        log(accel, f"resumed from {checkpoint.name}")

    if args.max_steps and step >= args.max_steps:
        log(accel, f"already at step {step} >= --max_steps, nothing to do")
        return

    steps_per_epoch = len(loader) // cfg.training.grad_accum
    global_batch = cfg.training.batch_size * cfg.training.grad_accum * accel.num_processes
    log(accel, f"{steps_per_epoch} steps per epoch, {global_batch} Artworks per step, "
               f"{accel.num_processes} processes, shift {shift}")

    def checkpoint_now() -> None:
        accel.save_state(str(run_dir / "checkpoints" / f"step-{step:07d}"))
        log(accel, f"checkpoint step {step}")

    # Prompt dropout: its own stream per process and per resume point.
    rng = random.Random(f"{cfg.seed}:{accel.process_index}:{step}")
    start = time.monotonic()
    deadline = start + cfg.training.max_hours * 3600
    window_loss, window_steps, window_start = 0.0, 0, start

    with progress_bar(accel) as progress:  # one live display for sampling and training
        if step == 0 and cfg.outputs.sample_every:
            render_samples(accel, models, transformer, sample_prompts, 
                           run_dir / "samples" / "step-0000000.png", 
                           cfg, progress)

        epoch_task = progress.add_task(f"epoch {step // steps_per_epoch}", 
                                       total=steps_per_epoch,
                                       completed=step % steps_per_epoch)

        for records, raw in batches(loader, accel, step, cfg.training.grad_accum):
            with accel.accumulate(transformer):
                x0 = (raw.float() - vae_shift) * vae_scale
                noise = torch.randn_like(x0)
                sigmas = sample_sigmas(len(records), cfg.flow, shift, accel.device)
                s = sigmas.view(-1, 1, 1, 1)
                noisy = (1 - s) * x0 + s * noise

                batch_prompts = [prompts.training_prompts(r, cfg.dropout, rng) for r in records]
                prompt_embeds, pooled = models.encode_text(batch_prompts)

                pred = transformer(hidden_states=noisy.to(torch.bfloat16),
                                   timestep=sigmas * 1000,
                                   encoder_hidden_states=prompt_embeds,
                                   pooled_projections=pooled,
                                   return_dict=False)[0]
                loss = F.mse_loss(pred.float(), (noise - x0).float())

                accel.backward(loss)
                if accel.sync_gradients: accel.clip_grad_norm_(params, 1.0)
                optimizer.step()
                lr_schedule.step()
                optimizer.zero_grad()

            window_loss += loss.detach().item()
            if not accel.sync_gradients: continue

            step += 1
            window_steps += 1
            if step % steps_per_epoch == 0:  # a new epoch starts with the next step
                progress.reset(epoch_task, description=f"epoch {step // steps_per_epoch}")
            else:
                progress.update(epoch_task, advance=1)
            now = time.monotonic()

            if step % cfg.outputs.log_every == 0:
                mean_loss = accel.reduce(
                    torch.tensor(window_loss / (window_steps * cfg.training.grad_accum),
                                 device=accel.device), "mean").item()
                row = {"step": step, "epoch": round(step / steps_per_epoch, 3),
                       "loss": round(mean_loss, 5), "lr": lr_schedule.get_last_lr()[0],
                       "artworks_per_s": round(window_steps * global_batch / (now - window_start),
                                               2),
                       "hours": round((now - start) / 3600, 3)}
                if accel.is_main_process: append_metrics(run_dir, row)
                log(accel, " ".join(f"{k}={v}" for k, v in row.items()))
                window_loss, window_steps, window_start = 0.0, 0, now

            if cfg.outputs.sample_every and step % cfg.outputs.sample_every == 0:
                render_samples(accel, models, transformer, sample_prompts,
                               run_dir / "samples" / f"step-{step:07d}.png", cfg, progress)

            out_of_time = now > deadline or bool(args.max_steps and step >= args.max_steps)
            if step % cfg.outputs.checkpoint_every == 0 or out_of_time: checkpoint_now()
            if out_of_time: break

    log(accel, f"stopped at step {step} -> {run_dir}")
    accel.end_training()


if __name__ == "__main__":
    train()
