# Training spec: phase 2, run 1

Decisions from the phase-2 grilling session (2026-12-04). This is what `mtggen-train` implements.
Everything marked *tunable* is a key in the training config (`configs/*.toml`, see "Training run"),
with the value below as its default.

## Goal

Fine-tune a pretrained text-to-image model on the 2026-11-30 snapshot (51,439 captioned training
artworks), so it generates MTG-style art from card metadata plus an optional description. Run 1 is
a LoRA run that checks the pipeline end to end (data, prompts, sampling, resume) and gives a first
look at quality. A full fine-tune follows once run 1 works.

## Model

| | |
|---|---|
| Base | Stable Diffusion 3.5 **Medium** (2.5B MMDiT, flow matching), from Hugging Face (gated) |
| Resolution | **608×448** (`data.DEFAULT_SIZE`), latent 76×56 |
| Text encoders | CLIP-L, CLIP-G, T5-XXL, all frozen |
| VAE | frozen, used only during prep |
| Method, run 1 | **LoRA** on the transformer only, rank 64 (`peft`) |
| Method, later | full fine-tune on 4 A40s, bf16 + 8-bit AdamW (`bitsandbytes`, added then) |

Why Medium:
- It trains at 608×448 with no extra crop, because its transformer works on 16-pixel multiples.
- Stability lists it at 0.25–2 MP, and it was trained progressively from 256 px. Large was trained
  around 1 MP, and 608×448 is only 0.27 MP.
- It fits a full fine-tune on one 48 GB card.
- Its Community License allows the phase-3 service.

SD3.5 Large stays a later experiment, LoRA-only on one A40, if Medium hits a ceiling.

## Training objective

SD3's recipe, as close to its defaults as possible:

- Rectified flow: `x_t = (1 − t)·x0 + t·noise`, and the model predicts the velocity `noise − x0`, with MSE loss.
- Timesteps: logit-normal, mean 0, std 1 (*tunable*).
- The scheduler's default shift (*tunable*). This is the first setting to change if the samples look
  washed out or lack structure, since the default was set for about 1 MP.

## Data

### Records

Every stage gets its Artworks from one call, `data.build_dataset`:

```
manifest -> training filter -> one shuffle (seed) -> holdout split -> caption join + filter -> sample
```

- Training records: `data.training_records` (aspect 1.2–1.65, no `art_series`), which gives 51,439 artworks.
- Captions: `data/snapshots/<id>/captions/full-8b.jsonl`, joined on `id`. The file itself is never edited.
- **Caption filter:** drop an artwork if its `short` or `long` caption contains non-Latin script
  (Han, kana, Hangul, Cyrillic, Arabic) or the word "planeswalker" (any case). This removes exactly the
  14 known flawed rows (`data.is_clean_caption`).
- **Holdout:** `build_dataset(..., holdout=500)` returns `(train, holdout)`. Every random choice comes from one
  shuffle with the single `seed` (42): the holdout is its first 500 Artworks, and `sample` takes the next ones.
  The holdout is drawn before the caption filter, so another caption run can't move it. On the 2026-11-30
  snapshot this gives **50,925 train / 500 holdout** Artworks, with no overlap. Training never sees the holdout.
  Each run writes the ids, with the snapshot they belong to, to `holdout.json` in its run folder.

### Prep (part of `mtggen-train`, no separate command)

- The first time it runs, `mtggen-train` encodes every training and holdout image with the VAE (in fp32) and
  stores the mean of each latent as fp16, one file per Artwork: `data/snapshots/<id>/latents/608x448/<id>.pt`.
  That's about 7 GB. The VAE's shift and scale factors are applied at training time, not stored.
- Images go through the same `data.load_image` cover + center crop the captioner saw.
- Prep can resume: latents that already exist are skipped, and each file is written atomically, so an
  interrupted prep leaves no half-written latent. Later runs reuse the cache. With several GPUs, each encodes
  its own share.
- Prep also logs the real CLIP token counts of the full prompts, to check the estimate under "Template".
- **No augmentation** in run 1, not even flips. Flips and other augmentation are a later experiment.

## Prompts

### Template

```
Name: {name}; Type: {type line}; Color: {color}; Caption: {caption}
```

- `{color}` comes from the manifest `color` list, written out in WUBRG order and joined with "and":
  `["W", "U"]` → "white and blue". An empty list → "colorless". Lands stay colorless, as the manifest has
  them; their type line and caption carry what they look like.
- A dropped field disappears together with its label, e.g. `Type: Creature — Goblin Scout; Color: red`.
- Estimated CLIP length of the full template with the short caption: median 48 tokens, max ~73. It fits CLIP's
  77-token limit. (Estimated from word and punctuation counts; prep logs the real count.)

### Encoder routing

| Encoder | Gets |
|---|---|
| CLIP-L, CLIP-G | metadata + **short** caption |
| T5 | metadata + **long** caption 50% of the time, metadata + **short** caption 50% (*tunable*) |

T5 is capped at 256 tokens. At generation time:
- **One description typed:** it goes to all three encoders.
- **Short and long both given:** they're routed as in the table.

### Dropout

Each training example is drawn as follows (every rate *tunable*):

| What | Rate | Effect |
|---|---|---|
| Whole prompt | 10% | every encoder gets the empty prompt (unconditional, for classifier-free guidance) |
| Each encoder | 10% each, independent | that encoder gets the empty prompt |
| Caption | 40% | the caption is removed from every encoder's prompt |
| Name | 25% | the name is removed from every encoder's prompt |

Type and color are always present unless the prompt is blank.

Why these rates:
- **Caption, 40%:** many users will type only the essentials, so the model has to produce good art from
  metadata alone.
- **Name, 25%:** name, type and color together nearly identify one training artwork, so an existing card's
  name can bring back a close copy of the original art. Dropping the name weakens that link, and it fits
  invented cards. The name is optional in the UI.
- **Each encoder, 10%:** the per-encoder blanking is kept from SD3, but much lower than its pretraining
  rate (around 46%), because we always run T5.

## Training run

### Command and config

```
accelerate launch --num_processes 1 -m mtggen.train --config configs/lora-r64.toml [--run_name <name>]
accelerate launch --num_processes 1 -m mtggen.train --config configs/lora-r64.toml --resume
```

It's also exposed as the `mtggen-train` script. The same code runs on 1 GPU or on 4 (`--num_processes 4`)
without changes.

- **Settings live in a TOML file** in `configs/` (run 1: `configs/lora-r64.toml`). It's read with the standard
  library's `tomllib` into the dataclasses of `mtggen/train_config.py`. The sections are `[training]`,
  `[flow]`, `[dropout]` and `[outputs]`, plus top-level `model`, `captions`, `size`, `seed` and
  `t5_max_tokens`. Every key has a default, so a file lists only what it changes, and an unknown key stops
  the run at startup.
- **The flags are only what changes per job:** `--config`, `--run_name`, `--resume`, `--snapshot_id` and
  `--max_steps` (e.g. for a short test run).
- **Run name:** defaults to the config's file name (`configs/lora-r64.toml` → `data/runs/lora-r64/`).
  `--run_name` overrides it, e.g. `lora-r64-smoke` for a test, or a second run of the same config.
- **A new run refuses to start if its folder already holds a run.** Nothing is overwritten.
- **Resume** uses the run folder's copy of the config (and its snapshot from `holdout.json`), so editing
  `configs/` can't change a run that's already going.

### Run 1 settings

| | |
|---|---|
| Hardware | 1× A40 (48 GB), one 8 h job |
| Precision | bf16 mixed precision (`accelerate`) |
| Optimizer | AdamW, lr 1e-4; diffusers' `get_scheduler("constant_with_warmup")`: 200 linear warmup steps, then constant (the warmup is multiplied by the number of processes, because accelerate steps a prepared scheduler once per process); gradients clipped at norm 1.0 |
| Seeding | one `seed`. Every process shuffles the data the same way (`data_seed`), so the shards don't overlap, but draws its own noise and timesteps (`set_seed(..., device_specific=True)`). Prompt dropout has its own stream per process and per resume point |
| LoRA | rank 64, alpha 64, on every attention projection of the transformer (`attn` and Medium's `attn2`, image and text side) |
| Batch | 16 per GPU (`batch_size`), `grad_accum` 1; raise either once memory use is known |
| Length | time-boxed: `max_hours` 7.5, under the 8 h walltime; epochs worked out once throughput is measured |
| Text encoding | live, every step, encoders in bf16 on the GPU |
| Memory | gradient checkpointing on |
| Progress | rich progress bars (process 0 only) for latent prep, each sample grid and each epoch |

`grad_accum` stays 1 for now. With `grad_accum > 1`, an epoch whose batch count isn't divisible by it gets an
extra partial step from accelerate, the step count drifts from the epoch arithmetic, and a resume would skip
slightly the wrong batches. If it's raised, round each epoch down to whole accumulation steps first.

Text embeddings aren't cached: T5 output for 51k artworks × 3 prompt variants would be ~100 GB, and it
couldn't follow the dropout. Live T5 costs roughly 20–30% of step time. Memory per GPU: about 5 GB (Medium)
+ ~10 GB (T5) + ~1.5 GB (CLIPs), well within 48 GB.

### Outputs: `data/runs/<run_name>/`

Runs live under `data/`, which is already git-ignored.

- **`config.toml`**: an exact copy of the config the run uses.
- **`holdout.json`**: `{"snapshot": …, "ids": […]}`, the 500 holdout ids and the snapshot they belong to.
- **Checkpoints** in `checkpoints/step-NNNNNNN/`, every 1000 steps (*tunable*), and always when the run stops.
  They hold the LoRA weights only (not the frozen 2.5B base), plus the optimizer, learning-rate schedule
  and RNG state. `--resume` picks up from the latest one, so a run can span several 8 h jobs; the data order
  is fixed per epoch, so a resumed epoch skips the batches it already did. Checkpoints are never deleted.
- **`metrics.jsonl`**: one row every 20 steps (*tunable*) with step, epoch, loss, lr, Artworks per second and
  hours.
- **Sample grids** in `samples/step-NNNNNNN.png`: one at step 0 (the base model), then every 500 steps
  (*tunable*). 4×4, with fixed seeds so grids compare across steps. Sampling uses 28 steps and guidance 4.5
  (*tunable*), the value Stability uses for SD3.5 Medium; the pipeline's default of 7.0 oversaturated the
  smoke run's step-0 grid. `samples/reference.png` shows the original art in the same layout
  (gray for invented cards). It's rebuilt each time a run starts.
- **The 16 fixed prompts** are in `src/mtggen/sample_prompts.json`, drafted by Claude for the user's review.
  Each entry's `caption` is `both` (the default), `short`, `long` or `none`:
  - 6 holdout cards across colors and card types, with different caption modes (both, short only,
    long only, none);
  - 4 training cards given as metadata only, from 1 to 31 artworks per name (Baneslayer Angel, Thragtusk,
    Serra Angel, Lightning Bolt), to check for memorization against `reference.png`;
  - 6 invented cards across colors and types, some without a caption.
- No TensorBoard or wandb.

## Dependencies

The `caption` extra is merged into a single **`train`** extra, since captioning and training run on the same
nodes. It contains `vllm`, `diffusers`, `transformers`, `accelerate`, `peft` and `sentencepiece`, and
`uv sync --extra train` installs it.

It resolved without conflicts, despite `vllm` pinning exact versions. Installed and checked against the code:
diffusers 0.43, transformers 5.22, accelerate 1.16, peft 0.22. In transformers 5, `T5TokenizerFast` is only
an alias of `T5Tokenizer`, so the code imports `T5Tokenizer`. The text encoding in `train.py` was compared
with diffusers 0.43's own `StableDiffusion3Pipeline` and matches it.

## Cluster

Before the first job, the user:
- accepts the SD3.5 Medium license on Hugging Face,
- makes an HF token available on the cluster.

Claude supplies the PBS submit command in chat; no job scripts are committed yet. Suggested request: 1× A40,
8 CPUs, 64 GB RAM, 8 h walltime, with `HF_TOKEN` set and `HF_HOME` on persistent storage. SD3.5 Medium and
its T5 are about 15 GB, so a scratch `HF_HOME` would download them again in every job. Up to 4 A40s for
about 8 h are available later, for multi-GPU runs.

The first job is a smoke test: `--run_name lora-r64-smoke --max_steps 50`, about 2 h of walltime, because it
also builds the latent cache. A second job with `--resume --max_steps 60` checks resume.

## Implementation order

1. Done: `pyproject.toml`, the merged `train` extra.
2. Done: `data.py`, with `build_dataset`, the caption join and filter, and the holdout split.
3. Done: `prompts.py`, with the template, the routing and the dropout.
4. Done: `train.py` and `train_config.py`, with latent prep, the LoRA training loop on `accelerate`,
   checkpoints, resume, `metrics.jsonl` and sample grids; `configs/lora-r64.toml` for run 1.
5. Waiting for the user's review: the 16 sample prompts in `src/mtggen/sample_prompts.json`.
6. Next: the smoke test on the cluster, then run 1.

## Later (decided, not in run 1)

- Full fine-tune on 4 A40s.
- SD3.5 Large with LoRA.
- Augmentation (flips etc.).
- A training-log viewer next to `viewer/captions.py`, built after run 1 produces real output.
- `mtggen-generate`, for prompting a checkpoint outside training.
- Committed PBS job scripts.
- Phase 3: what to do about name memorization, based on the sample grids.
