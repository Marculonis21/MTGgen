# MTGgen

Machine Learning service study for generating custom MTG card art using
flow/diffusion models.

![Four generated artworks for invented cards](docs/pics/showcase.jpg)

*Generated art for four invented cards: Emberwing Sentinel, Mossgrave Wanderer, Gloomfen Bog, and
Vex, the Bone Merchant. SD3.5 Large with our LoRA, in [two passes](#generation).*

## Data preparation

Artwork comes from Scryfall's `unique_artwork` bulk export, one `art_crop` image per
illustration.

```
uv run mtggen-fetch --snapshot_id latest   # download bulk file + images, build manifest.jsonl
uv run mtggen-stats --snapshot_id <id>     # stats.json + figures in data/snapshots/<id>/stats/
```

A snapshot lives in `data/snapshots/<id>/` (`bulk/`, `images/`, `manifest.jsonl`, `stats/`).
The manifest has one record per illustration (name, type line, colors, layout, printing,
image path, width, height). Colors are the card's `colors` as MTG defines them, so lands are
colorless. Name, type and colors come from the face that holds the illustration. For adventure,
prepare and flip cards that is the front half.

### Training size

Training uses **one landscape size for every card**. The goal is to keep as much of the
original information as possible, so the size follows the source art. There are two candidates,
and the choice between them is made later, with the model architecture:

| Size | Ratio | Use when |
|---|---|---|
| **608×448** | 1.36 | The architecture accepts multiples of 16 or 32 (e.g. patch-based transformers). Loses the least. |
| **576×448** | 1.29 | The architecture needs multiples of 64 (e.g. UNets with several downsampling steps). Loses a few percent more to the crop. |

Chosen from the stats of the 2026-11-30 snapshot (57,059 artworks, `stats/stats.json`):

- **The art is small and landscape.** 78% is within ±5% of 1.37:1 and another 15.5% is near
  1.24:1. The most common sizes are 626×457 (59%), 616×452 and 571×460, and the median short
  side is 457 px. That also caps the useful resolution at about 600×450.
- **A square target is a poor fit.** A 512×512 crop would discard about 27% of a typical
  image, and only 7% of artworks are 512 px or more on the short side.
- **Both candidates stay close to native resolution.** Measured on the training set below
  (51,439 artworks), a typical 626×457 image is scaled by only 0.98, and the crop removes
  0.9% (608×448) or 6.1% (576×448) of its area at the median.
- **Almost nothing is enlarged.** 12.9% (576×448) and 15.9% (608×448) of artworks need any
  upscaling, mostly the 571-px-wide group by about 1.01×. Only 0.4–0.5% are enlarged by more
  than 1.1×.

| Target | Median scale | Upscaled | Upscaled > 1.1× | Crop lost, median | Crop lost, 95th pct |
|---|---|---|---|---|---|
| 512×384 | 0.84 | 0% | 0% | 2.7% | 7.1% |
| **576×448** | 0.98 | 12.9% | 0.4% | 6.1% | 6.7% |
| **608×448** | 0.98 | 15.9% | 0.5% | 0.9% | 8.5% |
| 640×448 | 1.02 | 94.9% | 12.8% | 4.1% | 13.1% |
| 640×480 | 1.05 | 96.3% | 12.9% | 2.7% | 7.1% |
| 704×512 | 1.12 | 97.7% | 96.1% | 0.4% | 9.7% |

Not chosen:

- **512×384** needs no upscaling, but it shrinks every typical image by about 16% (about 29%
  fewer pixels), so it throws away detail the source has.
- **640 wide and up** enlarges more than 95% of the artworks. The extra pixels are interpolated
  and carry no information.

Each image is prepared by scaling it so it covers the target (keeping its aspect ratio), then
cropping the target size from the center. It is not a square crop and it does not stretch the
image.

Filter for training: keep artworks with an aspect ratio of about **1.2–1.65**. That is 51,439 of
the 57,059 artworks (90%), or 95% of those that are not `art_series`. Portrait, near-square
and banner art would otherwise lose a third or more of the image to the crop. The manifest
itself is never changed: the filter is applied when the training set is built (the `width`,
`height` and `layout` fields are enough). Artworks that only exist on `art_series` cards (type
line `Card`) have no useful name or type and are also left out. The numbers in the table are
for that training set.

### Captions

Every training artwork gets two descriptions written by a vision-language model: a **short** one
and a **long** one. During training they guide generation alongside the card metadata (type,
colors, etc.). The likely captioner is the Qwen3-VL family, with the card's name and type line
passed in the prompt as a hint.

Things to watch for:

1. **Leaking IP and metadata.** Strong VLMs recognize MTG art and write things like "Jace
  Beleren casting a spell" or "Magic: The Gathering card art". Name, type and colors are already
  separate conditioning, so the captions describe only what is visible: subject, pose, setting,
  lighting, palette, composition. The prompt forbids naming the franchise, characters or artists.
2. **Grounding with metadata.** Giving the card name and type line as a hint (e.g. *Goblin Guide*,
  Creature — Goblin Scout) fixes most cases where the model identifies the wrong creature ("a man
  in armor" for an elf or a vampire). The risk is that the model repeats that text back instead
  of describing the image. Test both, with and without the hint.
3. **Dark content.** A noticeable share of MTG art is horror or violence (zombies, gore, demons).
  A model that refuses or tones it down leaves gaps or biased captions, so measure how often
  that happens.
4. **Length should match the text encoder.** About 15–25 words for the short caption, which fits a
  CLIP encoder's 77 tokens. About 60–120 words for the long one, for T5- or LLM-based encoders.
  Longer captions mostly add hallucinated detail.
5. **One call per image.** Both captions come from a single request with structured (JSON)
  output, so the image is encoded once.

#### Model selection

Two candidates, both of which fit on one 48 GB GPU:

| Model | Precision | Weights | Notes |
|---|---|---|---|
| **Qwen3-VL-8B** | bf16 | ~17–18 GB | Baseline. Leaves plenty of room for batching. |
| **Qwen3-VL-30B-A3B** (MoE) | FP8 | ~32 GB | Likely better at recognizing fantasy subjects. Only ~3B parameters are active per token, so it generates about as fast as a small model. |

#### Results

On a 100-artwork test, both models wrote accurate captions with no refusals. The 8B stayed within
the target lengths, while the 30B's long captions ran to about 130 words, so the full run used
**Qwen3-VL-8B with the metadata hint**. It captioned all 51,439 training artworks in about
2.5 hours on one GPU (median 20 / 91 words). 14 of the captions switch to Chinese partway through or
say "planeswalker"; those are filtered out when the training set is built.

#### Viewing captions

```
uv run mtggen-view-caption --snapshot_id <id>   # opens http://127.0.0.1:8000
```

![The caption viewer: one artwork next to the captions of four runs](docs/pics/caption_viewer.png)

Shows each artwork next to the captions of every run in `data/snapshots/<id>/captions/`, with
and without the hint as separate columns. Copy runs from the cluster into that folder and restart
the viewer to see them.

## Training

All runs so far are LoRAs (rank 64 on the attention projections, lr 1e-4, rectified flow), trained on
the 51,439 captioned artworks with the setup in `docs/training-spec.md`. Each run's config is in
`configs/`, and every job runs on one GPU on MetaCentrum (`jobs/train.sh`).

| Run | Base model | Size | Batch | Trained to | Epochs | Speed (Artworks/s) |
|---|---|---|---|---|---|---|
| `lora-r64` | SD3.5 Medium | 608×448 | 16 | step 11,916 | 3.7 | 6.8 |
| `lora-large-r64` | SD3.5 Large | 608×448 | 16 | step ~13,800 | 4.3 | 3.0 |
| `lora-large-2x-r64` | SD3.5 Large | 1216×896 (art upscaled 2×) | 4 | step ~8,650 | 0.68 | 0.85 |

### Results

- **Medium.** The look turns painterly and MTG-like within 500 steps, then stops improving after
  about 5,500 steps (1.7 epochs). Faces often break: at 608×448 a face covers only a few 16-px
  patches.
- **Large, 608×448.** Base Large at this size, far below its ~1 MP training size, crops its
  subjects and looks glossy and oversaturated. Training fixes both within 500 steps. Faces are
  clearly better than Medium's. A print-scan grain appears around step 1,000–1,500 and later
  settles into a finer canvas texture. There is no clear gain after about 7,500 steps
  (2.4 epochs). **This is the best model so far.**
- **Large, 2× (1216×896).** Base Large at its native size gives the best step-0 grid of all
  runs: whole, well-framed subjects, clean faces and fine detail. Training then moves it toward
  soft, halftone, 90s-scan looking art, and some samples fall apart. The upscaled training images
  carry no new detail, so the model learns their blur and the scans' grain instead.
- **Rendered text.** All runs sometimes draw text: signatures, card names ("Thraggtusk",
  "Gloommlen Bog"), and even the prompt's own fields ("Name : Emberwing Sentel" followed by a type
  line). The `Name: …; Type: …` prompt format reads like a label to print. Candidate fixes: a
  plain-sentence prompt format, higher name dropout, and a negative prompt at generation time.
- **The loss says little.** It stays flat at about 0.235 while the samples change a lot, so runs
  are compared on the sample grids, at equal epochs when the batch sizes differ.

### Option: full fine-tune

A full fine-tune trains all of the transformer's weights, not a rank-64 adapter. That gives the
model more room to learn the style and fix faces, but it also costs much more memory, and with
51k images it forgets more of the base model, so it needs a lower learning rate (about 1e-5).
Standard AdamW training needs about 16 bytes per parameter for the weights, gradients and
optimizer state, before activations:

| Base model | Parameters | AdamW | With 8-bit Adam | Fits on |
|---|---|---|---|---|
| SD3.5 Medium | 2.5B | ~40 GB | ~25 GB | one 48–80 GB GPU (8-bit Adam, gradient checkpointing) |
| SD3.5 Large | 8B | ~130 GB | ~80 GB | several GPUs, with the state sharded (FSDP / DeepSpeed ZeRO-3) |

Medium is the realistic candidate on one GPU. Large needs a multi-GPU job.

## Generation

`mtggen-generate` makes higher-resolution art in two passes, without training on upscaled images.
Both passes use the same SD3.5 Large; only the LoRA on top of it changes.

```mermaid
flowchart LR
    P["Prompt<br/>name, type, color, caption"] --> C
    N["Random noise"] --> C
    C["<b>Pass 1: compose</b><br/>608×448, all 28 steps<br/>lora-large-r64"] --> U["Upscale 2×<br/>(Lanczos)"]
    U --> A["Add noise<br/>up to the refine strength"]
    A --> R["<b>Pass 2: refine</b><br/>1216×896, remaining steps<br/>2× LoRA or none"]
    P --> R
    R --> I["Artwork<br/>1216×896"]
```

1. **Compose.** The LoRA gets composition, colors and the MTG style right at the size it was
   trained on.
2. **Refine.** The partial noise keeps the composition, and Large redraws faces, edges and texture
   at its native size (img2img).

Render the 16 fixed sample prompts, with the same seeds as the training grids:

```
uv run mtggen-generate --config configs/lora-large-r64.toml --out_name first \
    --loras <run>/checkpoints/step-0008000 \
    --refine none <2x run>/checkpoints/step-0008000@0.4 --refine_strength 0.3 0.4
```

Or your own card, with one seed per image:

```
uv run mtggen-generate --config configs/lora-large-r64.toml --out_name swamp \
    --loras <run>/checkpoints/step-0008000 \
    --type "Land" --color C --caption "A misty swamp at night with twisted dead trees." --count 8
```

- **LoRAs** are checkpoint folders, written `PATH` or `PATH@SCALE` (scale 1 by default). `none` is
  the base model without a LoRA.
- **`--loras`** are compared in pass 1. **`--refine`** and **`--refine_strength`** are the pass-2
  variants, each applied to the same pass-1 images. Leave out `--refine` for pass 1 only.
- **A custom card** needs `--type` and `--color` (WUBRG letters, or `C` for colorless). `--name` and
  `--caption` are optional.
- **`--negative`** sets a negative prompt for both passes.

The output is one grid per variant in `data/generated/<out_name>/`, plus `settings.json`. It needs a
GPU with about 40 GB of memory. `jobs/setup_interactive.sh` prepares an interactive job on MetaCentrum.

### Findings so far

From the 16 fixed prompts, on seeds 42, 1000 and 2000:

- **Chosen settings:** pass 1 with `lora-large-r64` step 8,000 at scale 1, then a refine at
  strength 0.4 with `lora-large-2x-r64` step 8,000 at scale 0.2.
- **Why the 2× LoRA at 0.2:** it sits between the two refine options tested before. Without a LoRA,
  the refine gives the best anatomy and faces, but adds white specks. The 2× LoRA at 0.4 keeps the
  MTG style best and is cleaner, but softer. At 0.2 it keeps most of the faces of the first and
  the style of the second.
- **Several seeds per card.** Results differ more between seeds than between refine settings, and
  some seeds are clearly better than others. The service should render several images per card
  (`--count`) and let the user pick.
- **Refining repairs faces, hands and armor.** It can also change them: at 0.4, a face may become a
  different one, sometimes of the other gender.
- **A weaker LoRA in pass 1** (0.7 or 0.85) shows less canvas texture, but its results were less
  convincing overall.
- **Still open:** the canvas texture from pass 1 survives the refine, and some images get
  signatures or text (one lightning card got a label). A negative prompt has not been tested yet.

### Viewing samples

```
uv run mtggen-view-samples   # opens http://127.0.0.1:8001
```

![The sample viewer: one prompt with three refine variants side by side](docs/pics/sample_viewer.png)

Shows one prompt at a time, with the chosen variants side by side. Each subfolder of `samples/`
(or `--dir`) is a run: an output folder of `mtggen-generate`, or the `samples/` folder of a training
run. Copy runs there and reload the page to see them. Runs of a custom card are listed separately,
since their tiles can't be compared with the fixed prompts.

| Key | Action |
|---|---|
| `←` `→` | previous or next prompt |
| click, `1`–`9` | open a variant large |
| `1`–`9`, `↑` `↓` | in the large view, flip between variants in the same spot |
| `z` | zoom every image at the same spot, then use the wheel and drag |
| `c` | clear the selection |
| `Esc` | leave the large view or reset the zoom |

## Hosting requirements

The model is fine-tuned from Stable Diffusion 3.5 Large, which is under the
[Stability AI Community License](https://stability.ai/community-license). Before the hosted
service (or the published weights) goes public, it must include the license's attribution
(Section IV(a)):

- A copy of the Stability AI Community License.
- A `Notice` text file with the line *"This Stability AI Model is licensed under the Stability
  AI Community License, Copyright © Stability AI Ltd. All Rights Reserved"*. It must also say
  that the model was modified and how (fine-tuned on MTG artwork), with our own attributions
  kept clearly apart from Stability's.
- **"Powered by Stability AI"** shown prominently in the UI or on an about page.
