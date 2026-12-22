# Generation service: local proof of concept

Goal: prove the end-to-end flow (card form → generate → pick a seed) and measure the time per pass and
the VRAM a request needs. Out of scope: polishing the public UI and real hosting, which depend on the
hosting provider chosen later.

The backend runs on a GPU node in an interactive PBS job. The PC reaches it through an SSH tunnel and
uses it in the browser, like the caption and sample viewers.

## Cluster side: `src/mtggen/server_poc.py` + `server_poc.html`

Needs the `train` extra.

- New script `mtggen-serve-poc` in `pyproject.toml` `[project.scripts]` (no dependency changes).
- Standard-library `ThreadingHTTPServer` on `127.0.0.1:8003`, like the viewers. Reuses
  `captions.Handler.send` / `send_json`.
- Starts with no arguments. Defaults:
  - `--config configs/lora-large-r64.toml` (model, size, steps, guidance)
  - pass 1: `$SCRATCHDIR/runs/lora-large-r64/checkpoints/step-0008000@1`
  - refine: `$SCRATCHDIR/runs/lora-large-2x-r64/checkpoints/step-0008000@0.2`, strength 0.4
  - `--lora` / `--refine` override the checkpoints (same `PATH@SCALE` syntax as `mtggen-generate`).
- Loads one `Generator` at startup and keeps it in memory, then compiles it with a few short
  warm-up renders (see "Speed" below), so the first request doesn't pay for the compile.
- One background worker thread and one request at a time, with no queue. A POST while a request
  runs gets HTTP 409, which guards against a second tab.
- Routes:
  - `GET /` serves the page.
  - `POST /api/generate` takes the card fields, count (at most 8), an optional seed and the debug
    fields, and returns a request id.
  - `GET /api/status?id=` returns the stage, the image being refined, the denoising step and
    elapsed time, then the images and which of them are refined.
  - `GET /image?id=&n=` returns a pass-1 PNG, `&refined=1` the refined one.
- Checks the T5 prompt length before starting (the `check_t5_length` logic) and returns the error to
  the form.
- Status stages: [Rewrite →] Pass 1 (step i/n) → Refine (image k/count, step i/n) → Done. A failed
  pass 1 is an error; a failed refine ends the request and keeps the images made so far.
- Saves each request to `data/generated/serve-<timestamp>/`:
  - `settings.json`: the inputs, the debug values, timings (rewrite, pass 1 for the whole batch,
    refine per image), and peak VRAM (`torch.cuda.max_memory_allocated`).
  - the pass-1 and refined grids, named the way `mtggen-generate` names them, so
    `mtggen-view-samples` can read the folder
  - one PNG per pass-1 image (`images/seed-*.png`) and per refined one (`seed-*-refined.png`)

## Speed

Measured on the first served requests: ~9.7 s pass 1 and ~13.7 s refine per image, ~98 s for
4 images refined, peak 30 GB. With compile and batches (`samples/serve-20261220-v2`): ~5.7 s pass 1
per image at 4 and at 8 images, ~10 s refine per image, peak 37.6 GB at 8 images.

- **Every image is refined.** For a while the user picked which pass-1 images to refine, but at
  608×448 the figures (faces, hands) look poor before the refine, so they were a bad basis for
  choosing (v2 samples). The server now refines all of them, one per pipeline call: at the 2x size
  one image already keeps the GPU busy, and each shows up on the page as soon as it is done.
- **Batches.** A request's pass 1 runs all its seeds in one pipeline call, each seed with its own
  `torch.Generator`, so each image still starts from its seed's noise. `mtggen-generate` batches
  the same way, pass 1 and refine. Pass 1 is probably already fairly busy on the A40 (by FLOP
  count, roughly half its bf16 peak), so the gain is expected to be modest, about 1.2–1.6×.
  Results can differ very slightly from unbatched ones (bf16 rounding).
- **Memory for batches (estimate).** Weights: transformer ~16 GB, T5 ~9.5 GB, CLIPs ~1.7 GB, VAE
  and LoRAs <0.5 GB, the rewriter ~8 GB: about 36 GB of the A40's 48. Pass 1 at 608×448 is ~1,400
  tokens per image, so 8 images (16 with guidance) need a few GB of activations. The VAE decodes
  one image at a time (`enable_slicing`), so it doesn't grow with the batch. Batches are up to 8
  (`generate.MAX_BATCH`), fixed: if 8 don't fit, lower it. `peak_vram_gb` in `settings.json`
  shows the real number.
- **Compile.** Each of the 38 transformer blocks is compiled with `torch.compile` (regional
  compilation: one compile serves every block), after the LoRAs are loaded. Expected 10–30%
  faster per step. A new LoRA scale (from the debug fields), batch size or image size compiles
  again on first use, which takes tens of seconds. The warm-up covers the defaults: pass 1 at
  batch 1 and 2, after which the batch dimension is compiled as dynamic, and one refine.

## Page

- Form: type, color (WUBRG letters, or C), name, caption, count, seed.
- A collapsed "Debug" section, prefilled with the server defaults: negative prompt, pass-1 LoRA scale,
  refine LoRA scale, refine strength. They change per request without reloading anything. Switching
  checkpoints needs a restart.
- Generate is disabled as soon as a request starts and enabled again when it finishes or fails.
  Status is polled about once a second and shows the stage, the image being refined and the
  denoising step.
- Result: a grid with one tile per seed. Until an image is refined, its tile shows the pass-1
  image blurred, as a placeholder, with "waiting" or "refining…"; then the refined image replaces
  it. Clicking a refined tile opens the full-size PNG in a new tab.

## Caption rewrite: `src/mtggen/rewrite.py`

The first served samples (`samples/served-20261220-v1`) worked much better when the caption was
written like the training captions. Most users won't write that way, so the server rewrites it.

- A small text LLM, `Qwen/Qwen3-4B-Instruct-2507` (about 8 GB in bf16), loaded next to the
  generator. `--rewriter MODEL` picks another one, `--rewriter none` turns it off.
- Given the type line, name and caption, it writes a `short` and a `long` caption in the
  captioner's form and under its rules (`caption.py`), with two real training captions as examples.
  It must keep everything the user asked for and add no new subjects.
- It is not given the card's color. In the v2 samples it read the mana color as the picture's
  colors ("W" → white hair, white robes, "white-furred", a white-silver palette), which gave pale,
  washed-out images. The color still reaches the image model through the prompt's Color field.
- It must also keep the user's subject words ("goddess", "small", "distant"), not invent how the
  subject looks (hair, skin, clothing colors), and not default to a calm, serene mood or a pale
  palette, which the v2 rewrites did.
- Greedy decoding, so the same request always gets the same captions and a seed stays comparable
  while the caption is tuned.
- CLIP gets the short caption and T5 the long one, as in training (`prompts.generation_prompts`).
- Runs only when there is a caption. The T5 length is checked again after the rewrite.
- New first stage, Rewrite → Pass 1. The rewritten captions are shown above the results and saved
  in `settings.json` (`rewritten`, and `rewrite_s` in the timings).
- Page: a "rewrite my caption" checkbox, on by default. Unticked, it warns that results are usually
  worse.
- The default negative prompt is now "text, letters, signature, watermark": without it the base
  model drew the card name into the image.

## Change to `generate.py`

- The negative prompt moves from `Generator.__init__` to an argument of `run` / `compose` / `refine`.
  `generate()` passes `args.negative` through.
- `compose` / `refine` take lists of prompts and seeds and render them in batches; `on_step` and
  `on_done` callbacks report progress. The transformer blocks are always compiled.

## Local side: `src/viewer/connect_poc.py`

No GPU dependencies.

- `mtggen-connect-poc <node>` runs
  `ssh -N -L 8003:127.0.0.1:8003 -J becvarma@tarkil.metacentrum.cz becvarma@<node>`, waits for the
  port, then opens the browser. Ctrl+C closes the tunnel.
- `--frontend`, `--user` and `--port` override the defaults.
- The server listens only on the node's loopback, so nothing is opened to the rest of the cluster.

## Usage

- Cluster: `qsub -I ...`, `source setup_interactive.sh`, `mtggen-serve-poc`.
- PC: `mtggen-connect-poc <full node name>`.
- To compare runs, copy the `serve-*` folders you want into `samples/` and open them with
  `mtggen-view-samples`.
