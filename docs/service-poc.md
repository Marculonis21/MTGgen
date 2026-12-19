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
- Loads one `Generator` at startup and keeps it in memory.
- One background worker thread and one request at a time, with no queue. A POST while a request is
  running gets HTTP 409, which guards against a second tab.
- Routes:
  - `GET /` serves the page.
  - `POST /api/generate` takes the card fields, count (at most 8), an optional seed and the debug
    fields, and returns a request id.
  - `GET /api/status?id=` returns the stage, i/n and elapsed time, then the result list.
  - `GET /image?id=&n=` returns one full-size PNG.
- Checks the T5 prompt length before starting (the `check_t5_length` logic) and returns the error to
  the form.
- Status stages: Pass 1 (i/n) → Refine (i/n) → Done, or an error. Pass-1 images aren't shown.
- Saves each request to `data/generated/serve-<timestamp>/`:
  - `settings.json`: the inputs, the debug values, seconds per pass for each image, and peak VRAM
    (`torch.cuda.max_memory_allocated`)
  - a grid named the way `mtggen-generate` names them, so `mtggen-view-samples` can read the folder
  - one PNG per image

## Page

- Form: type, color (WUBRG letters, or C), name, caption, count, seed.
- A collapsed "Debug" section, prefilled with the server defaults: negative prompt, pass-1 LoRA scale,
  refine LoRA scale, refine strength. They change per request without reloading anything. Switching
  checkpoints needs a restart.
- Generate is disabled as soon as a request starts and enabled again when it finishes or fails.
  Status is polled about once a second.
- Result: a grid with one tile per seed, each showing its seed. Clicking a tile opens the full-size
  PNG in a new tab.

## Change to `generate.py`

- The negative prompt moves from `Generator.__init__` to an argument of `run` / `compose` / `refine`.
  `generate()` passes `args.negative` through. Nothing else changes.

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
