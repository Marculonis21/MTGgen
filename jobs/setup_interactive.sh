#!/bin/bash
# Set up an interactive GPU job for mtggen-generate. Source it, so the variables stay in the shell:
#
#     source /storage/praha1/home/becvarma/mtggen/setup_interactive.sh

PERSIST=/storage/praha1/home/becvarma/mtggen
RUNS=$PERSIST/outputs/runs

test -n "${SCRATCHDIR:-}" || { echo >&2 "Variable SCRATCHDIR is not set!"; return 1; }

export TMPDIR=$SCRATCHDIR
export HF_HOME=$SCRATCHDIR
export HF_TOKEN_PATH=$PERSIST/scratch_input/token

# --- Python and uv
module add python/3.11.11-gcc-10.2.1-555dlyc || return 2
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$SCRATCHDIR/uv" UV_NO_MODIFY_PATH=1 sh || return 2
export PATH=$SCRATCHDIR/uv:$PATH

# --- Code and environment
cd "$SCRATCHDIR" || return 3
[ -d MTGgen ] || git clone https://github.com/Marculonis21/MTGgen.git || return 3
cd MTGgen && git pull || return 3
uv sync --locked --extra train || return 4
source .venv/bin/activate

# --- Data: only the manifest and captions (no images or latents)
tar -xf "$PERSIST/scratch_input/mtggen-data.tar" --wildcards '*manifest.jsonl' '*captions/*' || return 5

# --- LoRA weights, without the optimizer state
rsync -avR \
    "$RUNS/./lora-large-r64/checkpoints/step-0008000/pytorch_lora_weights.safetensors" \
    "$RUNS/./lora-large-r64/checkpoints/step-0010000/pytorch_lora_weights.safetensors" \
    "$RUNS/./lora-large-2x-r64/checkpoints/step-0008000/pytorch_lora_weights.safetensors" \
    "$SCRATCHDIR/runs/" || return 6

CKPT=$SCRATCHDIR/runs/lora-large-r64/checkpoints
CKPT2X=$SCRATCHDIR/runs/lora-large-2x-r64/checkpoints
echo "Ready in $PWD (CKPT and CKPT2X are set)"
