#!/bin/bash

#PBS -N mtggen-train
#PBS -l select=1:ncpus=8:ngpus=1:gpu_cap=sm_80:mem=64gb:gpu_mem=40gb:scratch_local=150gb
#PBS -l walltime=9:00:00

set -uo pipefail

PERSIST=/storage/praha1/home/becvarma/mtggen
INPUT=$PERSIST/scratch_input
RESULTDIR=$PERSIST/outputs/runs
REPO=https://github.com/Marculonis21/MTGgen.git
PYTHON_MODULE=python/3.11.11-gcc-10.2.1-555dlyc

CONFIG=${CONFIG:?pass CONFIG=configs/<name>.toml with qsub -v}
RUN_NAME=${RUN_NAME:-$(basename "$CONFIG" .toml)}
BRANCH=${BRANCH:-main}
MAX_STEPS=${MAX_STEPS:-}
LATENTS=${LATENTS:-}   # e.g. 1216x896: also unpack $INPUT/latents-<size>.tar

echo "$PBS_JOBID ($RUN_NAME) is running on node $(hostname -f) in a scratch directory ${SCRATCHDIR:-}" >> "$PERSIST/jobs_info.txt"

test -n "${SCRATCHDIR:-}" || { echo >&2 "Variable SCRATCHDIR is not set!"; exit 1; }

export TMPDIR=$SCRATCHDIR
export HF_HOME=$SCRATCHDIR
export HF_TOKEN_PATH=$INPUT/token
mkdir -p "$RESULTDIR"

WORK=$SCRATCHDIR/MTGgen
RUN_DIR=$WORK/data/runs/$RUN_NAME

# On any exit (also a failure), copy the run folder back; scratch is only cleaned if that worked.
finish() {
    if [ -d "$RUN_DIR" ]; then
        rsync -a "$RUN_DIR" "$RESULTDIR/" \
            || { echo >&2 "Run folder copying failed, scratch kept: $RUN_DIR"; return; }
        echo "Run folder copied to $RESULTDIR/$RUN_NAME"
    fi
    clean_scratch
}
trap finish EXIT

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --- Python and uv
module add "$PYTHON_MODULE" || { echo >&2 "Module $PYTHON_MODULE not found!"; exit 2; }
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$SCRATCHDIR/uv" UV_NO_MODIFY_PATH=1 sh || { echo >&2 "UV install failed"; exit 2; }
export PATH=$SCRATCHDIR/uv:$PATH
cd "$SCRATCHDIR" || exit 1

# --- Code and environment
git clone --quiet --branch "$BRANCH" "$REPO" "$WORK" || { echo >&2 "git clone failed!"; exit 3; }
cd "$WORK" || exit 3
echo "Commit $(git rev-parse --short HEAD)"
uv sync --locked --extra train --quiet || { echo >&2 "uv sync ended badly (with a code $?)!"; exit 4; }

# --- Data: the tar holds data/snapshots/<id>/ (manifest, images, captions, latents)
tar -xf "$INPUT/mtggen-data.tar" -C "$WORK" || { echo >&2 "Unpacking the data failed!"; exit 5; }
if [ -n "$LATENTS" ]; then
    tar -xf "$INPUT/latents-$LATENTS.tar" -C "$WORK" || { echo >&2 "Unpacking latents-$LATENTS.tar failed!"; exit 5; }
fi

# --- New run, or resume: bring back the run folder with only its latest checkpoint
ARGS=(--config "$CONFIG" --run_name "$RUN_NAME")
if [ -f "$RESULTDIR/$RUN_NAME/config.toml" ]; then
    mkdir -p "$RUN_DIR/checkpoints"
    rsync -a --exclude checkpoints "$RESULTDIR/$RUN_NAME/" "$RUN_DIR/" \
        || { echo >&2 "Copying the run folder in failed!"; exit 6; }
    LATEST=$(ls -d "$RESULTDIR/$RUN_NAME"/checkpoints/step-* 2>/dev/null | sort | tail -n1)
    if [ -n "$LATEST" ]; then
        cp -r "$LATEST" "$RUN_DIR/checkpoints/" || { echo >&2 "Copying $LATEST failed!"; exit 6; }
    fi
    ARGS+=(--resume)
    echo "Resuming $RUN_NAME from ${LATEST:-no checkpoint}"
fi
[ -n "$MAX_STEPS" ] && ARGS+=(--max_steps "$MAX_STEPS")

# --- Train; the log is also written straight to persistent storage, to follow it live
echo "Running... mtggen-train ${ARGS[*]}"
.venv/bin/mtggen-train "${ARGS[@]}" 2>&1 | tee -a "$RESULTDIR/$RUN_NAME.log"
STATUS=$?
[ "$STATUS" -eq 0 ] || { echo >&2 "Training ended badly (with a code $STATUS)!"; exit 7; }
