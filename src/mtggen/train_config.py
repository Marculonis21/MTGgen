"""Training settings, read from a TOML file in configs/ (example: configs/lora-r64.toml).

Every field has a default, so a file lists only what it changes. Unknown keys stop the run,
so a typo can't be silently ignored. The run folder keeps a copy of the file it used.
"""

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from mtggen import data
from mtggen.prompts import PromptDropout


@dataclass(frozen=True)
class Training:
    rank: int = 64                # LoRA rank, alpha = rank
    lr: float = 1e-4
    warmup_steps: int = 200
    batch_size: int = 16          # per GPU, per micro-step
    grad_accum: int = 1
    max_hours: float = 7.5        # stop and checkpoint; keep it under the job walltime
    gradient_checkpointing: bool = True
    num_workers: int = 4


@dataclass(frozen=True)
class Flow:
    logit_mean: float = 0.0
    logit_std: float = 1.0
    shift: float | None = None    # None = the model scheduler's default


@dataclass(frozen=True)
class Outputs:
    log_every: int = 20
    checkpoint_every: int = 1000
    sample_every: int = 500       # 0 = no sample grids
    sample_steps: int = 28
    guidance: float = 4.5         # SD3.5 Medium's recommended CFG; 7.0 oversaturates
    prep_batch_size: int = 32


@dataclass(frozen=True)
class TrainConfig:
    model: str = "stabilityai/stable-diffusion-3.5-medium"
    captions: str = "full-8b"     # captioning run to train on
    size: tuple[int, int] = data.DEFAULT_SIZE
    seed: int = data.DEFAULT_SEED
    t5_max_tokens: int = 256
    training: Training = field(default_factory=Training)
    flow: Flow = field(default_factory=Flow)
    dropout: PromptDropout = field(default_factory=PromptDropout)
    outputs: Outputs = field(default_factory=Outputs)


SECTIONS: dict[str, type[Any]] = {
    "training": Training, "flow": Flow, "dropout": PromptDropout, "outputs": Outputs,
}


def build(cls: type[Any], values: dict[str, Any], where: str) -> Any:
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown: raise SystemExit(f"config: unknown keys in {where}: {', '.join(sorted(unknown))}")
    return cls(**values)


def load(path: Path) -> TrainConfig:
    with path.open("rb") as f:
        raw = tomllib.load(f)
    top = {k: v for k, v in raw.items() if k not in SECTIONS}
    if "size" in top: top["size"] = tuple(top["size"])
    sections = {name: build(cls, raw.get(name, {}), f"[{name}]") for name, cls in SECTIONS.items()}
    config: TrainConfig = build(TrainConfig, top | sections, path.name)
    return config
