"""Prompts for the three SD3.5 text encoders (docs/training-spec.md, "Prompts").

    Name: {name}; Type: {type line}; Color: {color}; Caption: {caption}

CLIP-L and CLIP-G get the metadata with the short caption. T5 gets the metadata with the long
or the short caption. A dropped field disappears together with its label, and a blanked
encoder gets the empty prompt.
"""

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

# WUBRG order, the way MTG writes colors.
COLOR_NAMES = {"W": "white", "U": "blue", "B": "black", "R": "red", "G": "green"}

def color_text(colors: Sequence[str]) -> str:
    """["U", "W"] -> "white and blue"; [] -> "colorless"."""
    names = [COLOR_NAMES[c] for c in COLOR_NAMES if c in colors]
    return " and ".join(names) or "colorless"


# A typed dash between type and subtypes: any en/em dash, or hyphens with a space on one side.
# A hyphen inside a word ("Elf-Kin") is left alone.
TYPE_DASH = re.compile(r"\s*[—–]\s*|\s+-+\s*|\s*-+\s+")


def normalize_type_line(text: str) -> str:
    """"Creature - Wolf" -> "Creature — Wolf", the em dash Scryfall's type lines use."""
    return TYPE_DASH.sub(" — ", text.strip())


def build_prompt(
    type_line: str,
    color: str,
    name: str | None = None,
    caption: str | None = None,
) -> str:
    fields = [("Name", name), ("Type", type_line), ("Color", color), ("Caption", caption)]
    return "; ".join(f"{label}: {value}" for label, value in fields if value)


class EncoderPrompts(NamedTuple):
    clip_l: str
    clip_g: str
    t5: str

@dataclass(frozen=True)
class PromptDropout:
    """Training dropout rates; all tunable from the command line."""

    empty: float = 0.10    # whole prompt blank, for classifier-free guidance
    encoder: float = 0.10  # each encoder blanked independently
    caption: float = 0.40  # caption removed from every encoder
    name: float = 0.25     # name removed from every encoder
    t5_long: float = 0.50  # T5 gets the long caption, otherwise the short one

EMPTY = EncoderPrompts("", "", "")

def training_prompts(
    record: dict[str, Any],
    dropout: PromptDropout,
    rng: random.Random,
) -> EncoderPrompts:
    """The encoder prompts for one training example of a captioned record (`data.with_captions`)."""
    if rng.random() < dropout.empty: return EMPTY

    name = None if rng.random() < dropout.name else record["name"]
    keep_caption = rng.random() >= dropout.caption
    t5_caption = record["long"] if rng.random() < dropout.t5_long else record["short"]

    color = color_text(record["color"])
    clip = build_prompt(record["type_line"], color, name, record["short"] if keep_caption else None)
    t5 = build_prompt(record["type_line"], color, name, t5_caption if keep_caption else None)

    def drop(prompt: str) -> str:
        return "" if rng.random() < dropout.encoder else prompt

    return EncoderPrompts(drop(clip), drop(clip), drop(t5))


def generation_prompts(
    type_line: str,
    color: str,
    name: str | None = None,
    short: str | None = None,
    long: str | None = None,
) -> EncoderPrompts:
    """Prompts at generation time: one description goes to every encoder; given both, CLIP gets
    the short one and T5 the long one."""
    short, long = short or long, long or short
    type_line = normalize_type_line(type_line)
    clip = build_prompt(type_line, color, name, short)
    t5 = build_prompt(type_line, color, name, long)
    return EncoderPrompts(clip, clip, t5)
