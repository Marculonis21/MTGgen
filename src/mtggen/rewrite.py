"""Rewrite a user's art description into the style of the training captions (`caption.py`).

The LoRAs learned from captions a VLM wrote: a 15-25 word "short" one and a 60-120 word "long"
one, in a fixed order (subject, setting, lighting, palette, mood, composition). A user's own
wording is far from that, so a small text LLM turns it into the same pair before generation.
`prompts.generation_prompts` then gives the short one to CLIP and the long one to T5, as in
training.

The card's color is not given to the rewriter: it is the card's mana color, already in the prompt's
Color field, and the LLM read it as the picture's colors ("W" -> white hair, white robes and a
white-silver palette; samples/serve-20261220-v2).
"""

import json
from typing import Any

import torch

from mtggen.caption import parse_captions

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"

INSTRUCTION = """\
You rewrite a user's description of a fantasy illustration into captions for an image-generation \
model. The model was trained on captions written in exactly this form:
- "short": one sentence of 15-25 words naming the main subject and the setting.
- "long": 60-120 words covering the subject and what it is doing, the setting, \
the lighting, the color palette, the mood and the composition.

Rules:
- Keep everything the user asked for: subjects, how many, colors, style, mood. Do not drop or \
change any of it, and do not add new subjects.
- Keep the user's own words for the subject, its size and its distance ("goddess", "small", \
"distant"), and the creature kind from the card type. Do not turn them into something else.
- Do not invent how the subject looks: no hair, skin, fur, clothing or eye colors the user did \
not give.
- Where the user leaves the lighting, palette, mood or composition open, choose ones that fit \
what happens in the scene. Do not default to a calm, serene or soft mood, or to a pale palette.
- Describe the picture as a plain visible scene. Say where things are in simple words \
("in the foreground", "behind them"), not as camera instructions.
- Do not name any franchise, game, card, character or artist, and do not say that this is card art.
- Do not mention text, letters, borders or frames, and do not repeat the card's name.

Answer with only a JSON object: {"short": "...", "long": "..."}"""

# Real captions from the training set (full-8b.jsonl), with a terse user request written for them.
EXAMPLES: list[tuple[dict[str, str], dict[str, str]]] = [
    (
        {"type": "Creature — Elephant Soldier",
         "description": "armored war elephant with a spear rider charging"},
        {"short": "A heavily adorned elephant with a rider wielding a spear charges forward across "
                  "a sunlit, arid plain under a cloudy sky.",
         "long": "A massive elephant, decorated with ornate circular armor and red-and-white "
                 "patterns, strides powerfully across a dry, golden-brown plain. A rider atop its "
                 "back holds a long spear. The elephant's trunk is raised, tusks visible, and its "
                 "mouth slightly open. The sky above is pale blue with scattered white clouds. "
                 "Warm sunlight illuminates the scene, casting soft shadows. The color palette "
                 "blends earthy browns, ochres, and muted reds with sky blues. The mood is "
                 "dynamic and imposing, emphasizing motion and strength. Composition centers the "
                 "elephant in motion, with a shallow depth of field blurring the distant horizon."},
    ),
    (
        {"type": "Artifact",
         "description": "a glowing blue magic orb in old ruins, small figure looking up at it"},
        {"short": "A lone figure stands before a glowing, swirling blue orb hovering above a stone "
                  "platform in a dark, ancient ruin.",
         "long": "A solitary figure in armor stands at the base of a stone staircase, gazing "
                 "upward at a massive, luminous blue orb suspended in midair. The orb pulses with "
                 "electric energy, crackling with lightning and swirling with ethereal currents. "
                 "Below it, a circular stone platform bears ancient carvings, surrounded by "
                 "crumbling pillars and overgrown foliage. The scene is bathed in cool blue and "
                 "teal light, casting deep shadows and creating a mysterious, awe-inspiring "
                 "atmosphere. The composition centers the orb as the dominant element, with the "
                 "figure's small scale emphasizing its grandeur and the setting's ancient, "
                 "forgotten feel."},
    ),
]


def user_message(type_line: str, name: str | None, description: str) -> str:
    card = {"type": type_line, **({"name": name} if name else {}), "description": description}
    return json.dumps(card, ensure_ascii=False)


class Rewriter:
    """A text LLM on the GPU, next to the generator. Greedy decoding: the same request always
    gets the same captions, so a seed can be kept while the description is tuned."""

    def __init__(self, model: str = DEFAULT_MODEL, max_new_tokens: int = 400) -> None:
        # Imported here, like the other GPU-only pieces.
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model)
        self.model: Any = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16,
                                                               device_map="cuda")
        self.max_new_tokens = max_new_tokens

    def messages(self, type_line: str, name: str | None,
                 description: str) -> list[dict[str, str]]:
        chat = [{"role": "system", "content": INSTRUCTION}]
        for request, answer in EXAMPLES:
            chat.append({"role": "user", "content": json.dumps(request, ensure_ascii=False)})
            chat.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
        chat.append({"role": "user", "content": user_message(type_line, name, description)})
        return chat

    @torch.inference_mode()
    def __call__(self, type_line: str, name: str | None, description: str) -> dict[str, str]:
        """{"short", "long"} for the request; ValueError if the model's answer isn't that JSON."""
        ids = self.tokenizer.apply_chat_template(
            self.messages(type_line, name, description),
            add_generation_prompt=True, return_tensors="pt", return_dict=True,
        ).to(self.model.device)
        out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        text = self.tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        captions = parse_captions(text)
        if captions is None:
            raise ValueError(f"the rewriter didn't answer with the captions: {text[:300]!r}")
        return captions
