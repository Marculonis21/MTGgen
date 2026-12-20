# Idea: SD3.5 Large Turbo for few-step generation

Status: idea, not started.

## What it is

`stabilityai/stable-diffusion-3.5-large-turbo` is SD3.5 Large distilled with Adversarial Diffusion
Distillation (ADD) to produce an image in about **4 steps with guidance 0**. It has the same
architecture as SD3.5 Large and the same text encoders, gated on Hugging Face under the same
Stability AI Community License.

## Why it's interesting

- **Steps:** 4 instead of 28.
- **No guidance:** guidance 0 means no unconditional pass, so each step is one forward instead of
  two.
- Together that's ~14× fewer transformer forwards for pass 1. The text encoders and the VAE cost the
  same, so the whole request might be ~5–10× faster. Pass 1 could then take a second or two per
  image, fast enough to show previews almost at once.

## The catch

- **Our LoRAs were trained on SD3.5 Large, not on Turbo.** The weights differ, so the MTG style may
  transfer only partly, or break the few-step sampling.
- **Training a LoRA on Turbo itself** with our flow-matching loss is the obvious fix. But plain
  diffusion training on a distilled model tends to undo the distillation: it would need more steps
  again. It's an open question how much.
- **No negative prompt.** With guidance 0 a negative prompt does nothing. The "text, letters" fix
  would have to come from the caption rewrite or from training instead.
- **Memory.** Holding Turbo *and* the normal Large transformer is ~32 GB of weights, plus T5 and the
  rewriter: too much for one A40 without moving one model off the GPU between tasks.

## Options, cheapest first

1. **Our LoRA on Turbo, as is.**
   - Run: `mtggen-generate` with a config whose `model` is the Turbo repo, 4 sample steps and
     guidance 0, over the fixed sample prompts.
   - Compare: `none`, and `lora-large-r64` step 8000 at scales 0.5 / 0.75 / 1, against the
     existing Large grids.
   - Also try the refine with Turbo img2img. It needs more nominal steps: at strength 0.4,
     4 steps leave only 1.
2. **Turbo previews, our pipeline for the final image.**
   - Pass 1 on Turbo only sets the composition. The picked image is refined by SD3.5 Large +
     `lora-large-2x-r64`, which adds the MTG look.
   - This fits the refine-on-demand flow. The refine might need a higher strength to restyle the
     image fully.
   - Needs the memory question solved: e.g. CPU offload of the idle transformer, or a bigger GPU.
3. **LoRA trained on Turbo.**
   - Same data and `mtggen-train`, with the Turbo base.
   - Watch how many steps the result needs. If it drifts back toward 28, the speed is lost.
4. **Re-distill Turbo on our model.** See the plan below. The most work: a separate training
   project.

## Plan for option 4: re-distillation on one base

Turbo already makes images in 4 steps, so the distillation only has to move its output to our
style, not teach few-step sampling from scratch.

Teacher and student on two different 16 GB transformers, plus gradients, won't fit on one A40.
Instead, everything runs on the SD3.5 Large base:

1. **Turbo as a LoRA.** Take the weight difference Turbo − Large and compress it to low rank with
   SVD (rank 64–128). That gives a "turbo LoRA" on the Large base.
2. **Check it.** Large + the turbo LoRA at 4 steps, guidance 0, should look like the real Turbo. A
   weight difference from full training may not compress well, so this is the main risk, and
   cheap to test.
3. **Distill with shared weights.** Only the turbo LoRA is trained. Both sides share the same frozen
   base and only switch adapters, so it fits on one A40 like our LoRA training.
   - Teacher: Large + our style LoRA, 28 steps, guidance 4.5.
   - Student: Large + our style LoRA + the turbo LoRA, 4 steps, guidance 0.

Losses, simplest first:

- **Output matching.**
  - Render (noise, prompt) → image pairs with the current pipeline, with prompts from the 51k
    training captions.
  - Train the student to reach the same image from the same noise in 4 steps.
  - Usual problem: blur, since a plain matching loss averages detail away. Starting from Turbo,
    which is already sharp, should help.
  - Cost: about 20k teacher images at a few seconds each, roughly 30–50 A40 hours.
- **Adversarial loss, added if the images come out blurry**, as ADD did for Turbo.
  - A discriminator compares the student's images with real MTG art; we have the 51k training
    images.
  - Keeps few-step images sharp, but is harder to tune and less stable. Stability's own Turbo
    training code isn't public.

Order:

1. Option 1.
2. If the style doesn't survive: steps 1–2 of this plan.
3. Then output matching.
4. The adversarial loss only if needed.

## What decides it

- Option 1 is cheap and answers the main question: how much of our style survives on Turbo.
- If it mostly survives, Turbo becomes the pass-1 model.
- If not, option 2 still gets fast previews without retraining.
