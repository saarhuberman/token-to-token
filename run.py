"""Token-to-Token: continuous editing and blending with FIBO-Edit or FLUX.2 [klein].

Examples:
    python run.py --model fibo  --task edit  --example examples/edit/origami
    python run.py --model flux2 --task edit  --example examples/edit/origami
    python run.py --model fibo  --task blend --example examples/blend/farmer_scientist
    python run.py --model flux2 --task blend --example examples/blend/farmer_scientist

An example folder contains `src.json` / `tgt.json` (structurally aligned prompts, see
prepare_prompts.py) and either `image.png` (edit) or `image_a.png` + `image_b.png` (blend).
"""

import argparse
import json
import math
from pathlib import Path

import torch
from PIL import Image

FIBO_ID = "briaai/Fibo-Edit"
FIBO_REVISION = "2d9fd1441437c50dc7cad51c80af5ebb7963d96f"  # revision used for the released results
FLUX2_ID = "black-forest-labs/FLUX.2-klein-base-9B"

# Embedding-alignment settings used in the paper (shared by both models)
T2T_KWARGS = dict(interpolation_mode="all_layers", field_masked_projection=True)


def load_pipeline(model, offload=True):
    if model == "fibo":
        from t2t.pipeline_fibo import BriaFiboSliderPipeline

        pipe = BriaFiboSliderPipeline.from_pretrained(FIBO_ID, revision=FIBO_REVISION, torch_dtype=torch.bfloat16)
    else:
        from t2t.pipeline_flux2 import Flux2KleinSliderPipeline

        pipe = Flux2KleinSliderPipeline.from_pretrained(FLUX2_ID, torch_dtype=torch.bfloat16)
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    return pipe


def generate(pipe, model, images, prompt, prompt_src, alpha, seed, size=None, **kwargs):
    """One T2T generation at interpolation weight `alpha` (0 = src prompt, 1 = tgt prompt)."""
    common = dict(prompt=prompt, prompt_src=prompt_src, interpolate_alpha=alpha, **T2T_KWARGS, **kwargs)
    image = images if len(images) > 1 else images[0]
    if model == "fibo":
        w, h = size or (1024, 1024)
        return pipe(
            image=image, num_inference_steps=50, guidance_scale=5.0, negative_prompt="",
            width=w, height=h, generator=torch.Generator("cuda").manual_seed(seed), **common,
        ).images[0]
    size = {"width": size[0], "height": size[1]} if size else {}
    return pipe(
        image=image, num_inference_steps=50, guidance_scale=4.0,
        generator=torch.Generator().manual_seed(seed), **size, **common,
    ).images[0]


# ----------------------------------------------------------------------------- edit
def edit_alpha(strength, start=0.5):
    """Project a uniform edit strength in [0, 1] onto the interpolation weight.

    The edit response is not linear in alpha: frames barely change for alpha < ~0.5 and the
    edit happens between 0.5 and 1. strength=0 keeps alpha=0 (the source image); strength in
    (0, 1] maps linearly onto [start, 1]. With start=0.5, strengths [0, .2, .4, .6, .8, 1]
    give the paper grid [0, .6, .7, .8, .9, 1].
    """
    return 0.0 if strength == 0 else start + (1.0 - start) * strength


def run_edit(pipe, model, ex, out, strengths, seed, start=0.5):
    image = Image.open(ex / "image.png").convert("RGB")
    src, tgt = (ex / "src.json").read_text(), (ex / "tgt.json").read_text()
    for s in strengths:
        img = generate(pipe, model, [image], tgt, src, edit_alpha(s, start), seed, size=(1024, 1024))
        img.save(out / f"strength_{s:.2f}.png")
        print(f"saved {out / f'strength_{s:.2f}.png'} (alpha={edit_alpha(s, start):.2f})")


# ----------------------------------------------------------------------------- blend
def _with_instruction(json_str, alpha):
    d = json.loads(json_str)
    d["edit_instruction"] = (
        "Keep the image identical to the reference image" if alpha in (0.0, 1.0)
        else "Generate an image according to the text, use the reference images as visual guides"
    )
    return json.dumps(d)


def _sigmoid(alpha, k=10.0):
    f = lambda x: 1.0 / (1.0 + math.exp(-k * (x - 0.5)))
    return (f(alpha) - f(0.0)) / (f(1.0) - f(0.0))


def run_blend(pipe, model, ex, out, alphas, seed):
    img_a = Image.open(ex / "image_a.png").convert("RGB")
    img_b = Image.open(ex / "image_b.png").convert("RGB")
    if model == "fibo":
        img_a, img_b = (im.resize((1024, 1024), Image.LANCZOS) for im in (img_a, img_b))
    src, tgt = (ex / "src.json").read_text(), (ex / "tgt.json").read_text()
    for a in alphas:
        if a in (0.0, 1.0):  # endpoints: reconstruct the corresponding input image
            ref, p = (img_a, src) if a == 0.0 else (img_b, tgt)
            p = _with_instruction(p, a)
            img = generate(pipe, model, [ref], p, p, 0.0, seed)
        else:
            # Both images are references; their attention keys are scaled by a sigmoid schedule
            # of alpha (the closer image is placed first). FIBO scales the single-stream blocks only.
            s = _sigmoid(a)
            refs, scales = ([img_a, img_b], [1 - s, s]) if a <= 0.5 else ([img_b, img_a], [s, 1 - s])
            extra = {"key_scale_num_layers": "single_only"} if model == "fibo" else {}
            img = generate(
                pipe, model, refs, _with_instruction(tgt, a), _with_instruction(src, a), a, seed,
                image_key_scales=scales, **extra,
            )
        img.save(out / f"alpha_{a:.2f}.png")
        print(f"saved {out / f'alpha_{a:.2f}.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["fibo", "flux2"], required=True)
    ap.add_argument("--task", choices=["edit", "blend"], required=True)
    ap.add_argument("--example", required=True, help="example folder")
    ap.add_argument("--out", default="results")
    ap.add_argument("--alphas", type=float, nargs="+", default=None,
                    help="edit: edit strengths in [0,1] (default 0 .2 .4 .6 .8 1); blend: blend weights (default 0..1 step .1)")
    ap.add_argument("--edit_start", type=float, default=0.5,
                    help="edit: alpha that strength>0 starts from (strength s -> start + (1-start)*s; 0 = no projection)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_offload", action="store_true", help="keep the whole model on GPU (needs >40GB)")
    args = ap.parse_args()

    if args.alphas is None:
        args.alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] if args.task == "edit" else [round(i / 10, 1) for i in range(11)]

    ex = Path(args.example)
    out = Path(args.out) / f"{args.model}_{args.task}" / ex.name
    out.mkdir(parents=True, exist_ok=True)
    pipe = load_pipeline(args.model, offload=not args.no_offload)

    with torch.no_grad():
        if args.task == "edit":
            run_edit(pipe, args.model, ex, out, args.alphas, args.seed, args.edit_start)
        else:
            run_blend(pipe, args.model, ex, out, args.alphas, args.seed)


if __name__ == "__main__":
    main()
