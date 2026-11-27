# Token-to-Token Alignment of Text Embeddings for Semantic Blending

> **Saar Huberman, Ron Mokady, Or Patashnik, Daniel Cohen-Or**
>
> Tel Aviv University, BRIA AI

<a href="https://saarhuberman.github.io/token-to-token/"><img src="https://img.shields.io/static/v1?label=Project&message=Website&color=red" height=20.5></a>
<a href="https://arxiv.org/abs/2606.24021"><img src="https://img.shields.io/badge/arXiv-T2T-b31b1b.svg" height=20.5></a>

<p align="center">
<img src="images/teaser.png" width="800px"/>
</p>

Official implementation of "Token-to-Token Alignment of Text Embeddings for Semantic Blending".
Supports **continuous editing** and **continuous blending** with [FIBO-Edit](https://huggingface.co/briaai/Fibo-Edit) and [FLUX.2 [klein] base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B).

## Installation
```bash
git clone -b main https://github.com/saarhuberman/token-to-token.git
cd token-to-token
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
hf auth login   # accept the model licenses on the Hub first
```
Without [uv](https://docs.astral.sh/uv/), `python -m venv .venv` and `pip install -r requirements.txt` work as well. Models are downloaded on first use. The default CPU offload runs on a 24GB GPU; FLUX.2 [klein] also needs about 40GB of RAM (or swap). On GPUs with more than 40GB, add `--no_offload`.

## Continuous editing
```bash
python run.py --model fibo  --task edit --example examples/edit/origami
python run.py --model flux2 --task edit --example examples/edit/rose_dried
```
`--alphas` sets edit strengths in `[0, 1]` (default `0 0.2 0.4 0.6 0.8 1`). The edit happens mostly in the upper half of the interpolation range, so a strength `s > 0` is mapped to `α = 0.5 + 0.5·s`; `s = 0` returns the input image. Use `--edit_start` to change the 0.5 offset (`0` disables the mapping).

To reproduce the paper's FLUX.2 rose example, pass its α values directly:
```bash
python run.py --model flux2 --task edit --example examples/edit/rose_dried --edit_start 0 --alphas 0 0.5 0.6 0.7 0.8 1.0
```

## Continuous blending
```bash
python run.py --model fibo  --task blend --example examples/blend/farmer_scientist
python run.py --model flux2 --task blend --example examples/blend/farmer_scientist
```
`--alphas` are the blend weights (default `0.0 0.1 ... 1.0`).

Results are saved to `results/<model>_<task>/<example>/`.

## Preparing prompts for your own images
`prepare_prompts.py` writes the structurally aligned JSON prompts with Gemini 2.5 Flash, in two steps as in the paper: joint generation of both descriptions, then image-aware refinement.
```bash
export GEMINI_API_KEY=...
# editing: an image + an edit instruction
python prepare_prompts.py --image photo.png --instruction "Turn the cat into a lion" --out examples/edit/cat_lion
# blending: two images
python prepare_prompts.py --image_a a.png --image_b b.png --out examples/blend/my_pair
```
If `gemini-2.5-flash` is unavailable for your account, pass `--model gemini-3.8-flash`.

## Examples
Each example folder holds `src.json` and `tgt.json` plus the input image(s):
```
examples/edit/origami/            image.png, src.json, tgt.json
examples/edit/rose_dried/         src.json, tgt.json   (image.png: see below)
examples/blend/farmer_scientist/  image_a.png, image_b.png, src.json, tgt.json
```
The rose input is from [PIE-Bench](https://github.com/cure-lab/PnPInversion) and is not included. Download PIE-Bench and copy `4_change_attribute_content_40/424000000004` to `examples/edit/rose_dried/image.png`.

## License
Released under [CC-BY-NC-4.0](LICENSE), for non-commercial use only. The models are subject to their own licenses: [FIBO-Edit](https://huggingface.co/briaai/Fibo-Edit) and [FLUX.2 [klein] base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B).

## Citation
```bibtex
@article{huberman2026token,
  title={Token-to-Token Alignment of Text Embeddings for Semantic Blending},
  author={Huberman, Saar and Mokady, Ron and Patashnik, Or and Cohen-Or, Daniel},
  journal={arXiv preprint arXiv:2606.24021},
  year={2026}
}
```
