<div align="center">

# Token-to-Token Alignment of Text Embeddings for Semantic Blending

**NeurIPS 2026 (Spotlight)**

Saar Huberman, Ron Mokady, Or Patashnik, Daniel Cohen-Or

Tel Aviv University, BRIA AI

<a href="https://arxiv.org/abs/2606.24021"><img src="https://img.shields.io/badge/arXiv-2606.24021-b31b1b.svg" height=20.5></a>
<a href="https://saarhuberman.github.io/token-to-token/"><img src="https://img.shields.io/static/v1?label=Project&message=Website&color=red" height=20.5></a>

</div>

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
`--alphas` sets the edit strengths in `[0, 1]`: `0` returns the input image and `1` gives the full edit (default `0 0.2 0.4 0.6 0.8 1`).

## Continuous blending
```bash
python run.py --model fibo  --task blend --example examples/blend/vendor_librarian
python run.py --model flux2 --task blend --example examples/blend/farmer_scientist
```
`--alphas` are the blend weights (default `0.0 0.1 ... 1.0`).

Results are saved to `results/<model>_<task>/<example>/`.

## Your own images
Pass raw inputs instead of `--example`. The aligned JSON prompts are generated with Gemini 2.5 Flash (joint generation, then image-aware refinement, as in the paper) and saved next to the outputs, so the output folder can be reused with `--example` without calling Gemini again.
```bash
export GEMINI_API_KEY=...   # only needed for raw inputs
# editing: an image + an edit instruction
python run.py --model fibo --task edit  --image photo.png --instruction "Turn the cat into a lion"
# blending: two images
python run.py --model fibo --task blend --image_a a.png --image_b b.png
```
To generate only the prompts, use `python prepare_prompts.py` with the same inputs and `--out <folder>`. If `gemini-2.5-flash` is unavailable for your account, pass `--gemini_model gemini-3.8-flash` (or `--model` for `prepare_prompts.py`).

## Examples
Each example folder holds `src.json` and `tgt.json` plus the input image(s):
```
examples/edit/origami/            image.png, src.json, tgt.json
examples/edit/rose_dried/         image.png, src.json, tgt.json   (image from PIE-Bench)
examples/blend/vendor_librarian/   image_a.png, image_b.png, src.json, tgt.json
examples/blend/farmer_scientist/  image_a.png, image_b.png, src.json, tgt.json
```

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
