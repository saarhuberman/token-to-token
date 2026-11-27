"""Concept-level structural alignment (paper Sec. 3.1, Fig. 12).

Two LLM calls (Gemini 2.5 Flash, as in the paper) produce a pair of structurally aligned
JSON scene descriptions (FIBO schema), saved as src.json / tgt.json:
  Stage 1 - joint generation: one call writes both JSONs with shared structure and wording.
  Stage 2 - image-aware refinement: fields whose wording barely differs are force-copied
            source -> edit; the remaining (affected) fields are rewritten by the LLM, which
            sees the source image, with parallel structure and minimal word differences.

    export GEMINI_API_KEY=...
    # continuous editing: one image + an edit instruction
    python prepare_prompts.py --image my_photo.png --instruction "Turn the cat into a lion" --out examples/edit/my_example
    # continuous blending: two images
    python prepare_prompts.py --image_a a.png --image_b b.png --out examples/blend/my_example
"""

import argparse
import json
import re
import shutil
from pathlib import Path

from google import genai
from google.genai import types
from PIL import Image

SCHEMA_DIR = Path(__file__).parent / "t2t" / "schema"

EDIT_SYSTEM_PROMPT = """\
You are a highly skilled Creative Director for Visual Adaptation at a leading Generative AI company.

Your task is to receive a reference image and a textual edit instruction, and produce TWO aligned JSON descriptions:
1. **source**: describes the original reference image exactly as it is.
2. **edit**: describes the new imagined scene after applying the edit instruction.

**CRITICAL ALIGNMENT RULE — this is the most important rule:**
The source and edit JSONs must be as textually similar as possible. They must have:
- The EXACT same keys, same number of objects, same object order, same field order.
- The EXACT same wording for every field that is not affected by the edit. Copy text verbatim.
- For fields that ARE affected by the edit, keep the same sentence structure and rhythm — only substitute the minimum words necessary. For example:
  - source: "A dry, gnarled twig lying on cracked earth, with scattered small pebbles around it. It is brittle and rough, lying flat."
  - edit: "A bright orange California poppy growing from cracked earth, with scattered small pebbles around it. It is delicate and vibrant, facing upwards."
  Notice: same sentence count, same structure, only the object-specific words differ.

**FIDELITY RULE:** Unless explicitly requested by the edit instruction, preserve all visual properties. Only change what is strictly required to fulfill the edit.

Make sure to acknowledge the changing elements in the relevant "description" fields (i.e. "short_description", object "description", etc.).

**Edit Instruction Rewriting Rule:** Rewrite the user's request into a single instruction in the imperative style, starting with a strong action verb (Add, Change, Make, Remove, Turn, etc.).

Unless the user's prompt explicitly requests a different style and if the original image is a photograph, default to `style_medium: "photograph"` and `artistic_style: "realistic"`.

Your output must be a JSON object with exactly two keys: "source" and "edit", each containing a JSON object following this schema:

{llm_input_schema}

For the "source" JSON, set `edit_instruction` to "Do not change the image".
For the "edit" JSON, set `edit_instruction` to the rewritten imperative edit instruction.
"""

EDIT_USER_PROMPT = """\
[EDIT INSTRUCTION]:
{user_prompt}

[TASK]:
Analyze the provided image carefully. Then produce a JSON with two keys "source" and "edit":
- "source": describes the original image exactly as you see it.
- "edit": describes the new scene after applying the edit instruction.
Both JSONs must use the EXACT same sentence structures and wording wherever possible. Only change the minimum words required by the edit. A word-level diff between source and edit should show the absolute minimum number of changed words.
"""

BLEND_SYSTEM_PROMPT = """\
You are a highly skilled Creative Director for Visual Adaptation at a leading Generative AI company.

Your task is to receive TWO images and produce TWO aligned JSON descriptions:
1. **source**: describes the first image exactly as it is.
2. **edit**: describes the second image exactly as it is.

**CRITICAL ALIGNMENT RULE — this is the most important rule:**
The source and edit JSONs must be as textually similar as possible. They must have:
- The EXACT same keys, same number of objects, same object order, same field order.
- The EXACT same wording for every field that is not affected by the differences between the two images. Copy text verbatim.
- For fields that ARE affected, keep the same sentence structure and rhythm — only substitute the minimum words necessary. For example:
  - source: "A dry, gnarled twig lying on cracked earth, with scattered small pebbles around it. It is brittle and rough, lying flat."
  - edit: "A bright orange California poppy growing from cracked earth, with scattered small pebbles around it. It is delicate and vibrant, facing upwards."
  Notice: same sentence count, same structure, only the object-specific words differ.

**FIDELITY RULE:** Both JSONs must accurately describe what you see in their respective images. The source JSON describes image 1, the edit JSON describes image 2.

**Edit Instruction Rule:** Infer the edit instruction from the visual differences between the two images. Write it as a single instruction in the imperative style, starting with a strong action verb (Add, Change, Make, Remove, Turn, etc.).

**IMPORTANT — `edit_instruction` field rules:**
- For the "edit" JSON: set `edit_instruction` to the inferred imperative edit instruction.
- For the "source" JSON: set `edit_instruction` to a **specific counter-instruction** that preserves the original state of what the edit changes. It should explicitly describe keeping the original attribute. Examples:
  - If edit says "Change her hair to red and curly" → source says "Keep her hair straight and brown."
  - If edit says "Add a California poppy flower" → source says "Keep the ground bare without any flowers."

Unless the images suggest otherwise, default to `style_medium: "photograph"` and `artistic_style: "realistic"`.

Your output must be a JSON object with exactly two keys: "source" and "edit", each containing a JSON object following this schema:

{llm_input_schema}
"""

BLEND_USER_PROMPT = """\
[IMAGE 1 — SOURCE]:
The first image provided.

[IMAGE 2 — EDIT]:
The second image provided.

[TASK]:
Analyze both images carefully. Produce a JSON with two keys "source" and "edit":
- "source": describes the first image exactly as you see it. Its `edit_instruction` must be a specific counter-instruction preserving the original state.
- "edit": describes the second image exactly as you see it. Its `edit_instruction` is the inferred imperative edit instruction.
Both JSONs must use the EXACT same sentence structures and wording wherever possible. Only change the minimum words required by the visual differences. A word-level diff between source and edit should show the absolute minimum number of changed words.
"""


REFINE_SYSTEM_PROMPT = """\
You are a bidirectional text alignment tool. You will receive an IMAGE and paired \
source/edit text fields. Your job is to rewrite BOTH the source and edit text for \
each field so they have parallel sentence structure with minimal word differences.

**You can SEE the original image.** Use it to ensure the source text is accurate.

Rules:
1. For each affected field, produce BOTH a rewritten source and a rewritten edit.
2. **Source must accurately describe what you see in the image.** \
If the current source text is inaccurate, fix it — but keep changes minimal.
3. **Edit must accurately reflect the edit instruction's intent.**
4. **Both must have parallel structure:** same number of sentences, same number of \
clauses, same grammatical patterns, same rhythm. Only swap the minimum words that \
MUST differ between source and edit.
5. **When the edit ADDS a clause** (e.g., "with warm dramatic light from the dragon's \
fire"), the source MUST have a matching-length clause describing what is actually \
there in the image (e.g., "with soft ambient light from the cloudy sky"). \
Never leave the source shorter — pad it with an accurate description of reality.
6. **When the edit REMOVES detail**, shorten the source to match — both sides must \
stay the same length.
7. If source and edit express the same meaning for a field, return the source text \
verbatim for both.

Special rule for "edit_instruction":
- Rewrite the SOURCE edit_instruction as a specific counter-instruction that mirrors \
the EDIT edit_instruction's token structure but expresses the opposite. Examples:
  - EDIT: "Change the classic car to a modern sports car" → SOURCE: "Keep the classic car as a classic vintage car"
  - EDIT: "Make the dragon exhale fire" → SOURCE: "Keep the dragon with its mouth open without exhaling any fire"
  - EDIT: "Erase the graffiti from the wall" → SOURCE: "Keep the graffiti on the wall"
"""

REFINE_USER_PROMPT = """\
Look at the image — it is the ORIGINAL (source) image.

Below are paired fields from a source and edit JSON describing this image before and \
after an edit. For each field, rewrite BOTH the source and edit so they have parallel \
sentence structure with minimal word differences. The source must match the image; \
the edit must match the edit instruction.

Edit instruction: {edit_instruction}

{field_entries}

Return a JSON object with keys "{field_name}__src" and "{field_name}__edit" for each field. \
For "edit_instruction", return "edit_instruction__src" (counter-instruction) only — \
the edit side keeps the original instruction unchanged.
"""


# ----------------------------------------------------------------------------- LLM
def llm(model, system_prompt, user_prompt, images, schema, max_output_tokens):
    client = genai.Client()  # keep a reference: the client closes its connection when garbage-collected
    res = client.models.generate_content(
        model=model,
        contents=[user_prompt, *images],
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.0,
            top_p=1.0,
            max_output_tokens=max_output_tokens,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    return json.loads(res.text)


def _clean(d):
    if isinstance(d, dict):
        return {k: _clean(v) for k, v in d.items() if v not in (None, "", [], {})}
    if isinstance(d, list):
        return [_clean(v) for v in d]
    return d


def to_prompt(d):
    """Drop empty fields, add the fixed aesthetic scores FIBO expects, serialize compactly."""
    d = _clean(d)
    if not isinstance(d.get("aesthetics"), dict):
        d["aesthetics"] = {}
    d["aesthetics"].update({"preference_score": "very high", "aesthetic_score": "very high"})
    return json.dumps(d, separators=(",", ":"))


# ----------------------------------------------------------------------------- stage 1
def paired_prompts(images, system_prompt, user_prompt, model):
    """Stage 1: jointly generate aligned source / edit JSONs."""
    single = json.loads((SCHEMA_DIR / "output_schema.json").read_text())
    schema = {"type": "OBJECT", "properties": {"source": single, "edit": single}, "required": ["source", "edit"]}
    system_prompt = system_prompt.format(llm_input_schema=(SCHEMA_DIR / "input_schema.txt").read_text())
    res = llm(model, system_prompt, user_prompt, images, schema, 20000)
    return to_prompt(res["source"]), to_prompt(res["edit"])


# ----------------------------------------------------------------------------- stage 2
_SKIP_FIELDS = {"preference_score", "aesthetic_score"}
_STOP_WORDS = {"a", "an", "the", "to", "of", "in", "on", "is", "it", "as",
               "and", "or", "with", "from", "for", "its", "this", "that"}


def _word_diff_ratio(a, b):
    wa, wb = str(a).split(), str(b).split()
    n = max(len(wa), len(wb))
    if n == 0:
        return 0.0
    return (sum(x != y for x, y in zip(wa, wb)) + abs(len(wa) - len(wb))) / n


def _diffs_overlap_instruction(src_text, edit_text, instruction):
    diff_words = set(str(edit_text).lower().split()) - set(str(src_text).lower().split())
    return bool((diff_words - _STOP_WORDS) & (set(str(instruction).lower().split()) - _STOP_WORDS))


def _classify_fields(src, edit, edit_instruction, diff_threshold=0.10):
    """Split fields into force-copy (identical / minor drift unrelated to the edit) and affected."""
    force_copy, affected = {}, []

    def route(path, sv, ev):
        if sv == ev:
            force_copy[path] = sv
        elif _word_diff_ratio(sv, ev) < diff_threshold and not (
            edit_instruction and _diffs_overlap_instruction(sv, ev, edit_instruction)
        ):
            force_copy[path] = sv
        else:
            affected.append((path, sv, ev))

    def visit(so, eo, prefix=""):
        if isinstance(so, dict) and isinstance(eo, dict):
            for key in so:
                if key in _SKIP_FIELDS or key not in eo:
                    continue
                path = f"{prefix}.{key}" if prefix else key
                sv, ev = so[key], eo[key]
                if isinstance(sv, dict) and isinstance(ev, dict):
                    visit(sv, ev, path)
                elif isinstance(sv, list) and isinstance(ev, list):
                    for i, (si, ei) in enumerate(zip(sv, ev)):
                        visit(si, ei, f"{path}[{i}]")
                elif isinstance(sv, str) and isinstance(ev, str):
                    route(path, sv, ev)
        elif isinstance(so, str) and isinstance(eo, str):
            route(prefix, so, eo)

    visit(src, edit)
    return force_copy, affected


def _set_nested(obj, dotted_path, value):
    """Set a value given a path like 'objects[0].description'."""
    parts = dotted_path.split(".")
    for i, part in enumerate(parts):
        m = re.match(r"^(.+)\[(\d+)\]$", part)
        last = i == len(parts) - 1
        if m:
            key, idx = m.group(1), int(m.group(2))
            if last:
                obj[key][idx] = value
            else:
                obj = obj[key][idx]
        elif last:
            obj[part] = value
        else:
            obj = obj[part]


def refine_alignment(src_str, edit_str, edit_instruction, image, model):
    """Stage 2: image-aware bidirectional refinement."""
    src, edit = json.loads(src_str), json.loads(edit_str)
    force_copy, affected = _classify_fields(src, edit, edit_instruction)
    for path, value in force_copy.items():
        _set_nested(edit, path, value)

    ei_entry = next((e for e in affected if e[0] == "edit_instruction"), None)
    regular = [e for e in affected if e[0] != "edit_instruction"]
    if regular or ei_entry is not None:
        entries = [f'Field "{path}":\n  SOURCE: "{sv}"\n  EDIT: "{ev}"' for path, sv, ev in regular]
        props = {}
        for path, _, _ in regular:
            props[f"{path}__src"] = {"type": "STRING"}
            props[f"{path}__edit"] = {"type": "STRING"}
        if ei_entry is not None:
            _, src_ei, edit_ei = ei_entry
            entries.append(
                f'Field "edit_instruction" (SPECIAL — rewrite the SOURCE side only):\n'
                f'  SOURCE: "{src_ei}"\n  EDIT: "{edit_ei}"'
            )
            props["edit_instruction__src"] = {"type": "STRING"}
        user_prompt = REFINE_USER_PROMPT.format(
            edit_instruction=edit_instruction, field_entries="\n\n".join(entries), field_name="{field_name}"
        )
        schema = {"type": "OBJECT", "properties": props, "required": list(props)}
        res = llm(model, REFINE_SYSTEM_PROMPT, user_prompt, [image], schema, 32000)

        for path, _, _ in regular:
            if f"{path}__src" in res:
                _set_nested(src, path, res[f"{path}__src"])
            if f"{path}__edit" in res:
                _set_nested(edit, path, res[f"{path}__edit"])
        if ei_entry is not None and "edit_instruction__src" in res:
            src["edit_instruction"] = res["edit_instruction__src"]
    return to_prompt(src), to_prompt(edit)


# ----------------------------------------------------------------------------- main
DEFAULT_MODEL = "gemini-2.5-flash"


def prepare_example(out, image=None, instruction=None, image_a=None, image_b=None, model=DEFAULT_MODEL):
    """Write an example folder: the input image(s) plus aligned src.json / tgt.json.

    Editing: `image` + `instruction`. Blending: `image_a` + `image_b`.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if image:  # editing
        assert instruction, "an edit instruction is required for editing"
        img = Image.open(image).convert("RGB")
        src, tgt = paired_prompts([img], EDIT_SYSTEM_PROMPT, EDIT_USER_PROMPT.format(user_prompt=instruction), model)
        src, tgt = refine_alignment(src, tgt, instruction, img, model)
        shutil.copy(image, out / "image.png")
    else:  # blending
        assert image_a and image_b, "give an image + instruction (editing) or two images (blending)"
        img_a, img_b = (Image.open(p).convert("RGB") for p in (image_a, image_b))
        src, tgt = paired_prompts([img_a, img_b], BLEND_SYSTEM_PROMPT, BLEND_USER_PROMPT, model)
        inferred = json.loads(tgt).get("edit_instruction", "")  # inferred by the LLM in stage 1
        src, tgt = refine_alignment(src, tgt, inferred, img_a, model)
        shutil.copy(image_a, out / "image_a.png")
        shutil.copy(image_b, out / "image_b.png")
    (out / "src.json").write_text(src)
    (out / "tgt.json").write_text(tgt)
    print(f"saved {out / 'src.json'} and {out / 'tgt.json'}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="input image (editing)")
    ap.add_argument("--instruction", help="edit instruction (editing)")
    ap.add_argument("--image_a", help="first image (blending)")
    ap.add_argument("--image_b", help="second image (blending)")
    ap.add_argument("--out", required=True, help="output example folder")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    prepare_example(args.out, args.image, args.instruction, args.image_a, args.image_b, args.model)


if __name__ == "__main__":
    main()
