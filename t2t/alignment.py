import math
from typing import Optional, Tuple, List, Dict

import os
import torch
import torch.nn.functional as F
_PUNCT = set('{}[]:",')



def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)




def blend_embeds(
    tgt: torch.Tensor,
    src: torch.Tensor,
    a: float,
    op: str = "linear",
    eps: float = 1e-6,
    parallel_tol: float = 1e-4,
) -> torch.Tensor:
    """Combine aligned target/source hidden states at slider position `a`.

    Convention matches the pipeline: `a=1` -> pure target, `a=0` -> pure source.

    op="linear"  ->  a * tgt + (1 - a) * src        (paper behaviour, default)
    op="slerp"   ->  per-token spherical interpolation along the same endpoints

    SLERP falls back to LERP wherever the two token vectors are near-parallel or
    near-antiparallel (sin(theta) ~ 0), which is the common case after alignment
    and would otherwise divide by ~0.
    """
    lin = a * tgt + (1.0 - a) * src
    if op == "linear":
        return lin
    if op != "slerp":
        raise ValueError(f"Unknown interpolation_op: {op!r} (expected 'linear' or 'slerp')")

    # Endpoints are identical under both operators; skip the math (and any
    # floating-point drift) so alpha=0/alpha=1 reproduce the linear run exactly.
    if a == 0.0 or a == 1.0:
        return lin

    f_tgt, f_src = tgt.float(), src.float()
    n_tgt = _l2norm(f_tgt, eps)
    n_src = _l2norm(f_src, eps)
    cos = (n_tgt * n_src).sum(-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    th = cos.acos()
    s = th.sin()
    # `a` weights the target, mirroring the linear branch above.
    out = (((1.0 - a) * th).sin() / s) * f_src + ((a * th).sin() / s) * f_tgt

    degenerate = s.abs() < parallel_tol

    out = torch.where(degenerate, lin.float(), out)
    return out.to(tgt.dtype)



def _gaussian_pos_bias(
    tgt_len: int,
    src_len: int,
    sigma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Returns bias of shape [tgt_len, src_len] with values:
        - (i-j)^2 / (2*sigma^2)
    i indexes target positions, j indexes source positions.
    """
    i = torch.arange(tgt_len, device=device, dtype=dtype).unsqueeze(1)  # [m,1]
    j = torch.arange(src_len, device=device, dtype=dtype).unsqueeze(0)  # [1,n]
    return -((i - j) ** 2) / (2.0 * (sigma ** 2))



@torch.no_grad()
def cross_correspondence_attention(
    src: torch.Tensor,
    tgt: torch.Tensor,
    src_mask: Optional[torch.Tensor] = None,
    tgt_mask: Optional[torch.Tensor] = None,
    *,
    temperature: float = 0.2,
    use_cosine: bool = True,
    # multi-head projection options
    num_heads: int = 0,
    proj_q: Optional[torch.nn.Module] = None,
    proj_k: Optional[torch.nn.Module] = None,
    # positional prior on logits (recommended for structured JSON)
    pos_sigma: Optional[float] = None,
    pos_beta: float = 1.0,
    # transport
    transport_src: Optional[torch.Tensor] = None,
    topk: Optional[int] = None,
    allowed_mask: Optional[torch.Tensor] = None,  # [B, Nt, Ns] True = allowed
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Compute correspondence matrix A between tgt tokens (queries) and src tokens (keys),
    optionally transport features from src into tgt token order.

    Args:
        src: [B, Ns, D] source token embeddings (e.g., final hidden states)
        tgt: [B, Nt, D] target token embeddings
        src_mask: [B, Ns] bool or 0/1 mask where True/1 means "valid token"
        tgt_mask: [B, Nt] bool or 0/1 mask where True/1 means "valid token"
        temperature: softmax temperature (lower => sharper alignment)
        use_cosine: if True, L2-normalize before similarity
        num_heads: if >0, compute multi-head correspondences using proj_q/proj_k
                  and average A_h AFTER softmax (safe).
        proj_q/proj_k: linear projections mapping D -> (num_heads * Dh).
                       If None and num_heads>0, will fall back to splitting D evenly.
        pos_sigma: if set, adds gaussian near-diagonal bias to logits
        pos_beta: strength multiplier for positional bias
        transport_src: if provided, [B, Ns, Dv] to be transported using A => [B, Nt, Dv]
                       If None, returns only A.
        topk: if set, sparsify attention by keeping only topk src positions per tgt token.

    Returns:
        A: [B, Nt, Ns] correspondence weights (rows sum to 1 over Ns for valid tgt tokens)
        transported: [B, Nt, Dv] if transport_src is provided else None
    """
    assert src.dim() == 3 and tgt.dim() == 3, "src/tgt must be [B, N, D]"
    B, Ns, D = src.shape
    Bt, Nt, Dt = tgt.shape
    assert B == Bt and D == Dt, "src/tgt must share batch and hidden dim"

    device, dtype = src.device, src.dtype

    # Default masks: all valid
    if src_mask is None:
        src_mask = torch.ones((B, Ns), device=device, dtype=torch.bool)
    else:
        src_mask = src_mask.to(device=device).bool()

    if tgt_mask is None:
        tgt_mask = torch.ones((B, Nt), device=device, dtype=torch.bool)
    else:
        tgt_mask = tgt_mask.to(device=device).bool()

    # Build logits S: [B, Nt, Ns]
    if num_heads and num_heads > 0:
        # Multi-head correspondence, average A_h AFTER softmax.
        # Either use provided projections (recommended) or split D.
        if proj_q is not None and proj_k is not None:
            q = proj_q(tgt)  # [B, Nt, H*Dh]
            k = proj_k(src)  # [B, Ns, H*Dh]
            H = num_heads
            Dh = q.shape[-1] // H
            q = q.view(B, Nt, H, Dh).transpose(1, 2)  # [B, H, Nt, Dh]
            k = k.view(B, Ns, H, Dh).transpose(1, 2)  # [B, H, Ns, Dh]
        else:
            # Split D evenly across heads (no learned projections).
            H = num_heads
            assert D % H == 0, "D must be divisible by num_heads when proj_q/proj_k are None"
            Dh = D // H
            q = tgt.view(B, Nt, H, Dh).transpose(1, 2)  # [B, H, Nt, Dh]
            k = src.view(B, Ns, H, Dh).transpose(1, 2)  # [B, H, Ns, Dh]

        if use_cosine:
            q = _l2norm(q)
            k = _l2norm(k)

        # [B, H, Nt, Ns]
        logits_h = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)
        logits_h = logits_h / max(temperature, 1e-6)

        # Positional bias (same for all heads)
        if pos_sigma is not None:
            bias = _gaussian_pos_bias(Nt, Ns, pos_sigma, device, dtype)  # [Nt, Ns]
            logits_h = logits_h + pos_beta * bias.unsqueeze(0).unsqueeze(0)

        # Mask invalid src tokens
        src_invalid = ~src_mask  # [B, Ns]
        logits_h = logits_h.masked_fill(src_invalid.unsqueeze(1).unsqueeze(2), float("-inf"))

        # Hard gating mask (broadcast to heads)
        if allowed_mask is not None:
            am = allowed_mask.to(device=device).bool()  # [B, Nt, Ns]
            logits_h = logits_h.masked_fill(~am.unsqueeze(1), float("-inf"))

        # Softmax per head
        A_h = torch.softmax(logits_h, dim=-1)  # [B, H, Nt, Ns]

        # Mask invalid tgt rows to be safe (set to 0)
        A_h = A_h * tgt_mask.unsqueeze(1).unsqueeze(-1)

        # Average heads AFTER softmax (safe mixture of transport plans)
        A = A_h.mean(dim=1)  # [B, Nt, Ns]

    else:
        # Single-head cosine / dot-product correspondence
        q = tgt
        k = src
        if use_cosine:
            q = _l2norm(q)
            k = _l2norm(k)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)  # [B, Nt, Ns]
        logits = logits / max(temperature, 1e-6)

        if pos_sigma is not None:
            bias = _gaussian_pos_bias(Nt, Ns, pos_sigma, device, dtype)  # [Nt, Ns]
            logits = logits + pos_beta * bias.unsqueeze(0)

        logits = logits.masked_fill((~src_mask).unsqueeze(1), float("-inf"))

        if allowed_mask is not None:
            am = allowed_mask.to(device=device).bool()  # [B, Nt, Ns]
            logits = logits.masked_fill(~am, float("-inf"))

        A = torch.softmax(logits, dim=-1)  # [B, Nt, Ns]
        A = A * tgt_mask.unsqueeze(-1)

    # Optional sparsification: keep only topk keys per query token
    if topk is not None and topk > 0 and topk < Ns:
        topv, topi = torch.topk(A, k=topk, dim=-1)  # [B, Nt, topk]
        A_sparse = torch.zeros_like(A)
        A_sparse.scatter_(-1, topi, topv)
        # Renormalize rows (avoid div by 0)
        row_sum = A_sparse.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        A = A_sparse / row_sum

    transported = None
    if transport_src is not None:
        # transport_src: [B, Ns, Dv] => [B, Nt, Dv]
        assert transport_src.shape[0] == B and transport_src.shape[1] == Ns, "transport_src must be [B, Ns, Dv]"
        transported = torch.matmul(A, transport_src)

    return A, transported




def token_spans(tokenizer, text: str):
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
    ids = enc["input_ids"]
    spans = enc["offset_mapping"]
    toks = [tokenizer.decode([i], clean_up_tokenization_spaces=False) for i in ids]
    return ids, toks, spans

def find_objects_array_span(text: str) -> Optional[Tuple[int, int]]:
    key = '"objects"'
    i = text.find(key)
    if i < 0: return None
    j = i + len(key)
    while j < len(text) and text[j] != ":": j += 1
    if j >= len(text): return None
    j += 1
    while j < len(text) and text[j].isspace(): j += 1
    if j >= len(text) or text[j] != "[": return None
    start = j

    depth, in_str, esc = 0, False, False
    k = j
    while k < len(text):
        ch = text[k]
        if in_str:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"': in_str = False
        else:
            if ch == '"': in_str = True
            elif ch == "[": depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0: return (start, k + 1)
        k += 1
    return None

def _json_extract_global_fields(text: str, objects_span: Optional[Tuple[int,int]]) -> List[Tuple[int,int,str]]:
    """
    Returns labeled char-spans outside objects:
      (start,end, field_str) where field_str is KEY:<path> or VAL:<path>
    Lightweight JSON scan; assumes valid JSON and string keys.
    """
    labels = []
    path = []                    # stack of keys for nested objects/arrays (ignores array indices)
    in_str, esc = False, False
    s0 = -1
    expecting_key = False
    pending_key: Optional[str] = None
    prim0 = -1

    def inside_objects(pos: int) -> bool:
        return objects_span is not None and objects_span[0] <= pos < objects_span[1]

    def full_path(k: str) -> str:
        return ".".join(path + [k]) if path else k

    i, n = 0, len(text)
    while i < n:
        ch = text[i]

        if in_str:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"':
                in_str = False
                s1 = i + 1
                raw = text[s0:s1]
                val = raw[1:-1]  # key/value content
                if expecting_key:
                    if not inside_objects(s0):
                        labels.append((s0, s1, f"KEY:{full_path(val)}"))
                    expecting_key = False
                    pending_key = val
                elif pending_key is not None:
                    if not inside_objects(s0):
                        labels.append((s0, s1, f"VAL:{full_path(pending_key)}"))
                    pending_key = None
                s0 = -1
            i += 1
            continue

        if prim0 != -1:
            if ch in [",", "}", "]"] or ch.isspace():
                prim1 = i
                if pending_key is not None and not inside_objects(prim0):
                    labels.append((prim0, prim1, f"VAL:{full_path(pending_key)}"))
                    pending_key = None
                prim0 = -1
                continue
            i += 1
            continue

        if ch.isspace():
            i += 1
            continue
        if ch == '"':
            in_str = True
            esc = False
            s0 = i
            i += 1
            continue
        if ch == "{":
            expecting_key = True
            i += 1
            continue
        if ch == "}":
            # end of nested container => pop path if we were inside a key-scope
            if path: path.pop()
            pending_key = None
            expecting_key = False
            i += 1
            continue
        if ch == ":":
            i += 1
            continue
        if ch == ",":
            expecting_key = True
            i += 1
            continue
        if ch == "[":
            # array value for pending_key => keep key in path while inside
            if pending_key is not None:
                path.append(pending_key)
                pending_key = None
            i += 1
            continue
        if ch == "]":
            if path: path.pop()
            pending_key = None
            expecting_key = False
            i += 1
            continue

        # primitive value begins
        if pending_key is not None:
            prim0 = i
            i += 1
            continue

        i += 1

    return labels

def _lookup_best_label(labels: List[Tuple[int,int,str]], a: int, b: int) -> Optional[str]:
    best, best_ol = None, 0
    for s0, s1, lab in labels:
        ol = max(0, min(b, s1) - max(a, s0))
        if ol > best_ol:
            best_ol = ol
            best = lab
    return best if best_ol > 0 else None

def classify_json_tokens(tokenizer, text: str):
    """
    Returns:
      in_objects [N] bool
      is_struct  [N] bool
      field_id   [N] long (>=0 only for GLOBAL tokens; -1 otherwise)
      tokens     [N] str  (debug)
    """
    _, toks, spans = token_spans(tokenizer, text)
    obj_span = find_objects_array_span(text)
    labels = _json_extract_global_fields(text, obj_span)

    N = len(toks)
    in_objects = torch.zeros(N, dtype=torch.bool)
    is_struct  = torch.zeros(N, dtype=torch.bool)
    field_str  = [None] * N

    for i, (tok, (a, b)) in enumerate(zip(toks, spans)):
        # special tokens often have (0,0)
        if a == 0 and b == 0:
            is_struct[i] = True
            continue

        # objects region: free, no field
        if obj_span is not None and a >= obj_span[0] and b <= obj_span[1]:
            in_objects[i] = True
            continue

        # punctuation-only => STRUCT
        st = tok.strip()
        if st and all(ch in _PUNCT for ch in st):
            is_struct[i] = True
            continue

        lab = _lookup_best_label(labels, a, b)
        field_str[i] = lab
        if lab is None:
            # conservative fallback: treat unrecognized as STRUCT (prevents all -inf rows)
            is_struct[i] = True

    # field string -> ids
    uniq = sorted({s for s in field_str if s is not None})
    f2i = {s: k for k, s in enumerate(uniq)}
    field_id = torch.full((N,), -1, dtype=torch.long)
    for i, s in enumerate(field_str):
        if s is not None:
            field_id[i] = f2i[s]

    return in_objects, is_struct, field_id, toks, spans, obj_span, f2i

def build_allowed_mask_from_two_jsons(tokenizer, src_json: str, tgt_json: str, device=None) -> Tuple[torch.Tensor, Dict]:
    """
    Returns:
      allowed_mask: [1, Nt, Ns] bool
      debug: dict
    """
    s_obj, s_struct, s_fid, s_toks, s_spans, s_obj_span, s_f2i = classify_json_tokens(tokenizer, src_json)
    t_obj, t_struct, t_fid, t_toks, t_spans, t_obj_span, t_f2i = classify_json_tokens(tokenizer, tgt_json)

    # unify field-id namespaces by string label (so src/tgt compare correctly)
    # Map both sides' string labels into a single id space.
    # (We rebuild ids using combined f2i.)
    # Recover per-token label strings:
    def id_to_str_map(f2i): return {v: k for k, v in f2i.items()}
    s_i2f = id_to_str_map(s_f2i)
    t_i2f = id_to_str_map(t_f2i)
    s_lab = [s_i2f.get(int(x), None) if x >= 0 else None for x in s_fid.tolist()]
    t_lab = [t_i2f.get(int(x), None) if x >= 0 else None for x in t_fid.tolist()]
    all_fields = sorted({x for x in (s_lab + t_lab) if x is not None})
    f2i = {s: k for k, s in enumerate(all_fields)}

    Ns, Nt = len(s_toks), len(t_toks)
    s_fid2 = torch.full((Ns,), -1, dtype=torch.long)
    t_fid2 = torch.full((Nt,), -1, dtype=torch.long)
    for i, s in enumerate(s_lab):
        if s is not None: s_fid2[i] = f2i[s]
    for i, s in enumerate(t_lab):
        if s is not None: t_fid2[i] = f2i[s]

    s_global = (~s_struct) & (~s_obj) & (s_fid2 >= 0)
    t_global = (~t_struct) & (~t_obj) & (t_fid2 >= 0)

    allowed = (t_struct[:, None] & s_struct[None, :]) \
           |  (t_obj[:, None] & s_obj[None, :]) \
           |  (t_global[:, None] & s_global[None, :] & (t_fid2[:, None] == s_fid2[None, :]))

    allowed = allowed.unsqueeze(0)  # [1, Nt, Ns]
    if device is not None:
        allowed = allowed.to(device)

    debug = dict(
        src_tokens=s_toks, tgt_tokens=t_toks,
        src_spans=s_spans, tgt_spans=t_spans,
        src_objects_span=s_obj_span, tgt_objects_span=t_obj_span,
        src_in_objects=s_obj, tgt_in_objects=t_obj,
        src_is_struct=s_struct, tgt_is_struct=t_struct,
        src_field_id=s_fid2, tgt_field_id=t_fid2,
        field_vocab=f2i,
    )
    return allowed, debug


def build_allowed_mask_with_chat_template(
    tokenizer,
    src_json_raw: str,
    tgt_json_raw: str,
    src_text_wrapped: str,
    tgt_text_wrapped: str,
    device=None,
) -> Tuple[torch.Tensor, Dict]:
    """
    Build allowed_mask for chat-template-wrapped JSON prompts (e.g. Qwen3/Klein).

    Chat template prefix/suffix tokens get strict 1:1 diagonal alignment
    (they are identical on both sides). JSON content tokens use the standard
    field-masked projection. Cross-region alignment is blocked.
    """
    # 1. Get the base field mask from the wrapped text (correct dimensions)
    base_mask, base_debug = build_allowed_mask_from_two_jsons(
        tokenizer, src_text_wrapped, tgt_text_wrapped, device=None
    )
    _, Nt, Ns = base_mask.shape

    # 2. Find where the raw JSON sits inside the wrapped text
    src_json_start = src_text_wrapped.find(src_json_raw)
    src_json_end = src_json_start + len(src_json_raw)
    tgt_json_start = tgt_text_wrapped.find(tgt_json_raw)
    tgt_json_end = tgt_json_start + len(tgt_json_raw)

    # 3. Tokenize wrapped texts with offset mapping to classify token regions
    enc_src = tokenizer(src_text_wrapped, return_offsets_mapping=True, add_special_tokens=True)
    enc_tgt = tokenizer(tgt_text_wrapped, return_offsets_mapping=True, add_special_tokens=True)

    def classify_region(offsets, json_start, json_end):
        regions = []
        for a, b in offsets:
            if a == 0 and b == 0:
                regions.append(0)  # special token (BOS) → prefix
            elif b <= json_start:
                regions.append(0)  # prefix
            elif a >= json_end:
                regions.append(2)  # suffix
            else:
                regions.append(1)  # json content
        return regions

    src_regions = classify_region(enc_src["offset_mapping"], src_json_start, src_json_end)
    tgt_regions = classify_region(enc_tgt["offset_mapping"], tgt_json_start, tgt_json_end)

    # 4. Build region boolean masks
    src_is_pre = torch.tensor([r == 0 for r in src_regions], dtype=torch.bool)
    src_is_json = torch.tensor([r == 1 for r in src_regions], dtype=torch.bool)
    src_is_suf = torch.tensor([r == 2 for r in src_regions], dtype=torch.bool)
    tgt_is_pre = torch.tensor([r == 0 for r in tgt_regions], dtype=torch.bool)
    tgt_is_json = torch.tensor([r == 1 for r in tgt_regions], dtype=torch.bool)
    tgt_is_suf = torch.tensor([r == 2 for r in tgt_regions], dtype=torch.bool)

    # 5. Build the fixed mask
    fixed = torch.zeros(1, Nt, Ns, dtype=torch.bool)

    # Prefix ↔ prefix: strict 1:1 diagonal
    src_pre_idx = torch.where(src_is_pre)[0]
    tgt_pre_idx = torch.where(tgt_is_pre)[0]
    for k in range(min(len(src_pre_idx), len(tgt_pre_idx))):
        fixed[0, tgt_pre_idx[k], src_pre_idx[k]] = True

    # Suffix ↔ suffix: strict 1:1 diagonal
    src_suf_idx = torch.where(src_is_suf)[0]
    tgt_suf_idx = torch.where(tgt_is_suf)[0]
    for k in range(min(len(src_suf_idx), len(tgt_suf_idx))):
        fixed[0, tgt_suf_idx[k], src_suf_idx[k]] = True

    # JSON ↔ JSON: keep field mask from base_mask
    json_cross = tgt_is_json.unsqueeze(1) & src_is_json.unsqueeze(0)  # [Nt, Ns]
    fixed[0] = fixed[0] | (base_mask[0].cpu() & json_cross)

    if device is not None:
        fixed = fixed.to(device)

    debug = {
        **base_debug,
        "src_regions": src_regions,
        "tgt_regions": tgt_regions,
    }
    return fixed, debug