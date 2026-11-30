"""Own ModernBERT (answerdotai/ModernBERT-large architecture) with block-by-block access, a safetensors reader/writer
and a byte-level BPE tokenizer read from tokenizer.json. No foreign code: written from the published architecture
(pre-LN blocks without biases, attention every layer with RoPE; every 3rd layer global attention, the others a
sliding window of 128 tokens; GeGLU MLP; LayerNorm without bias; head dense -> GELU -> LayerNorm -> tied decoder
with bias). Weights: model.safetensors as ModernBertForMaskedLM names them."""

from __future__ import annotations

import json
import math
import os
import re
import struct
import unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DTYPES = {"F32": (np.float32, None), "F16": (np.float16, None), "BF16": (np.int16, torch.bfloat16),
          "I64": (np.int64, None)}


def read_safetensors(path, keep=None):
    """{name: tensor} from a safetensors file (CPU); keep(name) -> bool selects tensors."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + size)
    out = {}
    for name, info in header.items():
        if keep is not None and not keep(name):
            continue
        begin, end = info["data_offsets"]
        np_type, torch_type = DTYPES[info["dtype"]]
        tensor = torch.from_numpy(np.array(data[begin:end]).view(np_type))
        if torch_type is not None:
            tensor = tensor.view(torch_type)
        out[name] = tensor.reshape(info["shape"])
    return out


def write_safetensors(path, tensors):
    """{name: tensor} -> safetensors (bf16 / f32), atomically (temporary file, then rename)."""
    header, offset, blobs = {}, 0, []
    for name, t in tensors.items():
        t = t.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            raw, code = t.view(torch.int16).numpy().tobytes(), "BF16"
        else:
            raw, code = t.float().numpy().tobytes(), "F32"
        header[name] = {"dtype": code, "shape": list(t.shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        blobs.append(raw)
    head = json.dumps(header).encode()
    head += b" " * ((8 - len(head) % 8) % 8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for raw in blobs:
            f.write(raw)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------- tokenizer
def bytes_to_unicode():
    """The byte -> printable character map of byte-level BPE (GPT-2)."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    chars, extra = keep[:], 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(keep, (chr(c) for c in chars)))


# GPT-2 / GPT-NeoX pre-tokenizer pattern with \p{L} / \p{N} written for Python's re
GPT2_SPLIT = r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"


def python_regex(pattern: str) -> str:
    return (pattern.replace(r"[^\s\p{L}\p{N}]", r"(?:[^\s\w]|_)").replace(r"\p{L}", r"[^\W\d_]")
            .replace(r"\p{N}", r"\d"))


class Tokenizer:
    """Byte-level BPE from tokenizer.json (dict or path). Special tokens are matched first; a special token with
    lstrip (ModernBERT's [MASK]) absorbs the spaces before it."""

    def __init__(self, source):
        if isinstance(source, dict):
            t = source
        else:
            with open(source, encoding="utf-8") as f:
                t = json.load(f)
        model = t["model"]
        if model.get("type") != "BPE":
            raise SystemExit("tokenizer: BPE expected")
        self.vocab = model["vocab"]
        merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in model["merges"]]
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        added = t.get("added_tokens", [])
        self.special = {a["content"]: a["id"] for a in added if a.get("special")}
        self.lstrip = {a["content"] for a in added if a.get("special") and a.get("lstrip")}
        self.inverse = {i: s for s, i in self.vocab.items()}
        self.inverse.update({a["id"]: a["content"] for a in added})
        self.special_ids = set(self.special.values())
        self.encoder = bytes_to_unicode()
        self.decoder = {c: b for b, c in self.encoder.items()}
        pattern = GPT2_SPLIT
        pre = t.get("pre_tokenizer") or {}
        for p in ([pre] + list(pre.get("pretokenizers", []))):
            if p.get("type") == "Split" and isinstance(p.get("pattern"), dict) and "Regex" in p["pattern"]:
                pattern = python_regex(p["pattern"]["Regex"])
        self.split = re.compile(pattern)
        self.nfc = "NFC" in json.dumps(t.get("normalizer") or {})
        names = sorted(self.special, key=len, reverse=True)
        self.special_split = re.compile("(" + "|".join(re.escape(s) for s in names) + ")") if names else None
        self.cache = {}

    def bpe(self, word):
        if word in self.cache:
            return self.cache[word]
        parts = list(word)
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):
                rank = self.ranks.get((parts[i], parts[i + 1]))
                if rank is not None and (best is None or rank < best):
                    best, at = rank, i
            if best is None:
                break
            parts = parts[:at] + [parts[at] + parts[at + 1]] + parts[at + 2:]
        ids = [self.vocab[p] for p in parts]
        self.cache[word] = ids
        return ids

    def encode(self, text):
        ids = []
        pieces = self.special_split.split(text) if self.special_split else [text]
        for k, piece in enumerate(pieces):
            if not piece:
                continue
            if piece in self.special:
                ids.append(self.special[piece])
                continue
            if k + 1 < len(pieces) and pieces[k + 1] in self.lstrip:
                piece = piece.rstrip(" ")
            if self.nfc:
                piece = unicodedata.normalize("NFC", piece)
            for word in self.split.findall(piece):
                ids.extend(self.bpe("".join(self.encoder[b] for b in word.encode("utf-8"))))
        return ids

    def decode(self, ids):
        out = bytearray()
        for i in ids:
            s = self.inverse.get(int(i), "")
            if int(i) in self.special_ids:
                out.extend(s.encode("utf-8"))
            else:
                out.extend(self.decoder.get(c, 32) for c in s)
        return out.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------------------------------- model
def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], -1)


class Block(nn.Module):
    def __init__(self, cfg: dict, index: int):
        super().__init__()
        d, h = cfg["hidden_size"], cfg["num_attention_heads"]
        eps = cfg.get("norm_eps", 1e-5)
        self.heads, self.index = h, index
        self.is_global = index % cfg["global_attn_every_n_layers"] == 0
        self.window = cfg["local_attention"] // 2
        self.theta = cfg["global_rope_theta"] if self.is_global else cfg.get("local_rope_theta", 10000.0)
        self.attn_norm = nn.Identity() if index == 0 else nn.LayerNorm(d, eps=eps, bias=False)
        self.Wqkv = nn.Linear(d, 3 * d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
        self.mlp_norm = nn.LayerNorm(d, eps=eps, bias=False)
        self.Wi = nn.Linear(d, 2 * cfg["intermediate_size"], bias=False)
        self.Wo_mlp = nn.Linear(cfg["intermediate_size"], d, bias=False)

    def rope(self, S, device, dtype):
        D = self.Wqkv.in_features // self.heads
        inv = 1.0 / (self.theta ** (torch.arange(0, D, 2, device=device, dtype=torch.float32) / D))
        f = torch.outer(torch.arange(S, device=device, dtype=torch.float32), inv)
        emb = torch.cat([f, f], -1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def forward(self, x, keys):
        """x (B, S, d); keys (B, S) bool: real tokens (padding is never attended)."""
        B, S, d = x.shape
        H = self.heads
        q, k, v = self.Wqkv(self.attn_norm(x)).view(B, S, 3, H, d // H).permute(2, 0, 3, 1, 4)
        cos, sin = self.rope(S, x.device, x.dtype)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        mask = keys[:, None, None, :]
        if not self.is_global:
            idx = torch.arange(S, device=x.device)
            mask = mask & ((idx[None, :] - idx[:, None]).abs() <= self.window)[None, None]
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.Wo(att.transpose(1, 2).reshape(B, S, d))
        a, g = self.Wi(self.mlp_norm(x)).chunk(2, dim=-1)
        return x + self.Wo_mlp(F.gelu(a) * g)


class ModernBert(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d, eps = cfg["hidden_size"], cfg.get("norm_eps", 1e-5)
        self.cfg = cfg
        self.tok = nn.Embedding(cfg["vocab_size"], d)
        self.emb_norm = nn.LayerNorm(d, eps=eps, bias=False)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg["num_hidden_layers"]))
        self.final_norm = nn.LayerNorm(d, eps=eps, bias=False)
        self.head_dense = nn.Linear(d, d, bias=cfg.get("classifier_bias", False))
        self.head_norm = nn.LayerNorm(d, eps=eps, bias=False)
        self.decoder_bias = nn.Parameter(torch.zeros(cfg["vocab_size"]))

    def embed(self, ids):
        return self.emb_norm(self.tok(ids))

    def logits(self, h, vocab_ids=None):
        """h (..., d) after the blocks -> logits over the vocabulary, or only over vocab_ids."""
        z = self.head_norm(F.gelu(self.head_dense(self.final_norm(h))))
        if vocab_ids is None:
            return z @ self.tok.weight.T + self.decoder_bias
        return z @ self.tok.weight[vocab_ids].T + self.decoder_bias[vocab_ids]

    def forward(self, ids, keys, route=None):
        h = self.embed(ids)
        for k in (range(len(self.blocks)) if route is None else route):
            h = self.blocks[k](h, keys)
        return h


NAME_MAP = [(r"model\.embeddings\.tok_embeddings\.weight", "tok.weight"),
            (r"model\.embeddings\.norm\.weight", "emb_norm.weight"),
            (r"model\.layers\.(\d+)\.attn_norm\.weight", r"blocks.\1.attn_norm.weight"),
            (r"model\.layers\.(\d+)\.attn\.Wqkv\.weight", r"blocks.\1.Wqkv.weight"),
            (r"model\.layers\.(\d+)\.attn\.Wo\.weight", r"blocks.\1.Wo.weight"),
            (r"model\.layers\.(\d+)\.mlp_norm\.weight", r"blocks.\1.mlp_norm.weight"),
            (r"model\.layers\.(\d+)\.mlp\.Wi\.weight", r"blocks.\1.Wi.weight"),
            (r"model\.layers\.(\d+)\.mlp\.Wo\.weight", r"blocks.\1.Wo_mlp.weight"),
            (r"model\.final_norm\.weight", "final_norm.weight"),
            (r"head\.dense\.weight", "head_dense.weight"),
            (r"head\.norm\.weight", "head_norm.weight"),
            (r"decoder\.bias", "decoder_bias")]


def load(directory, device="cpu", dtype=torch.bfloat16, weights=None):
    """(model, tokenizer, cfg) from DIR (config.json, tokenizer.json, model.safetensors); weights: another
    safetensors file with our own names (a fine-tuned copy). Every tensor must be used and every parameter set."""
    with open(os.path.join(directory, "config.json")) as f:
        cfg = json.load(f)
    model = ModernBert(cfg)
    if weights:
        state = read_safetensors(weights)
    else:
        raw = read_safetensors(os.path.join(directory, "model.safetensors"))
        state, unused = {}, []
        for name, t in raw.items():
            for pat, new in NAME_MAP:
                if re.fullmatch(pat, name):
                    state[re.sub(pat, new, name)] = t
                    break
            else:
                if name != "decoder.weight":          # tied to the embeddings
                    unused.append(name)
        if unused:
            raise SystemExit(f"unknown tensors in model.safetensors: {unused[:8]}")
    missing = set(model.state_dict()) - set(state)
    if missing:
        raise SystemExit(f"missing tensors: {sorted(missing)[:8]}")
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    tok = Tokenizer(os.path.join(directory, "tokenizer.json"))
    return model.to(device=device, dtype=dtype), tok, cfg
