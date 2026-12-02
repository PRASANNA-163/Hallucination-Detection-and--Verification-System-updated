"""Sentence embeddings (MiniLM) for meaning-based ranking. Optional: if it cannot load, keyword ranking is used."""
import logging, os

import numpy as np

MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
log = logging.getLogger("embed")
_tok = _mod = None
_cache = {}
error = None


def load():
    global _tok, _mod, error
    if _mod is not None:
        return
    try:
        from transformers import AutoModel, AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(MODEL)
        _mod = AutoModel.from_pretrained(MODEL).eval()
        error = None
    except Exception as e:
        error = str(e)
        log.warning("embedding model unavailable, using keyword ranking: %s", e)


def ready():
    return _mod is not None


def _encode(texts):
    import torch
    out = []
    for i in range(0, len(texts), 64):
        x = _tok(texts[i:i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            h = _mod(**x).last_hidden_state
        m = x["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)          # mean pooling, as in all-MiniLM-L6-v2
        out.append(torch.nn.functional.normalize(e, dim=1).numpy())
    return np.vstack(out)


def embed(texts):
    """Unit-length vectors, one per text (cached, so each sentence is encoded once)."""
    missing = [t for t in dict.fromkeys(texts) if t not in _cache]
    if missing:
        if len(_cache) > 20000:
            _cache.clear()
        for t, v in zip(missing, _encode(missing)):
            _cache[t] = v
    return np.vstack([_cache[t] for t in texts])
