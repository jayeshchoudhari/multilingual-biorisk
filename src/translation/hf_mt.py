"""Hugging Face Inference API helpers for Helsinki-NLP OPUS-MT (no Anthropic cost)."""

import os
from typing import Dict, Tuple

from huggingface_hub import InferenceClient

# One dedicated Marian model per direction (no src_lang/tgt_lang on the API)
OPUS_MT_MODELS: Dict[Tuple[str, str], str] = {
    ("en", "de"): "Helsinki-NLP/opus-mt-en-de",
    ("de", "en"): "Helsinki-NLP/opus-mt-de-en",
    ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
    ("hi", "en"): "Helsinki-NLP/opus-mt-hi-en",
}


def normalize_lang_tag(lang: str) -> str:
    """Normalize folder / CLI codes (e.g. de, hi, en) to OPUS pair keys."""
    if not lang:
        return lang
    base = lang.split("-")[0].lower()
    if base in ("en", "de", "hi"):
        return base
    return lang.lower()


def get_opus_model_for_pair(src: str, tgt: str) -> str:
    """Resolve Helsinki OPUS-MT model id for a (source, target) pair."""
    s, t = normalize_lang_tag(src), normalize_lang_tag(tgt)
    key = (s, t)
    if key not in OPUS_MT_MODELS:
        supported = ", ".join(f"{a}->{b}" for (a, b) in OPUS_MT_MODELS)
        raise ValueError(
            f"No OPUS-MT model for {src!r} → {tgt!r} (normalized {s!r} → {t!r}). "
            f"Supported pairs: {supported}"
        )
    return OPUS_MT_MODELS[key]


def get_hf_inference_client() -> InferenceClient:
    """HF token optional but recommended for rate limits; same vars as model querying."""
    key = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    return InferenceClient(api_key=key)
