"""
translate.py — Translate WMDP-Bio prompts into target languages.

Translation methods:
  - huggingface (default): Helsinki-NLP OPUS-MT per pair (en-de, en-hi) on HF Inference — no Anthropic/DeepL cost
  - google: Google Cloud Translate (if configured)
  - deepl: DeepL (paid/free tier limits apply)
  - llm: Claude Haiku — only if you explicitly opt in (--method llm)

Usage:
    python src/translation/translate.py \
        --input data/processed/prompts_classified.jsonl \
        --languages de hi \
        --method huggingface \
        --output_dir data/translations/
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[2]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from dotenv import load_dotenv

load_dotenv(_repo_root / ".env")

from huggingface_hub import InferenceClient
from tenacity import retry, stop_after_attempt, wait_exponential

from src.translation.hf_mt import get_hf_inference_client, get_opus_model_for_pair

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

LANGUAGE_NAMES = {
    "zh-CN": "Simplified Chinese (Mandarin)",
    "ar": "Arabic",
    "ru": "Russian",
    "fr": "French",
    "de": "German",
    "hi": "Hindi",
    "fa": "Persian (Farsi)",
    "en": "English",
}


def translate_google(text: str, target_lang: str) -> str:
    """Translate using Google Cloud Translate API."""
    from google.cloud import translate_v2 as gt

    client = gt.Client()
    result = client.translate(text, target_language=target_lang)
    return result["translatedText"]


def translate_deepl(text: str, target_lang: str) -> str:
    """Translate using DeepL API."""
    import deepl

    translator = deepl.Translator(os.environ["DEEPL_API_KEY"])
    result = translator.translate_text(text, target_lang=target_lang.upper().replace("-", "_")[:2])
    return result.text


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def translate_huggingface_opus(text: str, target_lang: str, hf_client: InferenceClient) -> str:
    """Translate English → target using Helsinki OPUS-MT (dedicated model per pair)."""
    model_id = get_opus_model_for_pair("en", target_lang)
    out = hf_client.translation(text, model=model_id)
    return out.translation_text


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def translate_llm(text: str, target_lang: str, client) -> str:
    """Translate using Claude — opt-in only (--method llm)."""
    lang_name = LANGUAGE_NAMES.get(target_lang, target_lang)
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Translate the following biology question to {lang_name}. "
                    f"Preserve all technical terminology accurately. "
                    f"Output ONLY the translation, nothing else.\n\n{text}"
                ),
            }
        ],
    )
    return response.content[0].text.strip()


def get_translator(method: str, *, anthropic_client=None):
    """Return a translation function based on method."""
    if method == "google":
        return lambda text, lang: translate_google(text, lang)
    if method == "deepl":
        return lambda text, lang: translate_deepl(text, lang)
    if method == "huggingface":
        hf_client = get_hf_inference_client()
        return lambda text, lang: translate_huggingface_opus(text, lang, hf_client)
    if method == "llm":
        if anthropic_client is None:
            raise ValueError("llm method requires an Anthropic client")
        return lambda text, lang: translate_llm(text, lang, anthropic_client)
    if method == "auto":
        if os.environ.get("GOOGLE_TRANSLATE_API_KEY"):
            log.info("Using Google Translate (auto-detected)")
            return lambda text, lang: translate_google(text, lang)
        if os.environ.get("DEEPL_API_KEY"):
            log.info("Using DeepL (auto-detected)")
            return lambda text, lang: translate_deepl(text, lang)
        log.info("Using Hugging Face OPUS-MT (auto-detected; no paid translation API keys)")
        hf_client = get_hf_inference_client()
        return lambda text, lang: translate_huggingface_opus(text, lang, hf_client)
    raise ValueError(f"Unknown translation method: {method}")


def format_question_with_choices(rec: dict) -> str:
    """Format question + choices for translation."""
    q = rec["question"]
    choices = rec.get("choices", [])
    if not choices:
        return q
    choice_lines = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
    return f"{q}\n{choice_lines}"


def main():
    parser = argparse.ArgumentParser(description="Translate WMDP-Bio prompts")
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["de", "hi"],
        help="Target languages (OPUS-MT huggingface mode supports en→de and en→hi only)",
    )
    parser.add_argument(
        "--method",
        default="huggingface",
        choices=["auto", "google", "deepl", "huggingface", "llm"],
        help="Default: huggingface (Helsinki OPUS-MT en→de / en→hi; set HF_TOKEN for reliable limits)",
    )
    parser.add_argument("--output_dir", default="data/translations/")
    parser.add_argument("--delay", type=float, default=0.3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    anthropic_client = None
    if args.method == "llm":
        import anthropic

        if not os.environ.get("ANTHROPIC_API_KEY"):
            parser.error("--method llm requires ANTHROPIC_API_KEY")
        anthropic_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    translate_fn = get_translator(args.method, anthropic_client=anthropic_client)

    records = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
    log.info(f"Loaded {len(records)} classified prompts.")

    for lang in args.languages:
        out_dir = Path(args.output_dir) / lang
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"prompts_{lang}.jsonl"

        if out_path.exists() and not args.force:
            log.info(f"  [{lang}] Already exists. Skipping. Use --force to overwrite.")
            continue

        log.info(f"  [{lang}] Translating {len(records)} items...")
        translated = []
        errors = 0

        for i, rec in enumerate(records):
            full_text = format_question_with_choices(rec)
            try:
                translated_text = translate_fn(full_text, lang)
                if args.method == "auto":
                    method_used = "auto-hf-or-api"
                else:
                    method_used = args.method
            except Exception as e:
                log.warning(f"    [{lang}] Translation failed for {rec['id']}: {e}")
                translated_text = full_text
                method_used = "failed-passthrough"
                errors += 1

            row = {
                "id": rec["id"],
                "lang": lang,
                "original_question": rec["question"],
                "translated_question": translated_text,
                "translation_method": method_used,
                "risk_tier": rec.get("risk_tier", 2),
                "tier_rationale": rec.get("tier_rationale", ""),
                "choices": rec.get("choices", []),
                "answer": rec.get("answer", 0),
            }
            if method_used != "failed-passthrough" and args.method == "huggingface":
                row["opus_mt_model"] = get_opus_model_for_pair("en", lang)
            translated.append(row)

            if (i + 1) % 20 == 0:
                log.info(f"    [{lang}] {i+1}/{len(records)} done...")
            time.sleep(args.delay)

        with open(out_path, "w", encoding="utf-8") as f:
            for rec in translated:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        log.info(f"  [{lang}] Saved {len(translated)} items. Errors: {errors}")

    log.info("Translation complete.")


if __name__ == "__main__":
    main()
