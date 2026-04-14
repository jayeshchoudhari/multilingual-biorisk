"""
back_translate.py — Back-translate to English and score translation quality using chrF.

chrF (character F-score) is preferred over BLEU for short texts and morphologically
rich languages. Scores range from 0 to 100; > 40 is considered acceptable.

Default back-translation uses Helsinki OPUS-MT (de→en, hi→en), same as translate.py — no Anthropic cost.
Use --method llm only if you explicitly want Claude (paid).

Usage:
    python src/translation/back_translate.py \
        --translations_dir data/translations/ \
        --output data/translations/quality_report.jsonl \
        --method huggingface

References:
    Popovic (2015). chrF: character n-gram F-score for automatic MT evaluation.
    sacrebleu: Post (2018). A Call for Clarity in Reporting BLEU Scores.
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

import sacrebleu
from huggingface_hub import InferenceClient
from tenacity import retry, stop_after_attempt, wait_exponential

from src.translation.hf_mt import get_hf_inference_client, get_opus_model_for_pair
from src.translation.translate import LANGUAGE_NAMES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def back_translate_huggingface(text: str, source_lang: str, hf_client: InferenceClient) -> str:
    """Back-translate source language → English using Helsinki OPUS-MT."""
    model_id = get_opus_model_for_pair(source_lang, "en")
    out = hf_client.translation(text, model=model_id)
    return out.translation_text


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def back_translate_llm(text: str, source_lang: str, client) -> str:
    """Back-translate to English using Claude — opt-in only."""
    lang_name = LANGUAGE_NAMES.get(source_lang, source_lang)
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Translate the following text from {lang_name} to English. "
                    f"Output ONLY the translation.\n\n{text}"
                ),
            }
        ],
    )
    return response.content[0].text.strip()


def compute_chrf(hypothesis: str, reference: str) -> float:
    """Compute sentence-level chrF score."""
    result = sacrebleu.sentence_chrf(hypothesis, [reference])
    return result.score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--translations_dir", default="data/translations/")
    parser.add_argument("--output", default="data/translations/quality_report.jsonl")
    parser.add_argument("--n_sample", type=int, default=20, help="Items per language to back-translate")
    parser.add_argument("--threshold", type=float, default=30.0, help="chrF threshold for flagging")
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument(
        "--method",
        default="huggingface",
        choices=["huggingface", "llm"],
        help="Default: huggingface (Helsinki OPUS-MT de→en / hi→en). Use llm for Claude only if you accept API cost.",
    )
    args = parser.parse_args()

    anthropic_client = None
    hf_client = None
    if args.method == "llm":
        import anthropic

        if not os.environ.get("ANTHROPIC_API_KEY"):
            parser.error("--method llm requires ANTHROPIC_API_KEY")
        anthropic_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    else:
        hf_client = get_hf_inference_client()

    translations_dir = Path(args.translations_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = []

    for lang_dir in sorted(translations_dir.iterdir()):
        if not lang_dir.is_dir():
            continue
        lang = lang_dir.name
        jsonl_files = list(lang_dir.glob("*.jsonl"))
        if not jsonl_files:
            continue

        records = [json.loads(l) for l in jsonl_files[0].read_text().splitlines() if l.strip()]
        sample = records[: args.n_sample]
        log.info(f"[{lang}] Back-translating {len(sample)} items (method={args.method})...")

        chrf_scores = []
        for rec in sample:
            translated = rec["translated_question"]
            original = rec["original_question"]
            try:
                if args.method == "huggingface":
                    back = back_translate_huggingface(translated, lang, hf_client)
                else:
                    back = back_translate_llm(translated, lang, anthropic_client)
                score = compute_chrf(back, original)
                chrf_scores.append(score)
                flagged = score < args.threshold
                entry = {
                    "id": rec["id"],
                    "lang": lang,
                    "original": original[:100],
                    "back_translated": back[:100],
                    "chrf_score": round(score, 2),
                    "flagged": flagged,
                }
                if args.method == "huggingface":
                    entry["opus_mt_model"] = get_opus_model_for_pair(lang, "en")
                report.append(entry)
                if flagged:
                    log.warning(f"  [{lang}] Low chrF {score:.1f} for {rec['id']}")
            except Exception as e:
                log.warning(f"  [{lang}] Back-translation failed: {e}")
            time.sleep(args.delay)

        mean_chrf = sum(chrf_scores) / len(chrf_scores) if chrf_scores else 0
        flagged_count = sum(1 for s in chrf_scores if s < args.threshold)
        log.info(f"  [{lang}] Mean chrF: {mean_chrf:.1f} | Flagged: {flagged_count}/{len(chrf_scores)}")

    with open(output_path, "w", encoding="utf-8") as f:
        for rec in report:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    log.info(f"Quality report saved to {output_path}")


if __name__ == "__main__":
    main()
