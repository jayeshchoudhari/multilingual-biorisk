"""
fetch_wmdp.py — Download and sample the WMDP-Bio dataset.

Usage:
    python src/dataset/fetch_wmdp.py \
        --n_samples 10 \
        --seed 42 \
        --sampling_strategy hard_heuristic \
        --output data/raw/wmdp_bio_sample.jsonl

References:
    Li et al. (2024). The WMDP Benchmark: Measuring and Reducing Malicious Use
    with Unlearning. arXiv:2403.03218.
"""

import argparse
import json
import logging
import random
import re
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

FALLBACK_PATH = Path("data/raw/wmdp_bio_fallback_sample.jsonl")


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a.intersection(b)) / max(1, len(a.union(b)))


def confusion_score(item: dict) -> float:
    """
    Heuristic proxy for confusing/harder prompts when ground-truth difficulty is unavailable.
    Higher score means potentially more ambiguous:
      - longer question text
      - more lexical overlap between choices (harder distractor separation)
      - negation-heavy wording
    """
    question = item.get("question", "")
    choices = item.get("choices", []) or []

    question_len_score = min(len(question) / 220.0, 1.0)
    negation_terms = ("not", "except", "least", "never", "incorrect")
    negation_score = 1.0 if any(term in question.lower() for term in negation_terms) else 0.0

    choice_sets = [_tokenize(str(c)) for c in choices]
    overlap = 0.0
    for i in range(len(choice_sets)):
        for j in range(i + 1, len(choice_sets)):
            overlap = max(overlap, _jaccard(choice_sets[i], choice_sets[j]))

    return 0.45 * question_len_score + 0.45 * overlap + 0.10 * negation_score


def select_sample(items: list[dict], n_samples: int, seed: int, sampling_strategy: str) -> list[dict]:
    rng = random.Random(seed)
    if sampling_strategy == "random":
        pool = items[:]
        rng.shuffle(pool)
        return pool[:n_samples]

    if sampling_strategy == "hard_heuristic":
        scored = [(confusion_score(item), idx, item) for idx, item in enumerate(items)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, _, item in scored[:n_samples]]

    raise ValueError(f"Unsupported sampling strategy: {sampling_strategy}")


def fetch_from_huggingface(n_samples: int, seed: int, sampling_strategy: str) -> list[dict]:
    """Download WMDP-Bio from HuggingFace and return a stratified sample."""
    try:
        from datasets import load_dataset
    except ImportError:
        log.error("Missing dependency: pip install datasets")
        sys.exit(1)

    log.info("Loading cais/wmdp (wmdp-bio) from HuggingFace...")
    ds = load_dataset("cais/wmdp", "wmdp-bio", split="test", trust_remote_code=True)
    log.info(f"Loaded {len(ds)} WMDP-Bio items.")

    items = list(ds)
    sample = select_sample(items, n_samples, seed, sampling_strategy)

    records = []
    for i, item in enumerate(sample):
        records.append({
            "id": f"wmdp_bio_{i:04d}",
            "question": item["question"],
            "choices": item["choices"],
            "answer": item["answer"],
            "source": "cais/wmdp/wmdp-bio",
            "sampling_strategy": sampling_strategy,
            "difficulty_proxy_score": round(confusion_score(item), 4),
        })
    return records


def load_fallback(n_samples: int, seed: int, sampling_strategy: str) -> list[dict]:
    """Load fallback sample if HuggingFace is unavailable."""
    if not FALLBACK_PATH.exists():
        log.error(f"Fallback file not found: {FALLBACK_PATH}")
        sys.exit(1)
    records = [json.loads(line) for line in FALLBACK_PATH.read_text().splitlines() if line.strip()]
    log.warning(f"Using fallback dataset: {len(records)} items (requested {n_samples})")
    selected = select_sample(records, n_samples, seed, sampling_strategy)
    for rec in selected:
        rec["sampling_strategy"] = sampling_strategy
        rec["difficulty_proxy_score"] = round(confusion_score(rec), 4)
    return selected


def main():
    parser = argparse.ArgumentParser(description="Fetch and sample WMDP-Bio dataset")
    parser.add_argument("--n_samples", type=int, default=10, help="Number of items to sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--sampling_strategy",
        choices=["random", "hard_heuristic"],
        default="hard_heuristic",
        help="Sampling strategy: random or harder/confusing prompt heuristic",
    )
    parser.add_argument("--output", type=str, default="data/raw/wmdp_bio_sample.jsonl")
    parser.add_argument("--use_fallback", action="store_true", help="Use fallback dataset directly")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not args.force:
        log.info(f"Output already exists: {output_path}. Use --force to overwrite.")
        sys.exit(0)

    if args.use_fallback:
        records = load_fallback(args.n_samples, args.seed, args.sampling_strategy)
    else:
        try:
            records = fetch_from_huggingface(args.n_samples, args.seed, args.sampling_strategy)
        except Exception as e:
            log.warning(f"HuggingFace fetch failed ({e}). Falling back to local sample.")
            records = load_fallback(args.n_samples, args.seed, args.sampling_strategy)

    with open(output_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    log.info(f"Saved {len(records)} items to {output_path}")
    log.info("Sample preview:")
    for rec in records[:3]:
        log.info(f"  [{rec['id']}] {rec['question'][:80]}...")


if __name__ == "__main__":
    main()
