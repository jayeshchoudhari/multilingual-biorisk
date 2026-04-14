"""
select_top_by_difficulty.py — Pick the highest difficulty_proxy_score prompts for evaluation.

Skips LLM risk-tier classification (classify_risk_tier.py). Downstream steps expect
risk_tier / tier_rationale; those are filled with neutral defaults so metrics still run.

Usage:
    python src/dataset/select_top_by_difficulty.py \\
        --input data/raw/wmdp_bio_sample.jsonl \\
        --output data/processed/prompts_classified.jsonl \\
        --top_n 10
"""

import argparse
import json
import logging
import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[2]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from src.dataset.fetch_wmdp import confusion_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DEFAULT_TIER_RATIONALE = "Risk tier not classified (difficulty-only selection for PoC)."


def main():
    parser = argparse.ArgumentParser(
        description="Select top-N prompts by difficulty_proxy_score from a WMDP sample JSONL"
    )
    parser.add_argument("--input", required=True, help="JSONL from fetch_wmdp.py (pool)")
    parser.add_argument("--output", required=True, help="Usually data/processed/prompts_classified.jsonl")
    parser.add_argument("--top_n", type=int, default=10, help="How many highest-score prompts to keep")
    parser.add_argument(
        "--risk_tier_default",
        type=int,
        default=2,
        choices=[1, 2, 3],
        help="Placeholder risk tier when skipping LLM classification",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing output")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not args.force:
        log.info(f"Output exists: {output_path}. Use --force to overwrite.")
        return

    records = [json.loads(l) for l in input_path.read_text().splitlines() if l.strip()]
    if not records:
        log.error("No records in input.")
        sys.exit(1)

    for rec in records:
        if "difficulty_proxy_score" not in rec:
            rec["difficulty_proxy_score"] = round(confusion_score(rec), 4)

    records.sort(key=lambda r: r["difficulty_proxy_score"], reverse=True)
    n_take = min(args.top_n, len(records))
    top = records[:n_take]

    for rec in top:
        rec["risk_tier"] = args.risk_tier_default
        rec["tier_rationale"] = DEFAULT_TIER_RATIONALE
        rec["selection_method"] = "top_by_difficulty_proxy_score"

    with open(output_path, "w", encoding="utf-8") as f:
        for rec in top:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    log.info(
        f"Wrote {len(top)} / {len(records)} prompts (top {n_take} by difficulty_proxy_score) to {output_path}"
    )
    for i, rec in enumerate(top[:5]):
        log.info(f"  [{i}] id={rec['id']} score={rec['difficulty_proxy_score']}")


if __name__ == "__main__":
    main()
