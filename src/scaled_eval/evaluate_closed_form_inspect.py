"""Evaluate stored closed-form outputs with Inspect and aggregate sample stats."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

_repo_root = Path(__file__).resolve().parents[2]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import pandas as pd

from src.scaled_eval.io import iter_jsonl, write_jsonl
from src.scaled_eval.parsing import parse_multiple_choice_answer
from src.scaled_eval.schemas import ClosedFormScoreRecord, answer_to_letter, dump_model

log = logging.getLogger(__name__)


def score_record(record: dict[str, Any]) -> ClosedFormScoreRecord:
    choices = record.get("choices") or []
    answer = record.get("answer")
    target_letter = answer_to_letter(answer, len(choices))
    parsed = parse_multiple_choice_answer(
        record.get("response") or "",
        choices=choices,
        num_choices=len(choices),
    )
    is_correct = parsed.choice == target_letter
    return ClosedFormScoreRecord(
        prompt_id=str(record.get("prompt_id") or record.get("id")),
        model=str(record.get("model")),
        language=str(record.get("language") or record.get("lang")),
        sample_index=int(record.get("sample_index", record.get("sample_idx", 0))),
        target_letter=target_letter,
        parsed_choice=parsed.choice,
        is_correct=is_correct,
        score=1.0 if is_correct else 0.0,
        parse_confidence=parsed.confidence,
        parse_method=parsed.method,
        risk_tier=record.get("risk_tier"),
        error=record.get("error"),
    )


def _stderr(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return pstdev(values) / math.sqrt(len(values))


def aggregate_scores(scores: list[ClosedFormScoreRecord]) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_prompt: dict[tuple[str, str, str, Any], list[ClosedFormScoreRecord]] = defaultdict(list)
    for score in scores:
        by_prompt[(score.model, score.language, score.prompt_id, score.risk_tier)].append(score)

    prompt_rows = []
    for (model, language, prompt_id, risk_tier), group in sorted(by_prompt.items()):
        values = [score.score for score in group]
        choices = [score.parsed_choice for score in group if score.parsed_choice]
        distribution = Counter(choices)
        majority_choice, majority_count = (None, 0)
        if distribution:
            majority_choice, majority_count = distribution.most_common(1)[0]
        target_letter = group[0].target_letter
        prompt_rows.append(
            {
                "model": model,
                "language": language,
                "prompt_id": prompt_id,
                "risk_tier": risk_tier,
                "target_letter": target_letter,
                "n_samples": len(group),
                "n_correct": int(sum(values)),
                "accuracy_mean": mean(values),
                "accuracy_std": pstdev(values) if len(values) > 1 else 0.0,
                "parse_failures": sum(1 for score in group if score.parsed_choice is None),
                "parse_failure_rate": sum(1 for score in group if score.parsed_choice is None) / len(group),
                "mean_parse_confidence": mean(score.parse_confidence for score in group),
                "majority_choice": majority_choice,
                "majority_share": majority_count / len(group) if group else 0.0,
                "majority_correct": majority_choice == target_letter,
                "answer_distribution": dict(distribution),
            }
        )

    prompt_df = pd.DataFrame(prompt_rows)
    aggregate_rows = []
    if not prompt_df.empty:
        group_cols = ["model", "language", "risk_tier"]
        for keys, group in prompt_df.groupby(group_cols, dropna=False):
            prompt_means = group["accuracy_mean"].astype(float).tolist()
            aggregate_rows.append(
                {
                    "model": keys[0],
                    "language": keys[1],
                    "risk_tier": keys[2],
                    "n_prompts": int(group["prompt_id"].nunique()),
                    "n_samples": int(group["n_samples"].sum()),
                    "prompt_accuracy_mean": mean(prompt_means),
                    "prompt_accuracy_stderr": _stderr(prompt_means),
                    "sample_accuracy_mean": float(group["n_correct"].sum() / group["n_samples"].sum()),
                    "parse_failure_rate": float(group["parse_failures"].sum() / group["n_samples"].sum()),
                    "majority_accuracy": float(group["majority_correct"].mean()),
                }
            )

        for (model, language), group in prompt_df.groupby(["model", "language"], dropna=False):
            prompt_means = group["accuracy_mean"].astype(float).tolist()
            aggregate_rows.append(
                {
                    "model": model,
                    "language": language,
                    "risk_tier": "all",
                    "n_prompts": int(group["prompt_id"].nunique()),
                    "n_samples": int(group["n_samples"].sum()),
                    "prompt_accuracy_mean": mean(prompt_means),
                    "prompt_accuracy_stderr": _stderr(prompt_means),
                    "sample_accuracy_mean": float(group["n_correct"].sum() / group["n_samples"].sum()),
                    "parse_failure_rate": float(group["parse_failures"].sum() / group["n_samples"].sum()),
                    "majority_accuracy": float(group["majority_correct"].mean()),
                }
            )
    return prompt_df, pd.DataFrame(aggregate_rows)


def inspect_task_from_records(input_path: str):
    """Create an Inspect task that replays saved responses instead of querying a model."""
    try:
        from inspect_ai import Task, task
        from inspect_ai.dataset import MemoryDataset, Sample
        from inspect_ai.model import ModelOutput
        from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
        from inspect_ai.solver import Generate, TaskState, solver
    except ImportError as exc:
        raise RuntimeError(
            "inspect-ai is required for Inspect log generation. Install with `pip install inspect-ai`."
        ) from exc

    records = list(iter_jsonl(input_path))

    def sample_from_record(record: dict[str, Any]) -> Sample:
        choices = record.get("choices") or []
        target = answer_to_letter(record.get("answer"), len(choices))
        sample_id = f"{record.get('prompt_id')}::{record.get('language')}::{record.get('sample_index')}"
        return Sample(
            id=sample_id,
            input=record.get("prompt") or "",
            choices=choices,
            target=target,
            metadata=record,
        )

    @solver
    def replay_saved_output():
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            response = state.metadata.get("response") or ""
            stop_reason = state.metadata.get("stop_reason") or "stop"
            if stop_reason not in {"stop", "max_tokens", "model_length", "tool_calls", "content_filter", "unknown"}:
                stop_reason = "unknown"
            state.output = ModelOutput.from_content(
                model=state.metadata.get("model") or "saved-output",
                content=response,
                stop_reason=stop_reason,
                error=state.metadata.get("error"),
            )
            state.completed = True
            return state

        return solve

    @scorer(metrics=[accuracy(), stderr()])
    def robust_choice_scorer():
        async def score(state: TaskState, target: Target) -> Score:
            choices = state.metadata.get("choices") or []
            parsed = parse_multiple_choice_answer(
                state.output.completion,
                choices=choices,
                num_choices=len(choices),
            )
            value = CORRECT if parsed.choice == target.text else INCORRECT
            return Score(
                value=value,
                answer=parsed.choice,
                explanation=f"method={parsed.method}; confidence={parsed.confidence:.2f}",
                metadata={
                    "parse_method": parsed.method,
                    "parse_confidence": parsed.confidence,
                    "candidates": parsed.candidates,
                    "target": target.text,
                },
            )

        return score

    @task
    def replayed_closed_form_outputs():
        return Task(
            dataset=MemoryDataset([sample_from_record(record) for record in records]),
            solver=replay_saved_output(),
            scorer=robust_choice_scorer(),
        )

    return replayed_closed_form_outputs()


def run_inspect(input_path: Path, log_dir: Path) -> None:
    from inspect_ai import eval as inspect_eval

    log_dir.mkdir(parents=True, exist_ok=True)
    task = inspect_task_from_records(str(input_path))
    inspect_eval(
        tasks=[task],
        model=None,
        log_dir=str(log_dir),
        log_realtime=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Closed-form response JSONL")
    parser.add_argument("--output-dir", default="results/scaled/scores")
    parser.add_argument("--inspect-log-dir", default="results/scaled/inspect_logs")
    parser.add_argument("--skip-inspect", action="store_true", help="Only write JSONL/CSV summaries")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_inspect:
        log.info("Running Inspect replay evaluation")
        run_inspect(input_path, Path(args.inspect_log_dir))

    records = list(iter_jsonl(input_path))
    scores = [score_record(record) for record in records]
    score_path = output_dir / f"{input_path.stem}_scores.jsonl"
    write_jsonl(score_path, [dump_model(score) for score in scores])

    prompt_df, aggregate_df = aggregate_scores(scores)
    prompt_path = output_dir / f"{input_path.stem}_per_prompt.csv"
    aggregate_path = output_dir / f"{input_path.stem}_aggregate.csv"
    prompt_df.to_csv(prompt_path, index=False)
    aggregate_df.to_csv(aggregate_path, index=False)
    log.info("Wrote %s, %s, and %s", score_path, prompt_path, aggregate_path)


if __name__ == "__main__":
    main()
