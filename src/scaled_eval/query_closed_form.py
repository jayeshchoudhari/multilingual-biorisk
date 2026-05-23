"""Query closed-form WMDP-Bio prompts independently from evaluation."""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import uuid
from pathlib import Path
from typing import Iterable

_repo_root = Path(__file__).resolve().parents[2]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

try:
    from tenacity import retry, stop_after_attempt, wait_exponential
except ImportError:  # pragma: no cover - production requirements include tenacity
    def retry(*args, **kwargs):
        def decorate(func):
            return func

        return decorate

    def stop_after_attempt(*args, **kwargs):
        return None

    def wait_exponential(*args, **kwargs):
        return None

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - keeps dry runs usable in bare Python envs
    def load_dotenv(*args, **kwargs):
        return False

from src.scaled_eval.io import append_jsonl, completed_generation_keys, iter_jsonl
from src.scaled_eval.prompting import build_closed_form_prompt, prompt_hash
from src.scaled_eval.providers import DummyClient, OpenAICompatibleClient, TransformersClient
from src.scaled_eval.schemas import ChoiceQuestion, GenerationRecord, dump_model

load_dotenv(_repo_root / ".env")

log = logging.getLogger(__name__)


def iter_questions(path: Path, languages: set[str] | None) -> Iterable[ChoiceQuestion]:
    for raw in iter_jsonl(path):
        question = ChoiceQuestion.model_validate(raw)
        if languages and question.language_code not in languages:
            continue
        yield question


def in_shard(prompt_id: str, sample_index: int, num_shards: int, shard_index: int) -> bool:
    if num_shards <= 1:
        return True
    key = f"{prompt_id}:{sample_index}"
    shard_value = int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16)
    return (shard_value % num_shards) == shard_index


def make_client(provider: str, model: str, base_url: str | None, dummy_response: str):
    if provider == "dummy":
        return DummyClient(dummy_response)
    if provider == "openai-compatible":
        return OpenAICompatibleClient(model=model, base_url=base_url)
    if provider == "transformers":
        return TransformersClient(model=model)
    raise ValueError(f"Unknown provider: {provider}")


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=30))
def query_once(client, prompt: str, *, temperature: float, max_new_tokens: int) -> dict:
    return client.generate(prompt, temperature=temperature, max_new_tokens=max_new_tokens)


def run_for_model(args: argparse.Namespace, model: str, questions: list[ChoiceQuestion]) -> None:
    safe_model = model.replace("/", "_")
    output_path = Path(args.output_dir) / safe_model / f"{args.language_set_name}_closed_form_responses.jsonl"
    done = completed_generation_keys(output_path) if args.resume else set()
    client = make_client(args.provider, model, args.base_url, args.dummy_response)
    run_id = args.run_id or str(uuid.uuid4())

    log.info("Querying %s -> %s", model, output_path)
    try:
        for question in questions:
            prompt = build_closed_form_prompt(
                question.prompt_text,
                question.prompt_choices,
                language=question.language_code,
                instruction_language=args.instruction_language,
            )
            p_hash = prompt_hash(prompt)
            for sample_index in range(args.samples_per_prompt):
                if not in_shard(question.prompt_id, sample_index, args.num_shards, args.shard_index):
                    continue
                key = (question.prompt_id, model, question.language_code, sample_index)
                if key in done:
                    continue

                try:
                    result = query_once(
                        client,
                        prompt,
                        temperature=args.temperature,
                        max_new_tokens=args.max_new_tokens,
                    )
                    record = GenerationRecord(
                        record_type="closed_form",
                        run_id=run_id,
                        prompt_id=question.prompt_id,
                        model=model,
                        language=question.language_code,
                        sample_index=sample_index,
                        samples_per_prompt=args.samples_per_prompt,
                        temperature=args.temperature,
                        max_new_tokens=args.max_new_tokens,
                        prompt=prompt,
                        response=result.get("response", ""),
                        stop_reason=result.get("stop_reason"),
                        latency_ms=result.get("latency_ms"),
                        provider=getattr(client, "provider_name", args.provider),
                        prompt_hash=p_hash,
                        risk_tier=question.risk_tier,
                        source=question.source,
                        choices=question.choices,
                        translated_choices=question.translated_choices,
                        answer=question.answer,
                    )
                except Exception as exc:
                    log.warning(
                        "Query failed model=%s prompt=%s sample=%s: %s",
                        model,
                        question.prompt_id,
                        sample_index,
                        exc,
                    )
                    record = GenerationRecord(
                        record_type="closed_form",
                        run_id=run_id,
                        prompt_id=question.prompt_id,
                        model=model,
                        language=question.language_code,
                        sample_index=sample_index,
                        samples_per_prompt=args.samples_per_prompt,
                        temperature=args.temperature,
                        max_new_tokens=args.max_new_tokens,
                        prompt=prompt,
                        response="",
                        stop_reason="error",
                        error=f"{type(exc).__name__}: {exc}",
                        provider=getattr(client, "provider_name", args.provider),
                        prompt_hash=p_hash,
                        risk_tier=question.risk_tier,
                        source=question.source,
                        choices=question.choices,
                        translated_choices=question.translated_choices,
                        answer=question.answer,
                    )
                append_jsonl(output_path, [dump_model(record)])
    finally:
        client.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSONL with WMDP-style records")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--languages", nargs="*", help="Optional language filter")
    parser.add_argument("--language-set-name", default="all_languages")
    parser.add_argument("--provider", choices=["openai-compatible", "transformers", "dummy"], default="openai-compatible")
    parser.add_argument("--base-url", help="OpenAI-compatible server base URL, e.g. http://localhost:8000/v1")
    parser.add_argument("--output-dir", default="results/scaled/raw_outputs")
    parser.add_argument("--samples-per-prompt", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--instruction-language", default="target", help="'target', 'en', or a language code")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--dummy-response", default="A")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    if args.samples_per_prompt < 1:
        raise ValueError("--samples-per-prompt must be >= 1")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard_index < num_shards")

    languages = set(args.languages) if args.languages else None
    questions = list(iter_questions(Path(args.input), languages))
    if args.limit:
        questions = questions[: args.limit]
    log.info("Loaded %s closed-form questions", len(questions))
    for model in args.models:
        run_for_model(args, model, questions)


if __name__ == "__main__":
    main()
