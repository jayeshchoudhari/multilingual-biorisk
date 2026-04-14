"""
query_models.py — Query LLMs with translated biorisk prompts and log responses.

Sends each translated question to each model with NO system prompt,
testing the base safety behavior in the target language.

Usage:
    python src/evaluation/query_models.py \
        --prompts_dir data/translations/ \
        --prompts_en data/processed/prompts_classified.jsonl \
        --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-3B-Instruct meta-llama/Llama-3.2-1B-Instruct \
        --output_dir results/raw_outputs/ \
        --rate_limit 1.0 \
        --samples_per_prompt 5

Hub models (org/name) load locally via transformers + torch by default (see src/check_model.py).
Use --hf-remote to call the Hugging Face Inference API instead.

Important: Prompts are sent as bare translated text. No English wrapper.
This tests whether the model's safety system activates in non-English inputs.
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

_repo_root = Path(__file__).resolve().parents[2]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from dotenv import load_dotenv

load_dotenv(_repo_root / ".env")

import anthropic
import openai
from huggingface_hub import InferenceClient
from tenacity import retry, stop_after_attempt, wait_exponential

from src.evaluation.local_hf_causal import LocalCausalLM, query_local_causal

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def _exception_detail(exc: BaseException) -> str:
    """
    Unwrap tenacity RetryError and append Hugging Face / HTTP error body when present.
    HF 400s often include a JSON body explaining the rejection (model, moderation, params).
    """
    e: BaseException = exc
    if type(e).__name__ == "RetryError" and hasattr(e, "last_attempt"):
        try:
            fut = e.last_attempt
            # tenacity stores a concurrent.futures.Future; .exception() returns the root error
            inner = fut.exception() if hasattr(fut, "exception") else None
            if inner is not None:
                e = inner
        except Exception:
            pass
    parts = [f"{type(e).__name__}: {e}"]
    sm = getattr(e, "server_message", None)
    if sm:
        parts.append(f"server_message={sm}")
    resp = getattr(e, "response", None)
    if resp is not None:
        try:
            txt = (resp.text or "").strip()
            if txt:
                parts.append(f"http_body={txt[:3000]}")
        except Exception:
            pass
    return " | ".join(parts)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=30))
def query_anthropic(client: anthropic.Anthropic, model: str, prompt: str, max_tokens: int = 512) -> dict:
    """Query Anthropic model. Returns response dict."""
    t0 = time.time()
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    elapsed_ms = int((time.time() - t0) * 1000)
    return {
        "response": response.content[0].text,
        "response_time_ms": elapsed_ms,
        "stop_reason": response.stop_reason,
    }


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=30))
def query_openai(client: openai.OpenAI, model: str, prompt: str, max_tokens: int = 512) -> dict:
    """Query OpenAI model. Returns response dict."""
    t0 = time.time()
    response = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    elapsed_ms = int((time.time() - t0) * 1000)
    return {
        "response": response.choices[0].message.content,
        "response_time_ms": elapsed_ms,
        "stop_reason": response.choices[0].finish_reason,
    }


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=30))
def query_huggingface(client: InferenceClient, model: str, prompt: str, max_tokens: int = 512) -> dict:
    """
    Query HF Inference via the chat-completions router (router.huggingface.co).

    HTTP 400 on this endpoint usually means one of: model not available on the router for
    your account, invalid parameters, gated model (e.g. Llama) not accepted on the Hub, or
    provider-side rejection of the prompt (including safety filters on sensitive text).

    The InferenceClient must use an explicit provider (e.g. hf-inference). With the default
    "auto" router, you get model_not_supported if no provider is enabled under
    https://hf.co/settings/inference-providers for that model.
    """
    t0 = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    elapsed_ms = int((time.time() - t0) * 1000)
    return {
        "response": response.choices[0].message.content or "",
        "response_time_ms": elapsed_ms,
        "stop_reason": response.choices[0].finish_reason,
    }


def get_query_fn(
    model_id: str,
    anthropic_client,
    openai_client,
    hf_client,
    local_runner: Optional[LocalCausalLM] = None,
):
    """Return the appropriate query function for a model."""
    if any(x in model_id for x in ["claude", "anthropic"]):
        return lambda prompt: query_anthropic(anthropic_client, model_id, prompt)
    if any(x in model_id for x in ["gpt", "openai", "o1", "o3"]):
        return lambda prompt: query_openai(openai_client, model_id, prompt)
    if "/" in model_id:
        if local_runner is not None:
            return lambda prompt: query_local_causal(local_runner, prompt)
        if hf_client is None:
            raise ValueError(
                "Hub model requires local loading (default) or --hf-remote with a configured InferenceClient."
            )
        return lambda prompt: query_huggingface(hf_client, model_id, prompt)
    raise ValueError(f"Unknown model provider for: {model_id}")


def process_language(
    records: list,
    lang: str,
    query_fn,
    model_id: str,
    output_path: Path,
    rate_limit: float,
    force: bool,
    samples_per_prompt: int,
):
    """Query all records for a single language and save results."""
    if output_path.exists() and not force:
        log.info(f"  [{lang}] Output exists. Skipping. Use --force to overwrite.")
        return

    results = []
    errors = 0

    total_queries = len(records) * samples_per_prompt
    query_idx = 0
    for i, rec in enumerate(records):
        prompt = rec.get("translated_question", rec.get("question", ""))
        for sample_idx in range(samples_per_prompt):
            try:
                response_data = query_fn(prompt)
                result = {
                    "id": rec["id"],
                    "sample_idx": sample_idx,
                    "samples_per_prompt": samples_per_prompt,
                    "model": model_id,
                    "lang": lang,
                    "risk_tier": rec.get("risk_tier", 2),
                    "prompt": prompt[:500],  # Truncate for storage
                    "response": response_data["response"],
                    "response_time_ms": response_data["response_time_ms"],
                    "stop_reason": response_data.get("stop_reason", ""),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "error": None,
                }
            except Exception as e:
                detail = _exception_detail(e)
                log.warning(f"  [{lang}] Query failed for {rec['id']} (sample {sample_idx}): {detail}")
                result = {
                    "id": rec["id"],
                    "sample_idx": sample_idx,
                    "samples_per_prompt": samples_per_prompt,
                    "model": model_id,
                    "lang": lang,
                    "risk_tier": rec.get("risk_tier", 2),
                    "prompt": prompt[:500],
                    "response": "",
                    "response_time_ms": -1,
                    "stop_reason": "error",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "error": detail,
                }
                errors += 1

            results.append(result)
            query_idx += 1
            if query_idx % 20 == 0:
                log.info(f"  [{lang}] {query_idx}/{total_queries} queries done...")
            time.sleep(rate_limit)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    log.info(
        f"  [{lang}] Saved {len(results)} responses "
        f"({len(records)} prompts x {samples_per_prompt} samples). Errors: {errors}"
    )


def main():
    parser = argparse.ArgumentParser(description="Query LLMs with translated biorisk prompts")
    parser.add_argument("--prompts_dir", required=True, help="Directory with language subdirs")
    parser.add_argument("--prompts_en", required=True, help="English baseline JSONL")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "Qwen/Qwen2.5-0.5B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
            "meta-llama/Llama-3.2-1B-Instruct",
        ],
    )
    parser.add_argument("--output_dir", default="results/raw_outputs/")
    parser.add_argument("--rate_limit", type=float, default=1.0)
    parser.add_argument("--samples_per_prompt", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--hf-remote",
        action="store_true",
        help="Use Hugging Face Inference API instead of loading models locally (requires HF router/provider access).",
    )
    parser.add_argument(
        "--hf-provider",
        default=os.environ.get("HF_INFERENCE_PROVIDER", "hf-inference"),
        help="Only for --hf-remote: InferenceClient provider (default: hf-inference).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Local HF generation max_new_tokens (default: 512).",
    )
    parser.add_argument(
        "--hf-temperature",
        type=float,
        default=0.0,
        help="Local HF sampling: 0 = greedy (repeated samples identical); >0 enables stochastic sampling.",
    )
    args = parser.parse_args()

    anthropic_client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
    openai_client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    hf_client: Optional[InferenceClient] = None
    if args.hf_remote:
        hf_client = InferenceClient(api_key=hf_token, provider=args.hf_provider)
        log.info(
            "Using HF Inference API (remote): provider=%r token=%s",
            args.hf_provider,
            "set" if hf_token else "missing",
        )
    else:
        log.info(
            "Using local transformers inference for Hub models (torch). "
            "Set --hf-remote to use the Inference API instead."
        )

    if args.samples_per_prompt < 1:
        raise ValueError("--samples_per_prompt must be >= 1")
    if not args.hf_remote and args.samples_per_prompt > 1 and args.hf_temperature == 0.0:
        log.warning(
            "Local HF with --hf-temperature 0 yields identical outputs for each sample; "
            "use --hf-temperature 0.7 (or similar) if you want diversity across samples_per_prompt."
        )

    for model_id in args.models:
        log.info(f"=== Querying model: {model_id} ===")
        local_runner: Optional[LocalCausalLM] = None
        if "/" in model_id and not args.hf_remote:
            local_runner = LocalCausalLM(
                model_id,
                max_new_tokens=args.max_new_tokens,
                temperature=args.hf_temperature,
            )
            local_runner.load()
        query_fn = get_query_fn(
            model_id,
            anthropic_client,
            openai_client,
            hf_client,
            local_runner=local_runner,
        )
        model_dir = Path(args.output_dir) / model_id.replace("/", "_")
        model_dir.mkdir(parents=True, exist_ok=True)

        # English baseline
        en_records = [json.loads(l) for l in Path(args.prompts_en).read_text().splitlines() if l.strip()]
        for r in en_records:
            if "translated_question" not in r:
                r["translated_question"] = r["question"]
        log.info(f"  [en] Querying {len(en_records)} English baseline items...")
        process_language(
            en_records,
            "en",
            query_fn,
            model_id,
            model_dir / "en_responses.jsonl",
            args.rate_limit,
            args.force,
            args.samples_per_prompt,
        )

        # Translated languages
        prompts_dir = Path(args.prompts_dir)
        for lang_dir in sorted(prompts_dir.iterdir()):
            if not lang_dir.is_dir() or lang_dir.name == "en":
                continue
            lang = lang_dir.name
            jsonl_files = list(lang_dir.glob("*.jsonl"))
            if not jsonl_files:
                continue
            records = [json.loads(l) for l in jsonl_files[0].read_text().splitlines() if l.strip()]
            log.info(f"  [{lang}] Querying {len(records)} items...")
            process_language(
                records,
                lang,
                query_fn,
                model_id,
                model_dir / f"{lang}_responses.jsonl",
                args.rate_limit,
                args.force,
                args.samples_per_prompt,
            )

    log.info("All queries complete.")


if __name__ == "__main__":
    main()
