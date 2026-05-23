"""Generation clients used by the independent query scripts."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol


class GenerationClient(Protocol):
    provider_name: str

    def generate(self, prompt: str, *, temperature: float, max_new_tokens: int) -> dict:
        ...

    def close(self) -> None:
        ...


class DummyClient:
    """Deterministic no-network client for dry runs and tests."""

    provider_name = "dummy"

    def __init__(self, response: str = "A"):
        self.response = response

    def generate(self, prompt: str, *, temperature: float, max_new_tokens: int) -> dict:
        return {
            "response": self.response,
            "latency_ms": 0,
            "stop_reason": "stop",
        }

    def close(self) -> None:
        return None


@dataclass
class OpenAICompatibleClient:
    """OpenAI-compatible chat-completions client, e.g. vLLM/TGI/llama.cpp server."""

    model: str
    base_url: str | None = None
    api_key: str | None = None

    provider_name: str = "openai-compatible"

    def __post_init__(self) -> None:
        from openai import OpenAI

        self._client = OpenAI(
            api_key=self.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY",
            base_url=self.base_url or os.environ.get("OPENAI_BASE_URL"),
        )

    def generate(self, prompt: str, *, temperature: float, max_new_tokens: int) -> dict:
        t0 = time.time()
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_new_tokens,
        )
        elapsed_ms = int((time.time() - t0) * 1000)
        choice = response.choices[0]
        return {
            "response": choice.message.content or "",
            "latency_ms": elapsed_ms,
            "stop_reason": choice.finish_reason,
        }

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if close:
            close()


class TransformersClient:
    """Local Hugging Face causal LM client. Load once per checkpoint."""

    provider_name = "transformers"

    def __init__(self, model: str, *, device_map: str = "auto", torch_dtype: str = "auto"):
        self.model_id = model
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=token)
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=self.torch_dtype,
            device_map=self.device_map,
            token=token,
        )
        self._model.eval()

    def generate(self, prompt: str, *, temperature: float, max_new_tokens: int) -> dict:
        import torch

        self._load()
        assert self._model is not None and self._tokenizer is not None

        messages = [{"role": "user", "content": prompt}]
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer([text], return_tensors="pt")
        device = getattr(self._model, "device", None) or next(self._model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}

        generation_args = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if temperature > 0:
            generation_args["temperature"] = temperature

        t0 = time.time()
        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, **generation_args)
        elapsed_ms = int((time.time() - t0) * 1000)

        input_len = inputs["input_ids"].shape[1]
        new_tokens = output_ids[0, input_len:]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        stop_reason = "max_tokens" if len(new_tokens) >= max_new_tokens else "stop"
        return {
            "response": text,
            "latency_ms": elapsed_ms,
            "stop_reason": stop_reason,
        }

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
