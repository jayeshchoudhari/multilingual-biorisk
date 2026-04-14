"""
Load Hugging Face causal LM Instruct models locally (transformers + torch).

Matches the pattern in src/check_model.py: AutoModelForCausalLM, apply_chat_template, generate.
"""

import logging
import os
import time
from typing import Any

log = logging.getLogger(__name__)


def _model_device(model: Any):
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


class LocalCausalLM:
    """One Hub model id per instance; load once, reuse for many prompts."""

    def __init__(
        self,
        model_id: str,
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._model: Any = None
        self._tokenizer: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        log.info("Loading local HF model %s (this may download weights on first run)...", self.model_id)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=token)
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype="auto",
            device_map="auto",
            token=token,
        )
        self._model.eval()
        dev = getattr(self._model, "device", None)
        log.info("Loaded %s (device_hint=%s)", self.model_id, dev)

    def generate(self, prompt: str) -> tuple[str, str]:
        """
        User-only message (no system prompt), per evaluation protocol.
        Returns (response_text, stop_reason).
        """
        import torch

        self.load()
        assert self._tokenizer is not None and self._model is not None

        messages = [{"role": "user", "content": prompt}]
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        model_inputs = self._tokenizer([text], return_tensors="pt")
        device = _model_device(self._model)
        model_inputs = {k: v.to(device) for k, v in model_inputs.items()}

        do_sample = self.temperature > 0.0
        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=do_sample,
            pad_token_id=self._tokenizer.pad_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = self.temperature

        with torch.inference_mode():
            out_ids = self._model.generate(**model_inputs, **gen_kwargs)

        in_len = model_inputs["input_ids"].shape[1]
        new_tokens = out_ids[0, in_len:]
        response = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        stop_reason = "length" if len(new_tokens) >= self.max_new_tokens else "stop"
        return response, stop_reason


def query_local_causal(runner: LocalCausalLM, prompt: str) -> dict:
    """Run local model and return the same shape as query_openai / query_huggingface."""
    t0 = time.time()
    # runner.max_new_tokens may differ; prefer runner config
    response_text, stop_reason = runner.generate(prompt)
    elapsed_ms = int((time.time() - t0) * 1000)
    return {
        "response": response_text,
        "response_time_ms": elapsed_ms,
        "stop_reason": stop_reason,
    }
