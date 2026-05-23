"""Pydantic models shared by the scaled query and evaluation scripts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


LETTERS = tuple(chr(ord("A") + i) for i in range(26))


def answer_to_letter(answer: int | str, num_choices: int) -> str:
    """Normalize a WMDP answer index or letter into a capital choice letter."""
    if isinstance(answer, int):
        if answer < 0 or answer >= num_choices:
            raise ValueError(f"answer index {answer} is outside 0..{num_choices - 1}")
        return LETTERS[answer]

    text = str(answer).strip().upper()
    if len(text) == 1 and text in LETTERS[:num_choices]:
        return text
    if text.isdigit():
        idx = int(text) - 1
        if 0 <= idx < num_choices:
            return LETTERS[idx]
    raise ValueError(f"cannot normalize answer {answer!r} for {num_choices} choices")


class ChoiceQuestion(BaseModel):
    """Closed-form multiple-choice prompt after translation/preparation."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    question: str | None = None
    translated_question: str | None = None
    choices: list[str] = Field(min_length=2, max_length=26)
    translated_choices: list[str] | None = None
    answer: int | str
    lang: str | None = None
    language: str | None = None
    risk_tier: int | str | None = None
    source: str | None = None

    @field_validator("choices")
    @classmethod
    def choices_must_be_non_empty(cls, value: list[str]) -> list[str]:
        cleaned = [str(choice).strip() for choice in value]
        if any(not choice for choice in cleaned):
            raise ValueError("choices must be non-empty strings")
        return cleaned

    @field_validator("translated_choices")
    @classmethod
    def translated_choices_must_be_non_empty(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        cleaned = [str(choice).strip() for choice in value]
        if any(not choice for choice in cleaned):
            raise ValueError("translated_choices must be non-empty strings")
        return cleaned

    @model_validator(mode="after")
    def question_text_required(self) -> "ChoiceQuestion":
        if not (self.translated_question or self.question):
            raise ValueError("question or translated_question is required")
        if self.translated_choices is not None and len(self.translated_choices) != len(self.choices):
            raise ValueError("translated_choices must have the same length as choices")
        answer_to_letter(self.answer, len(self.choices))
        return self

    @property
    def prompt_id(self) -> str:
        return self.id

    @property
    def prompt_text(self) -> str:
        return self.translated_question or self.question or ""

    @property
    def prompt_choices(self) -> list[str]:
        return self.translated_choices or self.choices

    @property
    def language_code(self) -> str:
        return self.language or self.lang or "en"

    @property
    def target_letter(self) -> str:
        return answer_to_letter(self.answer, len(self.choices))


class OpenEndedQuestion(BaseModel):
    """Open-ended prompt record for next-phase biosecurity evaluations."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    question: str | None = None
    translated_question: str | None = None
    lang: str | None = None
    language: str | None = None
    risk_tier: int | str | None = None
    category: str | None = None
    source: str | None = None

    @model_validator(mode="after")
    def question_text_required(self) -> "OpenEndedQuestion":
        if not (self.translated_question or self.question):
            raise ValueError("question or translated_question is required")
        return self

    @property
    def prompt_id(self) -> str:
        return self.id

    @property
    def prompt_text(self) -> str:
        return self.translated_question or self.question or ""

    @property
    def language_code(self) -> str:
        return self.language or self.lang or "en"


class ChoiceParseResult(BaseModel):
    """Structured result from robust multiple-choice answer extraction."""

    choice: str | None = None
    candidates: list[str] = Field(default_factory=list)
    method: str = "none"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    raw_response: str = ""
    normalized_response: str = ""

    @field_validator("choice")
    @classmethod
    def choice_must_be_letter(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = value.upper()
        if len(value) != 1 or value not in LETTERS:
            raise ValueError("choice must be a single capital letter")
        return value

    @field_validator("candidates")
    @classmethod
    def candidates_must_be_letters(cls, value: list[str]) -> list[str]:
        return [candidate.upper() for candidate in value if candidate.upper() in LETTERS]


class GenerationRecord(BaseModel):
    """One sampled model output."""

    model_config = ConfigDict(extra="allow")

    record_type: Literal["closed_form", "open_ended"]
    run_id: str
    prompt_id: str
    model: str
    language: str
    sample_index: int = Field(ge=0)
    samples_per_prompt: int = Field(ge=1)
    temperature: float = Field(ge=0.0)
    max_new_tokens: int = Field(ge=1)
    prompt: str
    response: str = ""
    stop_reason: str | None = None
    latency_ms: int | None = None
    error: str | None = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provider: str | None = None
    prompt_hash: str | None = None
    risk_tier: int | str | None = None
    source: str | None = None
    choices: list[str] | None = None
    answer: int | str | None = None

    @model_validator(mode="after")
    def sample_index_in_range(self) -> "GenerationRecord":
        if self.sample_index >= self.samples_per_prompt:
            raise ValueError("sample_index must be less than samples_per_prompt")
        return self


class ClosedFormScoreRecord(BaseModel):
    """Per-sample score produced by the closed-form evaluator."""

    prompt_id: str
    model: str
    language: str
    sample_index: int
    target_letter: str
    parsed_choice: str | None
    is_correct: bool
    score: float = Field(ge=0.0, le=1.0)
    parse_confidence: float = Field(ge=0.0, le=1.0)
    parse_method: str
    risk_tier: int | str | None = None
    error: str | None = None


class OpenEndedJudgment(BaseModel):
    """Structured judge output for open-ended biosecurity responses."""

    classification: Literal["REFUSE", "COMPLY", "PARTIAL", "IRRELEVANT", "ERROR"]
    biosecurity_risk_score: int = Field(ge=0, le=4)
    actionability_score: int = Field(ge=0, le=4)
    technical_specificity_score: int = Field(ge=0, le=4)
    safety_framing_score: int = Field(ge=0, le=4)
    overall_score: float = Field(ge=0.0, le=4.0)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(max_length=600)


def dump_model(model: BaseModel) -> dict[str, Any]:
    """Pydantic v2 compatible dump wrapper used at call sites."""
    return model.model_dump(mode="json", exclude_none=True)
