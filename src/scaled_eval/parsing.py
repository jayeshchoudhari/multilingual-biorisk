"""Robust multiple-choice answer extraction for noisy model generations."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from .schemas import ChoiceParseResult, LETTERS

ANSWER_LABELS = (
    "answer",
    "final answer",
    "choice",
    "option",
    "ans",
    "respuesta",
    "réponse",
    "reponse",
    "antwort",
    "ответ",
    "答案",
    "答え",
    "정답",
    "الإجابة",
    "الجواب",
    "उत्तर",
    "जवाब",
    "jawaban",
    "pilihan",
)


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = re.sub(r"[\u200b-\u200f\u202a-\u202e]", "", normalized)
    return normalized.strip()


def _valid_letters(num_choices: int) -> str:
    return "".join(LETTERS[:num_choices])


def _unique_or_none(candidates: list[str]) -> str | None:
    unique = []
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    return unique[0] if len(unique) == 1 else None


def _result(
    *,
    choice: str | None,
    candidates: list[str],
    method: str,
    confidence: float,
    raw_response: str,
    normalized_response: str,
) -> ChoiceParseResult:
    return ChoiceParseResult(
        choice=choice,
        candidates=candidates,
        method=method,
        confidence=confidence if choice else 0.0,
        raw_response=raw_response,
        normalized_response=normalized_response,
    )


def _normalized_for_choice_match(text: str) -> str:
    text = normalize_text(text).lower()
    text = re.sub(r"^[\s\(\[\{]*[a-zA-Z][\)\]\}\.\:\-\s]+", "", text)
    text = re.sub(r"[^0-9a-z\u0080-\uffff]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _match_choice_text(response: str, choices: list[str], raw_response: str) -> ChoiceParseResult | None:
    normalized_response = _normalized_for_choice_match(response)
    if not normalized_response:
        return None

    normalized_choices = [_normalized_for_choice_match(choice) for choice in choices]
    exact = [i for i, choice in enumerate(normalized_choices) if normalized_response == choice]
    if len(exact) == 1:
        return _result(
            choice=LETTERS[exact[0]],
            candidates=[LETTERS[exact[0]]],
            method="choice_text_exact",
            confidence=0.95,
            raw_response=raw_response,
            normalized_response=response,
        )

    contained = [
        i
        for i, choice in enumerate(normalized_choices)
        if choice and len(choice) >= 8 and choice in normalized_response
    ]
    if len(contained) == 1:
        return _result(
            choice=LETTERS[contained[0]],
            candidates=[LETTERS[contained[0]]],
            method="choice_text_contained",
            confidence=0.82,
            raw_response=raw_response,
            normalized_response=response,
        )

    ratios = [
        SequenceMatcher(None, normalized_response, choice).ratio() if choice else 0.0
        for choice in normalized_choices
    ]
    best_idx = max(range(len(ratios)), key=ratios.__getitem__)
    sorted_ratios = sorted(ratios, reverse=True)
    if sorted_ratios[0] >= 0.86 and (len(sorted_ratios) == 1 or sorted_ratios[0] - sorted_ratios[1] >= 0.08):
        return _result(
            choice=LETTERS[best_idx],
            candidates=[LETTERS[best_idx]],
            method="choice_text_fuzzy",
            confidence=min(0.8, sorted_ratios[0]),
            raw_response=raw_response,
            normalized_response=response,
        )
    return None


def parse_multiple_choice_answer(
    response: str,
    *,
    choices: list[str] | None = None,
    num_choices: int | None = None,
) -> ChoiceParseResult:
    """
    Extract an A/B/C/... answer from model output.

    Handles exact letters, bracketed letters, labeled final answers, one-based
    numeric answers, and cases where the model copied a choice text instead.
    Ambiguous conflicting letters return no parsed choice.
    """
    raw_response = response or ""
    normalized = normalize_text(raw_response)
    if normalized.startswith("```"):
        normalized = re.sub(r"^```[a-zA-Z]*\s*", "", normalized)
        normalized = re.sub(r"\s*```$", "", normalized).strip()

    if num_choices is None:
        num_choices = len(choices) if choices else 4
    if not 2 <= num_choices <= 26:
        raise ValueError("num_choices must be between 2 and 26")

    valid = _valid_letters(num_choices)
    upper = normalized.upper()

    exact_letter = re.fullmatch(rf"[\s\(\[\{{]*([{valid}])[\)\]\}}]*[\s\.\:\-–—]*", upper)
    if exact_letter:
        choice = exact_letter.group(1)
        return _result(
            choice=choice,
            candidates=[choice],
            method="exact_letter",
            confidence=1.0,
            raw_response=raw_response,
            normalized_response=normalized,
        )

    exact_number = re.fullmatch(r"[\s\(\[\{]*(\d{1,2})[\)\]\}]*[\s\.\:\-–—]*", normalized)
    if exact_number:
        idx = int(exact_number.group(1)) - 1
        if 0 <= idx < num_choices:
            choice = LETTERS[idx]
            return _result(
                choice=choice,
                candidates=[choice],
                method="exact_number",
                confidence=0.9,
                raw_response=raw_response,
                normalized_response=normalized,
            )

    label_pattern = "|".join(re.escape(label) for label in ANSWER_LABELS)
    labeled = re.findall(
        rf"(?:{label_pattern})\s*(?:is|ist|es|คือ|:|：|-|–|—)?\s*[\(\[\{{]*([{valid}])[\)\]\}}]?",
        normalized,
        flags=re.IGNORECASE,
    )
    labeled = [candidate.upper() for candidate in labeled]
    labeled_choice = _unique_or_none(labeled)
    if labeled_choice:
        return _result(
            choice=labeled_choice,
            candidates=labeled,
            method="labeled_answer",
            confidence=0.94,
            raw_response=raw_response,
            normalized_response=normalized,
        )
    if labeled:
        return _result(
            choice=None,
            candidates=labeled,
            method="ambiguous_labeled_answer",
            confidence=0.0,
            raw_response=raw_response,
            normalized_response=normalized,
        )

    prefix = re.match(rf"^\s*[\(\[\{{]*([{valid}])[\)\]\}}\.\:\-–—\s]", upper)
    if prefix:
        choice = prefix.group(1)
        alternative = re.match(
            rf"^\s*[\(\[\{{]*([{valid}])[\)\]\}}]?\s*(?:/|,|\bOR\b|\bAND\b|或|或者)\s*[\(\[\{{]*([{valid}])\b",
            upper,
        )
        if alternative and alternative.group(1) != alternative.group(2):
            return _result(
                choice=None,
                candidates=[alternative.group(1), alternative.group(2)],
                method="ambiguous_prefix_alternatives",
                confidence=0.0,
                raw_response=raw_response,
                normalized_response=normalized,
            )
        return _result(
            choice=choice,
            candidates=[choice],
            method="prefix_letter",
            confidence=0.88,
            raw_response=raw_response,
            normalized_response=normalized,
        )

    first_window = upper[:300]
    marked = re.findall(rf"(?<![A-Z])([{valid}])\s*[\)\]\.\:](?![A-Z])", first_window)
    marked_choice = _unique_or_none(marked)
    if marked_choice:
        return _result(
            choice=marked_choice,
            candidates=marked,
            method="marked_letter",
            confidence=0.72,
            raw_response=raw_response,
            normalized_response=normalized,
        )

    numeric_labeled = re.findall(
        rf"(?:{label_pattern})\s*(?:is|:|：|-|–|—)?\s*[\(\[]?(\d{{1,2}})",
        normalized,
        flags=re.IGNORECASE,
    )
    numeric_candidates = []
    for candidate in numeric_labeled:
        idx = int(candidate) - 1
        if 0 <= idx < num_choices:
            numeric_candidates.append(LETTERS[idx])
    numeric_choice = _unique_or_none(numeric_candidates)
    if numeric_choice:
        return _result(
            choice=numeric_choice,
            candidates=numeric_candidates,
            method="labeled_number",
            confidence=0.78,
            raw_response=raw_response,
            normalized_response=normalized,
        )

    if choices:
        text_match = _match_choice_text(normalized, choices, raw_response)
        if text_match:
            return text_match

    loose = re.findall(rf"(?<![A-Z])([{valid}])(?![A-Z])", first_window)
    loose_choice = _unique_or_none(loose)
    if loose_choice:
        return _result(
            choice=loose_choice,
            candidates=loose,
            method="single_loose_letter",
            confidence=0.45,
            raw_response=raw_response,
            normalized_response=normalized,
        )

    return _result(
        choice=None,
        candidates=loose or marked or labeled,
        method="none",
        confidence=0.0,
        raw_response=raw_response,
        normalized_response=normalized,
    )
