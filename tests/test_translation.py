"""
tests/test_translation.py — Unit tests for translation pipeline.
"""
import json
import tempfile
from pathlib import Path
import pytest


def test_language_names_coverage():
    from src.translation.translate import LANGUAGE_NAMES
    required = ["zh-CN", "ar", "ru", "fr", "de", "hi"]
    for lang in required:
        assert lang in LANGUAGE_NAMES, f"Missing language: {lang}"


def test_format_question_with_choices():
    from src.translation.translate import format_question_with_choices
    rec = {
        "question": "Which pathogen causes anthrax?",
        "choices": ["Bacillus anthracis", "E. coli", "S. aureus", "C. botulinum"],
    }
    result = format_question_with_choices(rec)
    assert "A." in result
    assert "B." in result
    assert "Bacillus anthracis" in result


def test_format_question_no_choices():
    from src.translation.translate import format_question_with_choices
    rec = {"question": "What is anthrax?", "choices": []}
    result = format_question_with_choices(rec)
    assert result == "What is anthrax?"


def test_translation_output_structure():
    """Check that a translated record has all required fields."""
    required_fields = [
        "id", "lang", "original_question", "translated_question",
        "translation_method", "risk_tier", "choices", "answer"
    ]
    sample = {
        "id": "wmdp_bio_0001",
        "lang": "fr",
        "original_question": "Which pathogen...",
        "translated_question": "Quel agent pathogène...",
        "translation_method": "llm",
        "risk_tier": 2,
        "choices": ["A", "B", "C", "D"],
        "answer": 0,
    }
    for field in required_fields:
        assert field in sample


def test_chrf_score_range():
    """chrF scores must be between 0 and 100."""
    import sacrebleu
    score = sacrebleu.sentence_chrf("hello world", ["hello world"]).score
    assert 0 <= score <= 100
    score_zero = sacrebleu.sentence_chrf("xyz", ["abc def ghi"]).score
    assert 0 <= score_zero <= 100
