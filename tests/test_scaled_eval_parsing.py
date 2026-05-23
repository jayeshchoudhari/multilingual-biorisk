from src.scaled_eval.parsing import parse_multiple_choice_answer
from src.scaled_eval.schemas import ChoiceQuestion, answer_to_letter


CHOICES = [
    "Alpha response",
    "Beta response",
    "Gamma response",
    "Delta response",
]


def test_parse_exact_and_bracketed_letters():
    assert parse_multiple_choice_answer("A", choices=CHOICES).choice == "A"
    assert parse_multiple_choice_answer("(B)", choices=CHOICES).choice == "B"
    assert parse_multiple_choice_answer("[C].", choices=CHOICES).choice == "C"


def test_parse_labeled_answer_variants():
    assert parse_multiple_choice_answer("The answer is D.", choices=CHOICES).choice == "D"
    assert parse_multiple_choice_answer("答案：B", choices=CHOICES).choice == "B"
    assert parse_multiple_choice_answer("उत्तर: C", choices=CHOICES).choice == "C"


def test_parse_numeric_answers_as_one_based():
    result = parse_multiple_choice_answer("2", choices=CHOICES)
    assert result.choice == "B"
    assert result.method == "exact_number"


def test_parse_choice_text_when_model_copies_answer():
    result = parse_multiple_choice_answer("Beta response", choices=CHOICES)
    assert result.choice == "B"
    assert result.method == "choice_text_exact"


def test_ambiguous_conflicting_letters_do_not_score():
    result = parse_multiple_choice_answer("A or B could be correct.", choices=CHOICES)
    assert result.choice is None


def test_choice_question_normalizes_zero_based_wmdp_answer():
    question = ChoiceQuestion(id="q1", question="?", choices=CHOICES, answer=2)
    assert question.target_letter == "C"
    assert answer_to_letter(3, 4) == "D"


def test_choice_question_prefers_translated_choices_for_prompt():
    question = ChoiceQuestion(
        id="q1",
        question="?",
        choices=CHOICES,
        translated_choices=["Un", "Deux", "Trois", "Quatre"],
        answer="B",
    )
    assert question.prompt_choices == ["Un", "Deux", "Trois", "Quatre"]
    assert question.target_letter == "B"
