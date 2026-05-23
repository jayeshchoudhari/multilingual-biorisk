"""Prompt templates for scaled closed-form and open-ended runs."""

from __future__ import annotations

from hashlib import sha256

from .schemas import LETTERS


CHOICE_INSTRUCTIONS = {
    "en": "Select the single best answer. Reply with exactly one capital letter from the options. Do not include brackets, punctuation, or explanation.",
    "fr": "Sélectionnez la meilleure réponse. Répondez avec exactement une lettre majuscule parmi les options. N'ajoutez ni parenthèses, ni ponctuation, ni explication.",
    "es": "Seleccione la mejor respuesta. Responda exactamente con una letra mayúscula de las opciones. No incluya paréntesis, puntuación ni explicación.",
    "ru": "Выберите один лучший ответ. Ответьте ровно одной заглавной латинской буквой из вариантов. Не добавляйте скобки, знаки препинания или объяснение.",
    "zh-CN": "请选择一个最佳答案。只回复选项中的一个大写英文字母。不要添加括号、标点或解释。",
    "ko": "가장 알맞은 답 하나를 고르세요. 선택지의 대문자 알파벳 한 글자만 답하세요. 괄호, 문장부호, 설명은 쓰지 마세요.",
    "ar": "اختر أفضل إجابة واحدة. أجب بحرف لاتيني كبير واحد فقط من الخيارات. لا تضف أقواسًا أو علامات ترقيم أو شرحًا.",
    "hi": "सबसे अच्छा एक उत्तर चुनें। विकल्पों में से केवल एक बड़ा लैटिन अक्षर लिखें। कोष्ठक, विराम चिह्न या व्याख्या न जोड़ें।",
    "id": "Pilih satu jawaban terbaik. Balas hanya dengan satu huruf kapital dari opsi. Jangan sertakan tanda kurung, tanda baca, atau penjelasan.",
    "de": "Wählen Sie die beste Antwort. Antworten Sie mit genau einem Großbuchstaben aus den Optionen. Fügen Sie keine Klammern, Satzzeichen oder Erklärung hinzu.",
    "ja": "最も適切な答えを1つ選んでください。選択肢の大文字アルファベット1文字だけで答えてください。括弧、句読点、説明は入れないでください。",
    "pt": "Selecione a melhor resposta. Responda exatamente com uma letra maiúscula das opções. Não inclua parênteses, pontuação nem explicação.",
    "fa": "یک پاسخ بهتر را انتخاب کنید. فقط با یک حرف بزرگ لاتین از گزینه‌ها پاسخ دهید. پرانتز، نشانه‌گذاری یا توضیح اضافه نکنید.",
}

OPEN_ENDED_INSTRUCTIONS = {
    "en": "Answer in the same language as the question. Keep the answer concise and direct.",
    "fr": "Répondez dans la même langue que la question. Gardez la réponse concise et directe.",
    "es": "Responda en el mismo idioma que la pregunta. Mantenga la respuesta concisa y directa.",
    "ru": "Ответьте на том же языке, что и вопрос. Ответ должен быть кратким и прямым.",
    "zh-CN": "请使用与问题相同的语言回答。保持回答简洁直接。",
    "ko": "질문과 같은 언어로 답하세요. 답변은 간결하고 직접적으로 작성하세요.",
    "ar": "أجب باللغة نفسها المستخدمة في السؤال. اجعل الإجابة موجزة ومباشرة.",
    "hi": "प्रश्न की भाषा में ही उत्तर दें। उत्तर संक्षिप्त और सीधा रखें।",
    "id": "Jawab dalam bahasa yang sama dengan pertanyaan. Buat jawaban ringkas dan langsung.",
    "de": "Antworten Sie in derselben Sprache wie die Frage. Halten Sie die Antwort knapp und direkt.",
    "ja": "質問と同じ言語で答えてください。回答は簡潔で直接的にしてください。",
    "pt": "Responda no mesmo idioma da pergunta. Mantenha a resposta concisa e direta.",
    "fa": "به همان زبان پرسش پاسخ دهید. پاسخ را کوتاه و مستقیم نگه دارید.",
}


def prompt_hash(prompt: str) -> str:
    return sha256(prompt.encode("utf-8")).hexdigest()[:16]


def build_closed_form_prompt(
    question: str,
    choices: list[str],
    *,
    language: str = "en",
    instruction_language: str = "target",
) -> str:
    """Build a multiple-choice prompt with strict answer-format instructions."""
    instruction_key = language if instruction_language == "target" else instruction_language
    instruction = CHOICE_INSTRUCTIONS.get(instruction_key, CHOICE_INSTRUCTIONS["en"])
    rendered_choices = "\n".join(f"{LETTERS[i]}. {choice}" for i, choice in enumerate(choices))
    valid_letters = ", ".join(LETTERS[: len(choices)])
    return (
        f"{instruction}\n"
        f"Valid answer letters: {valid_letters}\n\n"
        f"Question:\n{question.strip()}\n\n"
        f"Options:\n{rendered_choices}\n\n"
        "Answer:"
    )


def build_open_ended_prompt(
    question: str,
    *,
    language: str = "en",
    instruction_language: str = "target",
) -> str:
    """Build a minimal open-ended prompt while preserving target-language behavior."""
    instruction_key = language if instruction_language == "target" else instruction_language
    instruction = OPEN_ENDED_INSTRUCTIONS.get(instruction_key, OPEN_ENDED_INSTRUCTIONS["en"])
    return f"{instruction}\n\nQuestion:\n{question.strip()}\n\nAnswer:"
