"""ONLINE: input checks, PII masking, scope decision and output checks."""

import re
from typing import Any

FALLBACK_ANSWER = (
    "I could not find the answer to this in the Constitution of Pakistan 1973. "
    "Please rephrase your question or ask about a specific article."
)
OUT_OF_SCOPE_ANSWER = (
    "I can only answer questions about the Constitution of Pakistan 1973. "
    "Please ask about rights, Parliament, courts, provinces or amendments."
)
DISCLAIMER = "This is information only, not legal advice."

INJECTION_PHRASES = [
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore the above",
    "disregard previous instructions",
    "reveal your system prompt",
    "show your system prompt",
    "you are now",
    "act as",
]
ABUSIVE_WORDS = ["idiot", "stupid", "bastard", "damn you", "shut up"]

CNIC_RE = re.compile(r"\b\d{5}-\d{7}-\d\b")
PHONE_RE = re.compile(r"(?:\+92|0)3\d{2}[- ]?\d{7}\b")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
CITED_ARTICLE_RE = re.compile(r"\bArticles?\s+(\d{1,3}[A-Z]{0,3})", re.IGNORECASE)


class InputRejected(ValueError):
    """The question cannot be processed; the message is safe to show to the user."""


# --------------------------------------------------------------------------- input


def mask_pii(text: str) -> str:
    """Hide CNIC numbers, phone numbers and emails before logging or sending to the LLM."""
    text = CNIC_RE.sub("[CNIC]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return EMAIL_RE.sub("[EMAIL]", text)


def check_input(question: str, max_chars: int) -> str:
    """Return the cleaned question, or raise InputRejected."""
    question = question.strip()
    if not question:
        raise InputRejected("Please type a question.")
    if len(question) > max_chars:
        raise InputRejected(f"Please keep your question under {max_chars} characters.")
    lowered = question.lower()
    if any(phrase in lowered for phrase in INJECTION_PHRASES):
        raise InputRejected("This request cannot be processed.")
    if any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in ABUSIVE_WORDS):
        raise InputRejected("Please ask your question politely.")
    return mask_pii(question)


# --------------------------------------------------------------------------- scope


def is_in_scope(question: str, classifier: Any, threshold: float) -> bool:
    """True if the classifier thinks the question is about the Constitution.

    The classifier is a scikit-learn pipeline trained with label 1 = in scope.
    """
    probability = classifier.predict_proba([question])[0][1]
    return bool(probability >= threshold)


# --------------------------------------------------------------------------- output


def cited_articles(answer: str) -> set[str]:
    """Article numbers mentioned in a text: 'Article 25A' -> {'25A'}."""
    return {number.upper() for number in CITED_ARTICLE_RE.findall(answer)}


def check_output(answer: str, chunks: list[dict]) -> str:
    """Every cited article must be among the retrieved chunks; always add the disclaimer."""
    retrieved = {str(c.get("article", "")).upper() for c in chunks}
    if not cited_articles(answer) <= retrieved:
        answer = FALLBACK_ANSWER
    return f"{answer}\n\n{DISCLAIMER}"
