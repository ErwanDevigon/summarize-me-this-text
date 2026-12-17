"""Optional thematic focus for summaries + filename keywords."""

from __future__ import annotations

import re
import sys

import requests

STOPWORDS = {
    "a",
    "an",
    "and",
    "au",
    "aux",
    "avec",
    "ce",
    "ces",
    "cet",
    "cette",
    "dans",
    "de",
    "des",
    "du",
    "en",
    "et",
    "for",
    "in",
    "l",
    "la",
    "le",
    "les",
    "of",
    "on",
    "or",
    "ou",
    "par",
    "pour",
    "sur",
    "the",
    "to",
    "un",
    "une",
    "with",
}


def normalize_focus(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = " ".join(text.strip().split())
    return cleaned or None


def sanitize_label(label: str, max_words: int = 3) -> str:
    """Keep 1–3 filename-safe words from a free-form label."""
    raw = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+", label or "", flags=re.UNICODE)
    words = raw[:max_words] if raw else []
    cleaned = " ".join(words)
    cleaned = re.sub(r'[\\/:*?"<>|]', "", cleaned).strip()
    return cleaned or "focus"


def theme_keywords(focus: str, max_words: int = 3) -> str:
    """
    Local fallback: build a short 1–3 word label from a focus phrase.
    Example: "impact de l'IA sur le travail" → "impact IA travail"
    """
    focus = normalize_focus(focus) or ""
    raw = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+", focus, flags=re.UNICODE)
    words: list[str] = []
    for token in raw:
        lower = token.lower()
        if lower in STOPWORDS or len(lower) <= 1:
            continue
        if token.isupper() or lower in {"ia", "ai", "llm", "cto", "ceo"}:
            words.append(token.upper() if lower in {"ia", "ai"} else token.upper())
        else:
            words.append(token)
        if len(words) >= max_words:
            break
    if not words:
        words = raw[:max_words] or ["focus"]
    return sanitize_label(" ".join(words), max_words=max_words)


def suggest_focus_label(
    focus: str,
    *,
    base_url: str,
    language: str = "fr",
    timeout: float = 60.0,
) -> str:
    """
    Ask the local LLM for 1–3 filename keywords describing the focus.
    Falls back to theme_keywords() if the API call fails.
    """
    focus = normalize_focus(focus) or ""
    if not focus:
        return "focus"

    lang_name = "French" if language == "fr" else "English"
    prompt = f"""You invent a short filename label for a focused summary.

Focus theme: {focus}
Language for the label words: {lang_name}

Rules:
- Reply with ONLY 1 to 3 keywords
- No sentence, no punctuation, no quotes, no explanation
- Prefer concrete topical words (nouns / acronyms)
- Separate words with a single space

Keywords:"""

    url = base_url.rstrip("/") + "/chat/completions"
    try:
        response = requests.post(
            url,
            json={
                "model": "local-model",
                "messages": [
                    {
                        "role": "system",
                        "content": "You output only short filename keywords.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "max_tokens": 24,
            },
            timeout=timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}")
        raw = response.json()["choices"][0]["message"]["content"].strip()
        # Take first line only; models sometimes add fluff
        raw = raw.splitlines()[0].strip().strip("\"'`")
        label = sanitize_label(raw)
        if label and label != "focus":
            return label
    except Exception:
        pass

    return theme_keywords(focus)


def ask_focus_theme(prefilled: str | None = None) -> str | None:
    """
    Ask interactively for a focus theme.
    Empty Enter → None (classic full summary).
    If prefilled is set, return it without asking.
    """
    prefilled = normalize_focus(prefilled)
    if prefilled:
        return prefilled
    if not sys.stdin.isatty():
        return None

    print(
        "\n🎯 If you want to Focus on a particular point, write it here. "
        "(Optional — Enter alone = no focus / broad summaries)"
    )
    try:
        answer = input("> ").strip()
    except EOFError:
        return None
    return normalize_focus(answer)
