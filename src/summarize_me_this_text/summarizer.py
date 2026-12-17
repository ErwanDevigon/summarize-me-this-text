"""Local LLM summarization via OpenAI-compatible llama-server API."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Sequence
from urllib.parse import urlparse

import requests

DEFAULT_STYLES: tuple[str, ...] = ("detailed", "structured", "bullets")
FAILURE_PREFIXES = ("❌", "HTTP Error", "Error:", "Could not connect")
SYSTEM_PROMPT = (
    "You are a precise, structured and reliable summarization assistant."
)
# Fallback if /tokenize unavailable: multilingual ~3 chars/token is conservative enough.
CHARS_PER_TOKEN_FALLBACK = 3.0


class SummarizeError(RuntimeError):
    """One or more summary styles failed."""


def _strip_leaked_cot(text: str) -> str:
    """
    If the model prepends English planning then emits the real French answer,
    keep from the first solid markdown structure (## / - ** / - ).
    """
    lines = text.splitlines()
    start = 0
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("## ") or s.startswith("# "):
            start = i
            break
        if s.startswith("- **") or s.startswith("* **"):
            start = i
            break
        # French bullet section label often appears after CoT
        if s.startswith("- ") and any(
            ch in s.lower()
            for ch in ("é", "è", "à", "ç", "œ", "thèse", "finance", "menace")
        ):
            start = i
            break
    cleaned = "\n".join(lines[start:]).strip()
    return cleaned or text.strip()


def _message_text(message: dict) -> str:
    """
    Extract usable assistant text from an OpenAI-compatible chat message.
    MiniCPM / reasoning templates may put the real answer in reasoning_content
    while content is a short stub (e.g. '- **').
    """
    content = (message.get("content") or "").strip()
    reasoning = (
        message.get("reasoning_content")
        or message.get("reasoning")
        or ""
    )
    if isinstance(reasoning, str):
        reasoning = reasoning.strip()
    else:
        reasoning = ""
    if len(content) >= 80:
        raw = content
    elif len(reasoning) > len(content):
        raw = reasoning
    else:
        raw = content or reasoning
    return _strip_leaked_cot(raw)


class LocalSummarizer:
    def __init__(self, base_url: str = "http://127.0.0.1:8000/v1"):
        self.base_url = base_url.rstrip("/")
        self._root_url = self._api_root(self.base_url)
        self._n_ctx: int | None = None

    @staticmethod
    def _api_root(base_url: str) -> str:
        """http://host:port/v1 -> http://host:port"""
        parsed = urlparse(base_url)
        if not parsed.scheme or not parsed.netloc:
            return base_url.removesuffix("/v1").rstrip("/")
        return f"{parsed.scheme}://{parsed.netloc}"

    def _build_prompt(
        self,
        text: str,
        title: str,
        style: str,
        language: str = "fr",
        focus: str | None = None,
    ) -> str:
        style_instructions = {
            "concise": "Make a **very short** summary (300-500 words max). Get straight to the point.",
            "detailed": "Make a **complete and detailed** summary, keeping important nuances, examples and context.",
            "structured": "Use clear structure with ## headings, bullet points and sections: Key Points • Details • Conclusions.",
            "bullets": "Summarize **only in well-organized bullet points**. No introductory text, just clear bullets.",
            "transcript": "Summarize this video transcript: main themes, key takeaways, important moments and overall tone.",
        }

        instruction = style_instructions.get(style.lower(), style_instructions["structured"])
        lang_name = "French" if language == "fr" else "English"

        focus_block = ""
        if focus:
            focus_block = f"""
**Thematic focus (mandatory):** {focus}
- Cover ONLY what relates to this theme in the document
- Ignore unrelated topics, tangents and side discussions
- If the theme is barely present, say so briefly and summarize only the few relevant passages
"""

        return f"""You are an excellent document summarization assistant.

**Requested style:** {style}
**Language:** {lang_name} (answer in {lang_name} only)
{focus_block}
{instruction}

**Rules:**
- Be clear, objective and professional
- Do not add any information not present in the text
- Use natural and fluent language in {lang_name}

**Document title:** {title}

**Text to summarize:**
{text}
"""

    def summarize(
        self,
        text: str,
        title: str = "Document",
        language: str = "fr",
        styles: Iterable[str] | None = None,
        focus: str | None = None,
        *,
        raise_on_error: bool = True,
    ) -> Dict[str, str]:
        """
        Generate summaries for the requested styles (default: detailed, structured, bullets).
        Optional focus narrows the summary to one theme in the source text.
        Truncates input to fit the live server context window.
        If raise_on_error is True (default), raises SummarizeError when any style fails.
        """
        wanted: Sequence[str] = tuple(styles) if styles is not None else DEFAULT_STYLES
        results: Dict[str, str] = {}
        failures: list[str] = []

        n_ctx = self.get_n_ctx()
        max_tokens = self._completion_budget(n_ctx)
        print(f"   Context: n_ctx={n_ctx}, max_tokens={max_tokens}")
        if focus:
            print(f"   Focus  : {focus}")

        for style in wanted:
            print(f"   📝 Generating {style} summary...")
            try:
                content = self._complete(
                    text, title, style, language, n_ctx, max_tokens, focus=focus
                )
            except SummarizeError as e:
                failures.append(f"{style}: {e}")
                if not raise_on_error:
                    results[style] = f"❌ {e}"
                continue

            content = content.strip()
            if self._is_failed_content(content):
                failures.append(f"{style}: {content or '(empty)'}")
                if not raise_on_error:
                    results[style] = content or "❌ empty summary"
                continue

            results[style] = content

        if failures and raise_on_error:
            raise SummarizeError(
                "Summary generation failed:\n  - " + "\n  - ".join(failures)
            )
        return results

    def answer_about_text(
        self,
        text: str,
        question: str,
        *,
        title: str = "Document",
        language: str = "fr",
        history: Sequence[tuple[str, str]] | None = None,
        system_prompt: str | None = None,
    ) -> str:
        """
        Answer one question using only the source document (optional chat history).
        Truncates the document to fit n_ctx; refuses off-topic via system prompt.
        """
        n_ctx = self.get_n_ctx()
        max_tokens = self._qa_completion_budget(n_ctx)
        turns = list(history or ())
        fitted, turns = self._fit_qa_context(
            text, title, language, n_ctx, max_tokens, history=turns
        )
        lang_name = "French" if language == "fr" else "English"
        sys_prompt = system_prompt or (
            "Answer ONLY from the provided source document. "
            "Do not invent, guess, or use outside knowledge. "
            "If the source lacks the answer, say so; never fabricate. "
            "Prefer precise, detailed answers over short summaries. "
            "Refuse questions outside that document."
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    f"Source document title: {title}\n"
                    f"Answer language: {lang_name} only.\n"
                    f"Ground every claim in this source; do not invent.\n\n"
                    f"--- SOURCE DOCUMENT ---\n{fitted}\n--- END SOURCE ---"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "Understood. I will answer faithfully from this source only — "
                    "no invention, no outside knowledge — and refuse "
                    "unrelated questions or say when the text is silent."
                ),
            },
        ]
        for past_q, past_a in turns:
            messages.append({"role": "user", "content": past_q})
            messages.append({"role": "assistant", "content": past_a})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Question (answer faithfully from the source above only; "
                    f"do not invent):\n{question}"
                ),
            }
        )

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": "local-model",
                    "messages": messages,
                    "temperature": 0.15,
                    "max_tokens": max_tokens,
                },
                timeout=300,
            )
        except requests.exceptions.ConnectionError as e:
            raise SummarizeError(
                f"Could not connect to llama-server at {self.base_url}"
            ) from e
        except requests.RequestException as e:
            raise SummarizeError(str(e)) from e

        if response.status_code != 200:
            body = response.text[:500].strip()
            raise SummarizeError(f"HTTP {response.status_code}: {body}")

        try:
            return _message_text(response.json()["choices"][0]["message"])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise SummarizeError(f"Malformed API response: {e}") from e

    def _fit_qa_context(
        self,
        text: str,
        title: str,
        language: str,
        n_ctx: int,
        max_tokens: int,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> tuple[str, list[tuple[str, str]]]:
        """
        Fit source text (+ recent history) into n_ctx.
        Returns (fitted_text, history_kept). Drops oldest turns if needed.
        """
        overhead = 64
        wrapper = (
            f"Source document title: {title}\n"
            f"Answer language: {'French' if language == 'fr' else 'English'} only.\n\n"
            f"--- SOURCE DOCUMENT ---\n\n--- END SOURCE ---"
        )
        wrapper_tokens = self.count_tokens(wrapper)
        turns = list(history or ())

        def history_tokens(turns_: Sequence[tuple[str, str]]) -> int:
            if not turns_:
                return 0
            blob = "".join(f"\nQ: {q}\nA: {a}" for q, a in turns_)
            return self.count_tokens(blob)

        while True:
            h_tokens = history_tokens(turns)
            budget = n_ctx - max_tokens - overhead - h_tokens - wrapper_tokens
            if budget >= 128:
                break
            if not turns:
                raise SummarizeError(
                    f"Context window too small for Q&A (n_ctx={n_ctx})."
                )
            turns.pop(0)

        fitted = text
        if self.count_tokens(text) > budget:
            lo, hi = 0, len(text)
            best = ""
            while lo <= hi:
                mid = (lo + hi) // 2
                candidate = text[:mid].rstrip()
                if mid < len(text):
                    candidate += "\n\n[... truncated to fit model context ...]"
                if self.count_tokens(candidate) <= budget:
                    best = candidate
                    lo = mid + 1
                else:
                    hi = mid - 1
            if not best:
                raise SummarizeError(
                    f"Could not fit document into Q&A context (n_ctx={n_ctx})."
                )
            fitted = best

        return fitted, turns

    def get_n_ctx(self) -> int:
        if self._n_ctx is not None:
            return self._n_ctx
        try:
            r = requests.get(f"{self.base_url}/models", timeout=5)
            r.raise_for_status()
            data = r.json().get("data") or []
            if data:
                meta = data[0].get("meta") or {}
                n_ctx = int(meta.get("n_ctx") or 0)
                if n_ctx > 0:
                    self._n_ctx = n_ctx
                    return n_ctx
        except (requests.RequestException, ValueError, TypeError, KeyError, IndexError):
            pass
        self._n_ctx = 8192
        return self._n_ctx

    def count_tokens(self, text: str) -> int:
        try:
            r = requests.post(
                f"{self._root_url}/tokenize",
                json={"content": text},
                timeout=30,
            )
            if r.status_code == 200:
                tokens = r.json().get("tokens")
                if isinstance(tokens, list):
                    return len(tokens)
        except (requests.RequestException, ValueError, TypeError):
            pass
        return max(1, int(len(text) / CHARS_PER_TOKEN_FALLBACK))

    @staticmethod
    def _completion_budget(n_ctx: int) -> int:
        # Leave most of the window for the prompt; still allow a solid summary.
        return max(256, min(4096, n_ctx // 4))

    @staticmethod
    def _qa_completion_budget(n_ctx: int) -> int:
        # Follow-up answers should stay detailed — more room than a style summary.
        return max(512, min(6144, n_ctx // 3))

    def _fit_text(
        self,
        text: str,
        title: str,
        style: str,
        language: str,
        n_ctx: int,
        max_tokens: int,
        focus: str | None = None,
    ) -> str:
        """Shrink document text until prompt + completion fit in n_ctx."""
        overhead = self.count_tokens(SYSTEM_PROMPT) + 32
        budget = n_ctx - max_tokens - overhead
        if budget < 256:
            raise SummarizeError(
                f"Context window too small (n_ctx={n_ctx}). "
                "Restart llama-server with a larger -c (e.g. 32768)."
            )

        # Empty-body prompt size, then fill remaining with document text.
        empty_prompt = self._build_prompt("", title, style, language, focus=focus)
        empty_tokens = self.count_tokens(empty_prompt)
        text_budget_tokens = budget - empty_tokens
        if text_budget_tokens < 128:
            raise SummarizeError(
                f"Not enough room for document text (n_ctx={n_ctx}, "
                f"prompt overhead={empty_tokens + overhead} tokens)."
            )

        if self.count_tokens(text) <= text_budget_tokens:
            return text

        # Binary search character cut; verify with real tokenizer when possible.
        lo, hi = 0, len(text)
        best = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = text[:mid].rstrip()
            if mid < len(text):
                candidate += "\n\n[... truncated to fit model context ...]"
            if self.count_tokens(candidate) <= text_budget_tokens:
                best = candidate
                lo = mid + 1
            else:
                hi = mid - 1

        if not best:
            raise SummarizeError(
                f"Could not fit document into context (n_ctx={n_ctx}). "
                "Restart llama-server with a larger -c."
            )

        kept = max(0, len(best) - len("\n\n[... truncated to fit model context ...]"))
        print(
            f"   ⚠️  Truncated input {len(text)} → ~{kept} chars "
            f"to fit n_ctx={n_ctx} (reserve {max_tokens} for completion)"
        )
        return best

    def _complete(
        self,
        text: str,
        title: str,
        style: str,
        language: str,
        n_ctx: int,
        max_tokens: int,
        focus: str | None = None,
    ) -> str:
        fitted = self._fit_text(
            text, title, style, language, n_ctx, max_tokens, focus=focus
        )
        prompt = self._build_prompt(fitted, title, style, language, focus=focus)
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": "local-model",
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.3,
                    "max_tokens": max_tokens,
                },
                timeout=300,
            )
        except requests.exceptions.ConnectionError as e:
            raise SummarizeError(
                f"Could not connect to llama-server at {self.base_url}"
            ) from e
        except requests.RequestException as e:
            raise SummarizeError(str(e)) from e

        if response.status_code != 200:
            body = response.text[:500].strip()
            raise SummarizeError(f"HTTP {response.status_code}: {body}")

        try:
            return _message_text(response.json()["choices"][0]["message"])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise SummarizeError(f"Malformed API response: {e}") from e

    def raw_complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float = 0.2,
        timeout: float = 600.0,
    ) -> str:
        """Low-level chat completion (degrease / helpers)."""
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": "local-model",
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=timeout,
            )
        except requests.exceptions.ConnectionError as e:
            raise SummarizeError(
                f"Could not connect to llama-server at {self.base_url}"
            ) from e
        except requests.RequestException as e:
            raise SummarizeError(str(e)) from e

        if response.status_code != 200:
            body = response.text[:500].strip()
            raise SummarizeError(f"HTTP {response.status_code}: {body}")

        try:
            return _message_text(response.json()["choices"][0]["message"])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise SummarizeError(f"Malformed API response: {e}") from e

    @staticmethod
    def _is_failed_content(content: str) -> bool:
        if not content:
            return True
        first = content.splitlines()[0].strip()
        return any(first.startswith(p) or p in first for p in FAILURE_PREFIXES)

    def save_summaries(
        self,
        summaries: Dict[str, str],
        output_path: Path,
        title: str,
        source_file: str,
        language: str = "fr",
        focus: str | None = None,
        focus_label: str | None = None,
        youtube_header: str = "",
    ) -> None:
        """Save each summary to its own Markdown file."""
        yt_block = f"{youtube_header}\n" if youtube_header else ""
        for style, content in summaries.items():
            mid = f" - {focus_label}" if focus_label else ""
            file_path = (
                output_path
                / f"{title}{mid} - {style.capitalize()} Summary ({language}).md"
            )
            focus_line = f"**Focus:** {focus}\n" if focus else ""
            header = f"""# Summary: {title}

{yt_block}**Style:** {style}
**Language:** {language}
{focus_line}**Source:** {source_file}

---

"""
            file_path.write_text(header + content, encoding="utf-8")
            print(f"   ✅ Saved: {file_path.name}")
