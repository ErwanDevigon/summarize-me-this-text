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
            return response.json()["choices"][0]["message"]["content"].strip()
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
    ) -> None:
        """Save each summary to its own Markdown file."""
        for style, content in summaries.items():
            mid = f" - {focus_label}" if focus_label else ""
            file_path = (
                output_path
                / f"{title}{mid} - {style.capitalize()} Summary ({language}).md"
            )
            focus_line = f"**Focus:** {focus}\n" if focus else ""
            header = f"""# Summary: {title}

**Style:** {style}
**Language:** {language}
{focus_line}**Source:** {source_file}

---

"""
            file_path.write_text(header + content, encoding="utf-8")
            print(f"   ✅ Saved: {file_path.name}")
