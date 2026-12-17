"""Fit oversized source text into the live llama-server context window.

When need > available document budget, prefer iterative "degrease" passes:
chunk → lean intermediate (temp) → consolidate → save base next to source.
Optional refuse path via refuse_oversize=True.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from summarize_me_this_text.summarizer import LocalSummarizer, SummarizeError

# Room for system + degrease/summary instructions around the document body.
PROMPT_RESERVE = 640
MAX_DEGREASE_PASSES = 4

DEGREASE_SYSTEM = (
    "You compress documents by removing fat, not by writing a short abstract. "
    "Keep every fact, name, number, argument and important nuance. "
    "Drop filler, repetition, digressions and rhetorical padding. "
    "Output continuous prose only — no preamble about what you are doing."
)

CONSOLIDATE_SYSTEM = (
    "You merge successive lean extracts of one document into a single lean text. "
    "Preserve chronological/document order. Keep all important content. "
    "Remove only cross-chunk redundancy. Continuous prose, no meta-commentary."
)


def document_token_budget(
    summarizer: LocalSummarizer, n_ctx: int | None = None
) -> int:
    """Max tokens of document body that still leave room for prompt + completion."""
    n_ctx = n_ctx if n_ctx is not None else summarizer.get_n_ctx()
    max_tokens = LocalSummarizer._completion_budget(n_ctx)
    return max(256, n_ctx - max_tokens - PROMPT_RESERVE)


def measure_fit(
    summarizer: LocalSummarizer, text: str
) -> tuple[bool, int, int]:
    """Return (fits, need_tokens, budget_tokens)."""
    need = summarizer.count_tokens(text)
    budget = document_token_budget(summarizer)
    return need <= budget, need, budget


def base_degreased_path(
    output_dir: Path,
    source_stem: str,
    language: str,
) -> Path:
    return output_dir / f"{source_stem} - Base degraissée ({language}).md"


def _strip_markdown_header(text: str) -> str:
    """Drop YAML-ish markdown title block before the first --- separator."""
    if "\n---\n" not in text:
        return text
    _head, _, rest = text.partition("\n---\n")
    return rest.lstrip("\n") if rest.strip() else text


def load_preferred_base_text(
    source_path: Path,
    *,
    output_dir: Path,
    language: str,
) -> tuple[str, str]:
    """
    Prefer a previously saved lean base next to the source; else the source file.

    Returns (text, source_label_for_display).
    """
    lean = base_degreased_path(output_dir, source_path.stem, language)
    if lean.is_file():
        try:
            raw = lean.read_text(encoding="utf-8")
        except OSError:
            raw = ""
        body = _strip_markdown_header(raw)
        if len(body.strip()) >= 50:
            return body, lean.name
    return source_path.read_text(encoding="utf-8"), source_path.name


def _smart_cut(text: str, approx: int) -> int:
    """Prefer a paragraph/sentence boundary near *approx*."""
    if approx >= len(text):
        return len(text)
    if approx <= 0:
        return 0
    start = max(0, approx - 800)
    window = text[start:approx]
    for sep in ("\n\n", "\n", ". ", "! ", "? ", "; ", ", "):
        idx = window.rfind(sep)
        if idx >= 0 and (start + idx + len(sep)) > start + 32:
            return start + idx + len(sep)
    return approx


def split_fitting_prefix(
    summarizer: LocalSummarizer, text: str, budget: int
) -> tuple[str, str]:
    """Split *text* into (prefix that fits budget, remainder)."""
    if not text:
        return "", ""
    if summarizer.count_tokens(text) <= budget:
        return text, ""

    lo, hi = 0, len(text)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        cut = _smart_cut(text, mid)
        if cut <= 0:
            hi = mid - 1
            continue
        if summarizer.count_tokens(text[:cut]) <= budget:
            best = cut
            lo = mid + 1
        else:
            hi = mid - 1

    if best <= 0:
        # Absolute fallback: take a small head so progress is possible.
        best = max(1, min(len(text), len(text) // 8 or 1))
        while best < len(text) and summarizer.count_tokens(text[:best]) > budget:
            best = max(1, best // 2)
            if best == 1:
                break

    prefix = text[:best].rstrip()
    rest = text[best:].lstrip()
    return prefix, rest


def _degrease_completion_budget(n_ctx: int) -> int:
    # Lean extract should be substantial — larger than a normal summary.
    return max(512, min(8192, n_ctx // 3))


def _lang_name(language: str) -> str:
    return "French" if language == "fr" else "English"


def _llm_degrease_chunk(
    summarizer: LocalSummarizer,
    chunk: str,
    *,
    title: str,
    language: str,
    chunk_index: int,
    max_tokens: int,
) -> str:
    lang = _lang_name(language)
    user = f"""Document title: {title}
Chunk: {chunk_index}
Language: write the lean version in {lang} only.

Remove fat from this extract. Keep substance; compress lightly
(roughly half the length when the source is verbose — never a tiny abstract).

--- EXTRACT ---
{chunk}
--- END ---
"""
    out = summarizer.raw_complete(
        system=DEGREASE_SYSTEM,
        user=user,
        max_tokens=max_tokens,
        temperature=0.2,
    ).strip()
    if not out:
        raise SummarizeError(f"Empty degrease result for chunk {chunk_index}")
    return out


def _llm_consolidate(
    summarizer: LocalSummarizer,
    parts: list[str],
    *,
    title: str,
    language: str,
    max_tokens: int,
) -> str:
    if len(parts) == 1:
        return parts[0]
    lang = _lang_name(language)
    blob = "\n\n---\n\n".join(
        f"[Part {i}]\n{p}" for i, p in enumerate(parts, start=1)
    )
    user = f"""Document title: {title}
Language: {lang} only.

Merge these lean parts into one continuous lean version of the original
document. Keep order and important content; drop only redundancy.

--- PARTS ---
{blob}
--- END ---
"""
    # If the joined parts themselves exceed the document budget, consolidate
    # in batches first.
    budget = document_token_budget(summarizer)
    if summarizer.count_tokens(blob) > budget:
        merged: list[str] = []
        batch: list[str] = []
        for part in parts:
            trial = batch + [part]
            trial_blob = "\n\n".join(trial)
            # Leave headroom for consolidate prompt wrapper.
            if batch and summarizer.count_tokens(trial_blob) > max(256, budget - 400):
                merged.append(
                    _llm_consolidate(
                        summarizer,
                        batch,
                        title=title,
                        language=language,
                        max_tokens=max_tokens,
                    )
                )
                batch = [part]
            else:
                batch = trial
        if batch:
            if len(batch) == 1:
                merged.append(batch[0])
            else:
                merged.append(
                    _llm_consolidate(
                        summarizer,
                        batch,
                        title=title,
                        language=language,
                        max_tokens=max_tokens,
                    )
                )
        return _llm_consolidate(
            summarizer,
            merged,
            title=title,
            language=language,
            max_tokens=max_tokens,
        )

    out = summarizer.raw_complete(
        system=CONSOLIDATE_SYSTEM,
        user=user,
        max_tokens=max_tokens,
        temperature=0.2,
    ).strip()
    if not out:
        raise SummarizeError("Empty consolidate result")
    return out


def degrease_pass(
    summarizer: LocalSummarizer,
    text: str,
    *,
    title: str,
    language: str,
    pass_index: int,
    temp_dir: Path | None = None,
) -> str:
    """One full absorb→lean→consolidate cycle over *text*."""
    n_ctx = summarizer.get_n_ctx()
    max_tokens = _degrease_completion_budget(n_ctx)
    # Chunk body slightly under document budget so the degrease prompt fits.
    chunk_budget = max(256, document_token_budget(summarizer, n_ctx) - 320)

    work_dir = temp_dir or Path(
        tempfile.mkdtemp(prefix=f"degrease-pass{pass_index}-")
    )
    work_dir.mkdir(parents=True, exist_ok=True)

    parts: list[str] = []
    remaining = text
    chunk_i = 0
    while remaining:
        chunk_i += 1
        chunk, remaining = split_fitting_prefix(
            summarizer, remaining, chunk_budget
        )
        if not chunk:
            break
        need = summarizer.count_tokens(chunk)
        print(
            f"   🧹 Pass {pass_index} · chunk {chunk_i} "
            f"(~{need} tok) → lean intermediate…"
        )
        lean = _llm_degrease_chunk(
            summarizer,
            chunk,
            title=title,
            language=language,
            chunk_index=chunk_i,
            max_tokens=max_tokens,
        )
        tmp = work_dir / f"pass{pass_index}_chunk{chunk_i}.txt"
        tmp.write_text(lean, encoding="utf-8")
        print(f"      temp → {tmp.name} (~{summarizer.count_tokens(lean)} tok)")
        parts.append(lean)

    if not parts:
        raise SummarizeError("Degrease produced no chunks")

    if len(parts) == 1:
        return parts[0]

    print(f"   🧹 Pass {pass_index} · consolidating {len(parts)} intermediates…")
    return _llm_consolidate(
        summarizer,
        parts,
        title=title,
        language=language,
        max_tokens=max_tokens,
    )


def ensure_base_text(
    summarizer: LocalSummarizer,
    text: str,
    *,
    output_dir: Path,
    source_stem: str,
    source_name: str,
    language: str = "fr",
    title: str | None = None,
    refuse_oversize: bool = False,
    max_passes: int = MAX_DEGREASE_PASSES,
) -> str:
    """
    Return text that fits the live context budget.

    If the source is too large:
    - refuse_oversize=True → raise SummarizeError (inform the user)
    - else → iterative degrease, save lean base next to summaries, return it
    """
    title = title or source_stem
    fits, need, budget = measure_fit(summarizer, text)
    n_ctx = summarizer.get_n_ctx()
    print(
        f"   Context fit: need≈{need} tok · budget≈{budget} "
        f"(n_ctx={n_ctx})"
    )
    if fits:
        return text

    if refuse_oversize:
        raise SummarizeError(
            f"Text needs ~{need} tokens but the available window only holds "
            f"~{budget} (n_ctx={n_ctx}). "
            f"Refuse oversize is on — not summarizing. "
            f"Re-run without --refuse-oversize to degrease into a lean base."
        )

    print(
        "   ⚠️  Need exceeds availability — degreasing into a lean base "
        "(preferred over refuse)…"
    )
    print(
        "   Note: successive passes may slightly distort the original sense."
    )

    current = text
    tmp_root = Path(tempfile.mkdtemp(prefix="degrease-"))
    for pass_index in range(1, max_passes + 1):
        current = degrease_pass(
            summarizer,
            current,
            title=title,
            language=language,
            pass_index=pass_index,
            temp_dir=tmp_root / f"pass{pass_index}",
        )
        fits, need, budget = measure_fit(summarizer, current)
        print(
            f"   After degrease pass {pass_index}: need≈{need} · "
            f"budget≈{budget}"
        )
        if fits:
            break
    else:
        fits, need, budget = measure_fit(summarizer, current)

    if not fits:
        raise SummarizeError(
            f"Still too large after {max_passes} degrease pass(es) "
            f"(~{need} tok > budget ~{budget}, n_ctx={n_ctx}). "
            f"Try freeing VRAM for a larger n_ctx, or use --refuse-oversize."
        )

    out_path = base_degreased_path(output_dir, source_stem, language)
    output_dir.mkdir(parents=True, exist_ok=True)
    header = f"""# Base dégraissée: {title}

**Language:** {language}
**Source:** {source_name}
**n_ctx:** {n_ctx}
**Tokens (approx):** {need} / budget {budget}
**Role:** lean base for summaries and follow-up Q&A (not a final summary)

---

"""
    out_path.write_text(header + current.strip() + "\n", encoding="utf-8")
    print(f"   ✅ Lean base saved → {out_path.name}")
    return current
