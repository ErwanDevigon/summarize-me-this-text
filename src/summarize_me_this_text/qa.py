"""Interactive follow-up Q&A after summaries, scoped to the source document."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from summarize_me_this_text.source_meta import YoutubeSourceMeta
from summarize_me_this_text.summarizer import LocalSummarizer, SummarizeError

RunMode = Literal["summarize", "qa"]

QA_SYSTEM_PROMPT = (
    "You are a careful reading assistant for follow-up questions about a "
    "source document the user already analyzed. "
    "HARD RULES — never break them:\n"
    "1) Answer ONLY from the provided source document. Do not invent, "
    "guess, embellish, or fill gaps with outside knowledge.\n"
    "2) Stay faithful to what the source actually says: use its facts, "
    "names, figures, quotes, examples, caveats and nuances; do not "
    "rephrase into claims the text does not support.\n"
    "3) If the document does not contain enough to answer, say so clearly "
    "(what is missing) instead of fabricating.\n"
    "4) If the question is outside that document, refuse briefly and invite "
    "a question about the text.\n"
    "Style: precise, lightly compressed — not a tiny summary. Structure "
    "when useful (short paragraphs or bullets), but keep substance."
)


def _enable_cli_line_editing() -> None:
    """Enable arrow keys / line editing for input() (GNU readline)."""
    try:
        import readline
    except ImportError:
        return
    # Emacs mode: left/right arrows, Home/End, Ctrl-A/E, etc.
    try:
        readline.parse_and_bind("set editing-mode emacs")
        readline.parse_and_bind("set horizontal-scroll-mode on")
    except OSError:
        pass


def ask_run_mode(prefilled: str | None = None) -> RunMode:
    """
    Choose summarize vs follow-up Q&A only.

    prefilled: "summarize" | "qa" | "qa-only" | "follow-up" (from --qa-only).
    Default on non-TTY: summarize.
    """
    if prefilled:
        key = prefilled.strip().lower().replace("_", "-")
        if key in {"qa", "qa-only", "follow-up", "followup", "q"}:
            return "qa"
        if key in {"summarize", "summary", "s", "1"}:
            return "summarize"

    if not sys.stdin.isatty():
        return "summarize"

    _enable_cli_line_editing()
    print("Mode:")
    print("  1) Summarize (optional Q&A after)     [Enter = 1]")
    print("  2) Follow-up Q&A only (no new summaries)")
    while True:
        try:
            answer = input("> ").strip().lower()
        except EOFError:
            print()
            return "summarize"
        if not answer or answer in {"1", "s", "summarize", "résumer", "resumer"}:
            return "summarize"
        if answer in {"2", "q", "qa", "follow-up", "followup", "questions"}:
            return "qa"
        print("   Choose 1 or 2 (Enter = 1).")


def qa_note_path(
    output_dir: Path,
    title: str,
    language: str,
    *,
    focus_label: str | None = None,
) -> Path:
    mid = f" - {focus_label}" if focus_label else ""
    return output_dir / f"{title}{mid} - Q&A ({language}).md"


def _ensure_qa_note(
    path: Path,
    *,
    title: str,
    language: str,
    source_name: str | None,
    focus: str | None,
    youtube: YoutubeSourceMeta | None = None,
) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    focus_line = f"**Focus:** {focus}\n" if focus else ""
    source_line = f"**Source:** {source_name}\n" if source_name else ""
    yt = youtube.header_lines(display_title=title) if youtube else ""
    yt_block = f"{yt}\n" if yt else ""
    header = f"""# Follow-up Q&A: {title}

{yt_block}**Language:** {language}
{focus_line}{source_line}
---

"""
    path.write_text(header, encoding="utf-8")


def _append_qa_turn(path: Path, index: int, question: str, answer: str) -> None:
    block = f"""## Q{index} — {question}

{answer.strip()}

"""
    with path.open("a", encoding="utf-8") as fh:
        fh.write(block)


def run_qa_session(
    summarizer: LocalSummarizer,
    text: str,
    *,
    title: str = "Document",
    language: str = "fr",
    output_dir: Path | None = None,
    focus: str | None = None,
    focus_label: str | None = None,
    source_name: str | None = None,
    youtube: YoutubeSourceMeta | None = None,
) -> Path | None:
    """
    Follow-up Q&A after summaries: multi-turn, user ends with empty Enter / EOF.
    Prints answers in the terminal and appends them to a Markdown note next to
    the summaries when output_dir is set. Skipped when stdin is not a TTY.
    Returns the note path if at least one turn was saved, else None.
    """
    if not sys.stdin.isatty():
        return None
    if len(text.strip()) < 50:
        return None

    _enable_cli_line_editing()

    print("\n💬 Follow-up: deepen points from the analyzed text")
    print("   Answers must stay faithful to the source — no invention.")
    print("   Detailed (not short summaries). Arrow keys OK. Empty Enter ends.\n")

    note: Path | None = None
    if output_dir is not None:
        note = qa_note_path(
            output_dir, title, language, focus_label=focus_label
        )

    history: list[tuple[str, str]] = []
    turn = 0
    while True:
        try:
            question = input("❓ > ").strip()
        except EOFError:
            print()
            break
        if not question:
            break

        try:
            import readline

            readline.add_history(question)
        except (ImportError, OSError):
            pass

        print("   🤖 Thinking...")
        try:
            answer = summarizer.answer_about_text(
                text,
                question,
                title=title,
                language=language,
                history=history,
                system_prompt=QA_SYSTEM_PROMPT,
            )
        except SummarizeError as e:
            print(f"   ❌ {e}\n")
            continue

        print(f"\n{answer}\n")
        history.append((question, answer))
        turn += 1

        if note is not None:
            _ensure_qa_note(
                note,
                title=title,
                language=language,
                source_name=source_name,
                focus=focus,
                youtube=youtube,
            )
            _append_qa_turn(note, turn, question, answer)
            print(f"   💾 Saved → {note.name}")

    if turn == 0:
        print("   (no follow-up questions)")
        return None
    if note is not None:
        print(f"\n📝 Q&A note: {note}")
    return note
