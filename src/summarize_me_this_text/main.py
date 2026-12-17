#!/usr/bin/env python3
"""summarize-me-this-text — local AI text summarizer CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from summarize_me_this_text.degrease import ensure_base_text, load_preferred_base_text
from summarize_me_this_text.focus import ask_focus_theme, suggest_focus_label
from summarize_me_this_text.llama_server_manager import LlamaServerManager
from summarize_me_this_text.qa import ask_run_mode, run_qa_session
from summarize_me_this_text.source_meta import YoutubeSourceMeta, extract_youtube_meta
from summarize_me_this_text.summarizer import LocalSummarizer, SummarizeError

TEXT_EXTENSIONS = {".txt", ".md", ".log", ".srt", ".transcript", ".csv", ".json"}
# Skip our own outputs when scanning a folder for Q&A / summarize sources.
_GENERATED_MARKERS = (
    " - Summary (",
    " Summary (",
    " - Q&A (",
    " - Base degraissée (",
)


def _is_generated_artifact(path: Path) -> bool:
    name = path.name
    return any(m in name for m in _GENERATED_MARKERS)


def get_files_to_process(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(
            f
            for f in path.rglob("*")
            if f.is_file()
            and f.suffix.lower() in TEXT_EXTENSIONS
            and not _is_generated_artifact(f)
        )
    return []


def get_default_output_dir(source_path: Path) -> Path:
    return source_path.parent if source_path.is_file() else source_path


def _summary_header(
    *,
    title: str,
    style: str,
    language: str,
    source_name: str,
    focus: str | None = None,
    youtube: YoutubeSourceMeta | None = None,
) -> str:
    """Markdown header for a summary file (includes YouTube block when present)."""
    focus_line = f"**Focus:** {focus}\n" if focus else ""
    yt = youtube.header_lines(display_title=title) if youtube else ""
    # Blank line after video block so Style/Language stay grouped like rezmyt.
    yt_block = f"{yt}\n" if yt else ""
    return f"""# Summary: {title}

{yt_block}**Style:** {style}
**Language:** {language}
{focus_line}**Source:** {source_name}

---

"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="📝 summarize-me-this-text - Local AI Text Summarizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", nargs="?", help="File or folder to summarize")
    parser.add_argument("--path", "-p", help="Path to file or folder")
    parser.add_argument("--output", "-o", help="Output directory")
    parser.add_argument(
        "--style",
        "-s",
        choices=["concise", "detailed", "structured", "bullets", "transcript"],
        help="Summary style. If not specified, generates all 3 "
        "(detailed + structured + bullets)",
    )
    parser.add_argument(
        "--lang",
        "-l",
        choices=["fr", "en"],
        default="fr",
        help="Language of the summary (default: fr)",
    )
    parser.add_argument(
        "-f",
        "--focus",
        default=None,
        help="Thematic focus for the summary (skip interactive ask)",
    )
    parser.add_argument(
        "--keep-server",
        action="store_true",
        help="Do not stop the llama.cpp server if this process started it",
    )
    parser.add_argument(
        "--no-server-management",
        action="store_true",
        help="Do not start/stop server (must already be healthy)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Prefer this llama-server port (default: auto-detect 8000 then 8080)",
    )
    parser.add_argument(
        "--refuse-oversize",
        action="store_true",
        help=(
            "If the source exceeds the available context window, refuse "
            "instead of degreasing into a lean base (default: degrease)"
        ),
    )
    parser.add_argument(
        "--qa-only",
        action="store_true",
        help="Skip summaries; start follow-up Q&A on the source (or lean base)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    print("📝 summarize-me-this-text")
    print("=" * 70)
    print("Local AI Text Summarizer via llama.cpp\n")

    mode = ask_run_mode("qa" if args.qa_only else None)
    if mode == "qa":
        print("➡️  Follow-up Q&A only (no new summaries)\n")
    else:
        print("➡️  Summarize (optional Q&A after)\n")

    # Focus only matters for new summaries (filename label + focused prompts).
    focus = None
    if mode == "summarize":
        focus = ask_focus_theme(args.focus)
        if focus:
            print(f"🎯 Focus: {focus}")
        print()
    elif args.focus:
        focus = args.focus.strip() or None

    input_path = args.path or args.input
    if not input_path:
        print("🔍 No path provided. Please enter a file or folder path:")
        input_path = input("> ").strip().strip("\"'")
        if not input_path:
            print("❌ No path entered.")
            return 1

    path = Path(input_path).expanduser().resolve()
    if not path.exists():
        print(f"❌ Path not found: {path}")
        return 1

    files = get_files_to_process(path)
    if not files:
        print("❌ No supported text files found.")
        return 1

    print(f"📁 Found {len(files)} file(s) to process.\n")

    output_dir = (
        Path(args.output).expanduser().resolve()
        if args.output
        else get_default_output_dir(path)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if mode == "summarize":
        print(f"💾 Summaries will be saved to: {output_dir}\n")
    else:
        print(f"💾 Q&A notes will be saved to: {output_dir}\n")

    server_manager: LlamaServerManager | None = None
    base_url: str

    if args.no_server_management:
        ports = (args.port,) if args.port else (8000, 8080)
        from summarize_me_this_text.llama_server_manager import (
            base_url_for_port,
            find_healthy_port,
        )

        port = find_healthy_port(ports)
        if port is None:
            print(f"❌ No healthy llama-server on ports {ports}")
            return 1
        base_url = base_url_for_port(port)
        print(f"✅ Using existing llama-server on port {port}")
    else:
        server_manager = LlamaServerManager(port=args.port)
        if not server_manager.start():
            return 1
        base_url = server_manager.base_url

    print(f"   API: {base_url}")
    focus_label = None
    if mode == "summarize" and focus:
        print("🏷️  Asking model for filename keywords...")
        focus_label = suggest_focus_label(
            focus, base_url=base_url, language=args.lang
        )
        print(f"   File label: {focus_label}")
    print()

    summarizer = LocalSummarizer(base_url=base_url)
    styles = (args.style,) if args.style else None

    processed = 0
    failed = 0
    last_styles_count = 0
    qa_jobs: list[tuple[str, str, str | None, YoutubeSourceMeta | None]] = []

    try:
        if mode == "qa":
            for index, file_path in enumerate(files, start=1):
                print(f"📄 [{index}/{len(files)}] {file_path.name}")
                try:
                    preferred, label = load_preferred_base_text(
                        file_path,
                        output_dir=output_dir,
                        language=args.lang,
                    )
                except OSError as e:
                    print(f"   ❌ Cannot read file: {e}\n")
                    failed += 1
                    continue

                if len(preferred.strip()) < 50:
                    print("   ⏭️  File too short, skipped.")
                    continue

                if label != file_path.name:
                    print(f"   📎 Using lean base: {label}")

                try:
                    raw_for_meta = file_path.read_text(encoding="utf-8")
                except OSError:
                    raw_for_meta = preferred
                yt_meta = extract_youtube_meta(raw_for_meta)
                if yt_meta.present:
                    print(f"   🔗 YouTube: {yt_meta.url}")

                try:
                    base_text = ensure_base_text(
                        summarizer,
                        preferred,
                        output_dir=output_dir,
                        source_stem=file_path.stem,
                        source_name=file_path.name,
                        language=args.lang,
                        title=file_path.stem,
                        refuse_oversize=args.refuse_oversize,
                    )
                except SummarizeError as e:
                    print(f"   ❌ {e}\n")
                    failed += 1
                    continue

                run_qa_session(
                    summarizer,
                    base_text,
                    title=file_path.stem,
                    language=args.lang,
                    output_dir=output_dir,
                    focus=focus,
                    focus_label=focus_label,
                    source_name=file_path.name,
                    youtube=yt_meta,
                )
                processed += 1
                print()

            if processed == 0:
                print(
                    f"❌ Done with failures. 0 file(s) for Q&A, {failed} failed."
                )
                return 1
            print(f"✅ Q&A done for {processed} file(s).")
            if failed:
                print(f"⚠️  {failed} file(s) failed.")
            return 1 if failed else 0

        # --- summarize mode ---
        for index, file_path in enumerate(files, start=1):
            print(f"📄 [{index}/{len(files)}] {file_path.name}")
            try:
                text = file_path.read_text(encoding="utf-8")
            except OSError as e:
                print(f"   ❌ Cannot read file: {e}\n")
                failed += 1
                continue

            if len(text.strip()) < 50:
                print("   ⏭️  File too short, skipped.")
                continue

            try:
                base_text = ensure_base_text(
                    summarizer,
                    text,
                    output_dir=output_dir,
                    source_stem=file_path.stem,
                    source_name=file_path.name,
                    language=args.lang,
                    title=file_path.stem,
                    refuse_oversize=args.refuse_oversize,
                )
            except SummarizeError as e:
                print(f"   ❌ {e}\n")
                failed += 1
                continue

            if args.style:
                print(f"   🤖 Generating {args.style} summary...")
            else:
                print(
                    "   🤖 Generating 3 summaries "
                    "(detailed + structured + bullets)..."
                )

            try:
                summaries = summarizer.summarize(
                    base_text,
                    title=file_path.stem,
                    language=args.lang,
                    styles=styles,
                    focus=focus,
                )
            except SummarizeError as e:
                print(f"   ❌ {e}\n")
                failed += 1
                continue

            yt_meta = extract_youtube_meta(text)
            if yt_meta.present:
                print(f"   🔗 YouTube: {yt_meta.url}")

            mid = f" - {focus_label}" if focus_label else ""
            for style, content in summaries.items():
                summary_file = (
                    output_dir
                    / f"{file_path.stem}{mid} - {style.capitalize()} Summary ({args.lang}).md"
                )
                summary_file.write_text(
                    _summary_header(
                        title=file_path.stem,
                        style=style,
                        language=args.lang,
                        source_name=file_path.name,
                        focus=focus,
                        youtube=yt_meta,
                    )
                    + content,
                    encoding="utf-8",
                )
                print(f"   ✅ Saved → {summary_file.name}")

            processed += 1
            last_styles_count = len(summaries)
            qa_jobs.append(
                (base_text, file_path.stem, file_path.name, yt_meta)
            )
            print()

        if processed == 0:
            print(f"❌ Done with failures. 0 file(s) processed, {failed} failed.")
            return 1

        total = processed * last_styles_count
        print(
            f"✅ Done! {processed} file(s) processed → "
            f"{total} summary(ies) in {output_dir}"
        )
        if failed:
            print(f"⚠️  {failed} file(s) failed.")

        if qa_jobs:
            print("=" * 70)
            print("Optional follow-up questions (after summaries)")
            for text, title, source_name, yt_meta in qa_jobs:
                if len(qa_jobs) > 1:
                    print(f"\n📄 About: {source_name}")
                run_qa_session(
                    summarizer,
                    text,
                    title=title,
                    language=args.lang,
                    output_dir=output_dir,
                    focus=focus,
                    focus_label=focus_label,
                    source_name=source_name,
                    youtube=yt_meta,
                )
    finally:
        # Stop our llama-server first so VRAM is free, then offer Pepper-X etc.
        if server_manager is not None and not args.keep_server:
            server_manager.stop_if_needed()
        elif server_manager is not None and args.keep_server:
            print("🔄 Server kept running (--keep-server)")
        if server_manager is not None:
            server_manager.offer_restart_suspended()

    if processed == 0:
        return 1
    if failed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
