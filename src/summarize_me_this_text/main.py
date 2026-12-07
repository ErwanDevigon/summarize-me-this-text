#!/usr/bin/env python3
"""summarize-me-this-text — local AI text summarizer CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from summarize_me_this_text.focus import ask_focus_theme, suggest_focus_label
from summarize_me_this_text.llama_server_manager import LlamaServerManager
from summarize_me_this_text.summarizer import LocalSummarizer, SummarizeError

TEXT_EXTENSIONS = {".txt", ".md", ".log", ".srt", ".transcript", ".csv", ".json"}


def get_files_to_process(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(
            f
            for f in path.rglob("*")
            if f.is_file() and f.suffix.lower() in TEXT_EXTENSIONS
        )
    return []


def get_default_output_dir(source_path: Path) -> Path:
    return source_path.parent if source_path.is_file() else source_path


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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    print("📝 summarize-me-this-text")
    print("=" * 70)
    print("Local AI Text Summarizer via llama.cpp\n")

    # Ask focus immediately — before file scan / server wait
    focus = ask_focus_theme(args.focus)
    if focus:
        print(f"🎯 Focus: {focus}")
    print()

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
    print(f"💾 Summaries will be saved to: {output_dir}\n")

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
    if focus:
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

    try:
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

            if args.style:
                print(f"   🤖 Generating {args.style} summary...")
            else:
                print("   🤖 Generating 3 summaries (detailed + structured + bullets)...")

            try:
                summaries = summarizer.summarize(
                    text,
                    title=file_path.stem,
                    language=args.lang,
                    styles=styles,
                    focus=focus,
                )
            except SummarizeError as e:
                print(f"   ❌ {e}\n")
                failed += 1
                continue

            mid = f" - {focus_label}" if focus_label else ""
            for style, content in summaries.items():
                summary_file = (
                    output_dir
                    / f"{file_path.stem}{mid} - {style.capitalize()} Summary ({args.lang}).md"
                )
                focus_line = f"**Focus:** {focus}\n" if focus else ""
                header = f"""# Summary: {file_path.stem}

**Style:** {style}
**Language:** {args.lang}
{focus_line}**Source:** {file_path.name}

---

"""
                summary_file.write_text(header + content, encoding="utf-8")
                print(f"   ✅ Saved → {summary_file.name}")

            processed += 1
            last_styles_count = len(summaries)
            print()
    finally:
        if server_manager is not None and not args.keep_server:
            server_manager.stop_if_needed()
        elif args.keep_server:
            print("🔄 Server kept running (--keep-server)")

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
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
