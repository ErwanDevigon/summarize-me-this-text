#!/usr/bin/env python3
import sys
import argparse
from pathlib import Path

from summarize_me_this_text.summarizer import LocalSummarizer
from summarize_me_this_text.llama_server_manager import LlamaServerManager


def get_files_to_process(path: Path):
    """Return list of files to process (single file or all supported files in folder)"""
    if path.is_file():
        return [path]
    
    if path.is_dir():
        extensions = {'.txt', '.md', '.log', '.srt', '.transcript', '.csv', '.json'}
        return sorted([
            f for f in path.rglob("*") 
            if f.is_file() and f.suffix.lower() in extensions
        ])
    
    return []


def get_default_output_dir(source_path: Path) -> Path:
    """Default output = same directory as source"""
    if source_path.is_file():
        return source_path.parent
    return source_path


def main():
    parser = argparse.ArgumentParser(
        description="📝 summarize-me-this-text - Local AI Text Summarizer",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", nargs="?", help="File or folder to summarize (optional)")
    parser.add_argument("--path", "-p", help="Path to file or folder")
    parser.add_argument("--output", "-o", help="Output directory (default: same as source)")
    parser.add_argument("--style", "-s", choices=["concise", "detailed", "structured", "bullets", "transcript"],
                        default="structured", help="Summary style (default: structured)")
    parser.add_argument("--lang", "-l", choices=["fr", "en"], default="fr",
                        help="Language of the summary (default: fr)")
    parser.add_argument("--keep-server", action="store_true",
                        help="Do not stop the llama.cpp server at the end")
    parser.add_argument("--no-server-management", action="store_true",
                        help="Do not manage server (assume it's already running)")
    
    args = parser.parse_args()

    print("📝 summarize-me-this-text")
    print("=" * 70)
    print("Local AI Text Summarizer via llama.cpp\n")

    # Get input path
    input_path = args.path or args.input
    if not input_path:
        print("🔍 No path provided. Please enter a file or folder path:")
        print("(you can drag & drop)")
        input_path = input("> ").strip().strip('"\'')
        if not input_path:
            print("❌ No path entered.")
            sys.exit(1)

    path = Path(input_path).expanduser().resolve()

    if not path.exists():
        print(f"❌ Path not found: {path}")
        sys.exit(1)

    files = get_files_to_process(path)
    if not files:
        print("❌ No supported text files found.")
        sys.exit(1)

    print(f"📁 Found {len(files)} file(s) to process.\n")

    # Output directory
    if args.output:
        output_dir = Path(args.output).expanduser().resolve()
    else:
        output_dir = get_default_output_dir(path)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"💾 Summaries will be saved to: {output_dir}\n")

    # LLM Server
    server_manager = None
    if not args.no_server_management:
        server_manager = LlamaServerManager()
        server_manager.start()

    summarizer = LocalSummarizer()

    processed = 0
    for file_path in files:
        try:
            print(f"📄 [{processed+1}/{len(files)}] {file_path.name}")
            text = file_path.read_text(encoding="utf-8")
            
            if len(text) < 50:
                print("   ⏭️  File too short, skipped.")
                continue

            print(f"   🤖 Generating summary (style: {args.style}, lang: {args.lang})...")
            summary = summarizer.summarize(
                text, 
                title=file_path.stem, 
                style=args.style,
                language=args.lang
            )

            # Filename includes style and language
            style_suffix = f" [{args.style}]" if args.style != "structured" else ""
            lang_suffix = f" [{args.lang}]" if args.lang != "fr" else ""
            summary_file = output_dir / f"{file_path.stem} - Summary{style_suffix}{lang_suffix}.md"

            with open(summary_file, "w", encoding="utf-8") as f:
                f.write(f"# Summary: {file_path.stem}\n\n")
                f.write(f"**Style:** {args.style}\n")
                f.write(f"**Language:** {args.lang}\n")
                f.write(f"**Source:** {file_path}\n\n")
                f.write(summary)

            print(f"   ✅ Saved → {summary_file.name}\n")
            processed += 1

        except Exception as e:
            print(f"   ❌ Error on {file_path.name}: {e}\n")

    if server_manager and not args.keep_server and not args.no_server_management:
        server_manager.stop_if_needed()

    print(f"🎉 Done! {processed} summary(ies) generated in {output_dir}")
    if args.keep_server or args.no_server_management:
        print("   → llama.cpp server is still running.")


if __name__ == "__main__":
    main()
