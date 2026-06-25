#!/usr/bin/env python3
import sys
import argparse
from pathlib import Path

from summarize_me_this_text.summarizer import LocalSummarizer
from summarize_me_this_text.llama_server_manager import LlamaServerManager


def get_files_to_process(path: Path):
    """Return list of files to process"""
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
    return source_path.parent if source_path.is_file() else source_path


def main():
    parser = argparse.ArgumentParser(
        description="📝 summarize-me-this-text - Local AI Text Summarizer",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", nargs="?", help="File or folder to summarize")
    parser.add_argument("--path", "-p", help="Path to file or folder")
    parser.add_argument("--output", "-o", help="Output directory")
    parser.add_argument("--style", "-s", 
                        choices=["concise", "detailed", "structured", "bullets", "transcript"],
                        help="Summary style. If not specified, generates all 3 (detailed + structured + bullets)")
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
    output_dir = Path(args.output).expanduser().resolve() if args.output else get_default_output_dir(path)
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

            if args.style:
                # Single style mode
                print(f"   🤖 Generating {args.style} summary...")
                summaries = {args.style: summarizer.summarize(
                    text, 
                    title=file_path.stem, 
                    language=args.lang
                )[args.style]}   # Only keep the requested style
            else:
                # Default: 3 styles
                print("   🤖 Generating 3 summaries (detailed + structured + bullets)...")
                summaries = summarizer.summarize(
                    text, 
                    title=file_path.stem, 
                    language=args.lang
                )

            # Save file(s)
            for style, content in summaries.items():
                summary_file = output_dir / f"{file_path.stem} - {style.capitalize()} Summary.md"
                
                header = f"""# Summary: {file_path.stem}

**Style:** {style}
**Language:** {args.lang}
**Source:** {file_path.name}

---

"""
                summary_file.write_text(header + content, encoding="utf-8")
                print(f"   ✅ Saved → {summary_file.name}")

            processed += 1
            print()

        except Exception as e:
            print(f"   ❌ Error on {file_path.name}: {e}\n")

    if server_manager and not args.keep_server and not args.no_server_management:
        server_manager.stop_if_needed()

    styles_count = len(summaries) if 'summaries' in locals() else 1
    print(f"🎉 Done! {processed} file(s) processed → {processed * styles_count} summary(ies) generated in {output_dir}")


if __name__ == "__main__":
    main()
