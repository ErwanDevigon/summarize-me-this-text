#!/usr/bin/env python3
import sys
from pathlib import Path

from summarize_me_this_text.summarizer import LocalSummarizer
from summarize_me_this_text.llama_server_manager import LlamaServerManager


def main():
    print("📝 summarize-me-this-text")
    print("=" * 70)
    print("Local AI Text Summarizer (Gemma-4 12B)")
    print()

    # === 1. Demande du fichier en premier ===
    print("Please enter the path to the text file you want to summarize:")
    print("(Drag & drop the file or paste the path)")

    if len(sys.argv) > 1:
        file_path = Path(sys.argv[1]).expanduser().resolve()
    else:
        path_input = input("> ").strip().strip('"\'')
        if not path_input:
            print("❌ No file path provided.")
            sys.exit(1)
        file_path = Path(path_input).expanduser().resolve()

    # Vérifications
    if not file_path.exists():
        print(f"❌ File not found: {file_path}")
        sys.exit(1)
    if file_path.is_dir():
        print(f"❌ Error: '{file_path}' is a directory.")
        sys.exit(1)

    # Lecture du fichier
    try:
        text = file_path.read_text(encoding="utf-8")
        title = file_path.stem
        print(f"✅ File loaded: {file_path.name} ({len(text):,} characters)")
    except Exception as e:
        print(f"❌ Could not read file: {e}")
        sys.exit(1)

    # === 2. Gestion du serveur LLM ===
    server_manager = LlamaServerManager()
    server_manager.start()

    # === 3. Résumé avec IA ===
    print("\n🤖 Generating AI summary with Gemma-4 12B...")
    summarizer = LocalSummarizer()
    summary = summarizer.summarize(text, title)

    # Sauvegarde
    summary_file = file_path.with_name(f"{title} - Summary.md")
    
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write(f"# Summary: {title}\n\n")
        f.write(summary)

    print(f"✅ Summary saved → {summary_file.name}")

    # Nettoyage du serveur
    server_manager.stop_if_needed()

    print("\n🎉 Done!")


if __name__ == "__main__":
    main()
