# summarize-me-this-text

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-supported-brightgreen)](https://github.com/ggerganov/llama.cpp)

**Text Summarizer**

A clean and simple CLI tool that creates intelligent summaries of any text file **or entire folder** using any LLM served with llama-server.

---

## ✨ Features

- Process **single file** or **entire folder** at once
- Default output directory = same folder as the source file(s)
- **3 summaries by default** (Detailed + Structured + Bullets)
- Language selection (`--lang fr|en`) — **French by default**
- Style + language suffix in filename → multiple summaries can coexist
- Drag & drop / copy-paste friendly
- Smart llama-server management (`--keep-server`, `--no-server-management`)
- Works with **any model** loaded in llama-server
- Clean Markdown output with metadata

---

## Prerequisites

- Python 3.10+
- python3-venv
- [llama.cpp](https://github.com/ggerganov/llama.cpp) with `llama-server`
- An LLM model (Gemma, Llama, Mistral, Qwen, etc.)

---

## Installation

```bash
# 1. Clone the repositories
git clone https://github.com/ErwanDevigon/summarize-me-this-text.git

# 2. Create virtual environment and install in editable mode
cd ~/Projets/summarize-youtube-video
rm -rf venv
python3 -m venv venv
source venv/bin/activate

cd ~/Projets/summarize-me-this-text && pip install -e .
```

---

### Recommended Aliases

Add to your `~/.zshrc` or `~/.bashrc`:

```bash
# Alias summarize-me-this-text
rezm() {
    local project_dir="$HOME/Projets/summarize-me-this-text"
    local venv_bin="$project_dir/venv/bin/summarize-me-this-text"

    # Si on est déjà dans le bon venv → on lance directement
    if [[ "$VIRTUAL_ENV" == "$project_dir/venv" ]]; then
        summarize-me-this-text "$@"
        return
    fi

    # Sinon on active le venv et on lance
    if [[ -f "$venv_bin" ]]; then
        # On lance dans un sous-shell pour ne pas polluer l'environnement actuel
        (
            source "$project_dir/venv/bin/activate"
            summarize-me-this-text "$@"
        )
    else
        echo "❌ venv non trouvé à $project_dir/venv"
        echo "   Exécute d'abord : cd $project_dir && python3 -m venv venv && pip install -e ."
    fi
}
```
> After adding the alias, run 
```bash
source ~/.bashrc
```
or 
```bash
source ~/.zshrc
```
(or restart your terminal).

---

## Usage

```bash
# Generate 3 summaries (default behavior)
rezm my_document.txt

# Generate only one style
rezm transcript.txt -s bullets
rezm article.md --style detailed --lang en

# Process entire folder
rezm MyNotes/

# Other options
rezm podcast.srt --style transcript --lang fr
```

### Options

| Option           | Description |
|------------------|-----------|
| `-s, --style`    | Summary style. If omitted → generates **3 versions** |
| `-l, --lang`     | Language (`fr` or `en`, default: `fr`) |
| `-o, --output`   | Output directory (default: `~/transcripts`) |
| `--keep-server`  | Do not stop the llama-server after running |
Note: if the llama-server is already running it won't be stopped by rezmyt.

### Available Styles

| Style         | Behavior                              | Best for                     |
|---------------|---------------------------------------|------------------------------|
| `structured`  | Headings + sections + bullets         | Default, general use         |
| `detailed`    | Complete and nuanced                  | Deep analysis                |
| `bullets`     | Only clean bullet points              | Notes and quick lists        |
| `concise`     | Very short summary                    | Quick overview               |
| `transcript`  | Optimized for video/meeting notes     | Transcripts                  |

**Note:** If you don't specify `--style`, the tool generates **all three** (Detailed, Structured, Bullets).

---

## Example Output

```
📝 summarize-me-this-text
=======================================================================

📁 Found 3 file(s) to process.

💾 Summaries will be saved to: ~/Documents

📄 [1/3] lecture_notes.txt
   🤖 Generating 3 summaries (detailed + structured + bullets)...
   ✅ Saved → lecture_notes - Detailed Summary.md
   ✅ Saved → lecture_notes - Structured Summary.md
   ✅ Saved → lecture_notes - Bullets Summary.md

🎉 Done! 3 file(s) processed → 9 summaries generated
```

---

## License

MIT License — see the [LICENSE](LICENSE) file for details.

---

**Author:** Erwan Devigon
