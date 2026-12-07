# summarize-me-this-text v2.4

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
- Optional **thematic focus** asked immediately at start (before server)
- Model invents a short **1–3 word filename label** when a focus is set
- Style + language suffix in filename → multiple summaries can coexist
- Drag & drop / copy-paste friendly
- Smart llama-server management (`--keep-server`, `--no-server-management`)
- Auto-detects a healthy `llama-server` on **8000** then **8080**
- Fails hard (non-zero exit) if the server or summaries fail — no fake success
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
cd ~/Projets/summarize-me-this-text
rm -rf venv
python3 -m venv venv
source venv/bin/activate

pip install -e .
```

---

### Recommended Aliases

Add to your `~/.zshrc` or `~/.bashrc`:

```bash
# Alias summarize-me-this-text
rezm() {
    local project_dir="$HOME/Projets/summarize-me-this-text"
    cd "$project_dir"
    source venv/bin/activate
    summarize-me-this-text "$@"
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
rezm interview.txt -f "impact de l'IA sur le travail"
```

### Thematic focus

Asked immediately at startup (before scanning files / starting the server):

> 🎯 If you want to Focus on a particular point, write it here. (Optional. leave empty to skip to broad summaries)

- **Enter** empty → classic full summary
- Text → summarize **only** that theme
- With a focus, the model invents a 1–3 word filename label

Example: `interview - IA emploi - Detailed Summary (fr).md`

### Options

| Option           | Description |
|------------------|-----------|
| `-s, --style`    | Summary style. If omitted → generates **3 versions** |
| `-l, --lang`     | Language (`fr` or `en`, default: `fr`) |
| `-f, --focus`    | Thematic focus (skips the interactive ask) |
| `-o, --output`   | Output directory (default: same folder as source) |
| `--port`         | Prefer this llama-server port (default: auto 8000 → 8080) |
| `--keep-server`  | Do not stop the llama-server if this tool started it |
| `--no-server-management` | Assume a healthy server is already running |

Note: if llama-server was already running, this tool will not stop it.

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
======================================================================

🎯 If you want to Focus on a particular point, write it here. (Optional. leave empty to skip to broad summaries)
> impact de l'IA sur le travail
🎯 Focus: impact de l'IA sur le travail

📁 Found 1 file(s) to process.

💾 Summaries will be saved to: ~/Documents

✅ llama-server already healthy on port 8080
   API: http://127.0.0.1:8080/v1
🏷️  Asking model for filename keywords...
   File label: IA emploi

📄 [1/1] interview.txt
   🤖 Generating 3 summaries (detailed + structured + bullets)...
   ✅ Saved → interview - IA emploi - Detailed Summary (fr).md
   ✅ Saved → interview - IA emploi - Structured Summary (fr).md
   ✅ Saved → interview - IA emploi - Bullets Summary (fr).md

✅ Done! 1 file(s) processed → 3 summary(ies) in ~/Documents
```

---

## License

MIT License — see the [LICENSE](LICENSE) file for details.

---

**Author:** Erwan Devigon
