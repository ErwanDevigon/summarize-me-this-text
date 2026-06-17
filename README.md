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
- Multiple summary styles with `--style`
- Language selection (`--lang fr|en`) — **French by default**
- Style + language suffix in filename → multiple summaries can coexist
- Drag & drop / copy-paste friendly
- Smart llama-server management (`--keep-server`, `--no-server-management`)
- Works with **any model** loaded in llama-server
- Clean Markdown output with metadata

---

## Prerequisites

- Python 3.10+
- [llama.cpp](https://github.com/ggerganov/llama.cpp) with `llama-server`
- An LLM model (Gemma, Llama, Mistral, Qwen, etc.)

---

## Installation

```bash
cd ~/Projets/summarize-me-this-text
pip install -e .
```

---

### Recommended Aliases

Add to your `~/.zshrc` or `~/.bashrc`:

```bash
alias rezm="summarize-me-this-text"
alias smt="summarize-me-this-text"
```

Then reload:

```bash
source ~/.zshrc
```

---

## Usage

```bash
# Interactive mode (recommended)
rezm

# Single file
rezm my_document.txt

# Entire folder
rezm MyTexts/

# With options
rezm transcript.srt --style transcript --lang fr
rezm folder/ --style concise --lang en
```

### Available Styles

| Style         | Best for                     | Description |
|---------------|------------------------------|-----------|
| `structured`  | Default                      | Headings + sections + bullets |
| `concise`     | Quick overview               | Short and to the point |
| `detailed`    | Deep analysis                | Full details and nuances |
| `bullets`     | Notes & lists                | Only hierarchical bullet points |
| `transcript`  | Video/meeting transcripts    | Themes, takeaways, key moments |

---

## Example Output

```
📝 summarize-me-this-text
=======================================================================

📁 Found 3 file(s) to process.

💾 Summaries will be saved to: ~/MyTexts

📄 [1/3] article.txt
   🤖 Generating summary (style: structured, lang: fr)...
   ✅ Saved → article - Summary.md

📄 [2/3] podcast.srt
   🤖 Generating summary (style: transcript, lang: fr)...
   ✅ Saved → podcast - Summary [transcript].md

🎉 Done! 3 summary(ies) generated
```

---

## License

MIT License — see the [LICENSE](LICENSE) file for details.

---

**Author:** Erwan Devigon
