# summarize-me-this-text

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-supported-brightgreen)](https://github.com/ggerganov/llama.cpp)

**Text Summarizer**

A clean and simple CLI tool that creates intelligent summaries of any text file using LLMs served with llama-server (e.g. Gemma-4 12B).
---

## ✨ Features

- Summarizes any text file (`.txt`, `.md`, `.log`, transcripts, etc.)
- Works with any LLM running through `llama-server` (local or remote)
- Smart server management (auto-start & auto-stop when needed)
- Clean Markdown output
- Simple and intuitive interface

---

## Prerequisites

- Python 3.10+
- [llama.cpp](https://github.com/ggerganov/llama.cpp) with `llama-server`
- An LLM model (eg. Gemma-4 12B)

---

## Installation

```bash
cd ~/Projets/summarize-me-this-text
pip install -e .
```

### Recommended Alias

Add to your `~/.bashrc` or `~/.zshrc`:

```bash
alias summarize-me="summarize-me"
```

Then reload:
```bash
source ~/.bashrc
```

---

## Usage

```bash
# Interactive mode (recommended)
summarize-me

# Or with file path directly
summarize-me "~/Downloads/my_transcript.txt"
```

---

## Example Output

```
📝 summarize-me-this-text
=======================================================================

Please enter the path to the text file you want to summarize:
> ~/Downloads/transcript.txt

✅ File loaded: transcript.txt (52,341 characters)

🤖 Generating AI summary with Gemma-4 12B...
✅ Summary saved → transcript - Summary.md

🎉 Done!
```

---

## License

MIT License

---

**Author:** Erwan Devigon

