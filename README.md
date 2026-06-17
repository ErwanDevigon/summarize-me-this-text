# summarize-me-this-text

**Local AI Text Summarizer**

A clean and simple command-line tool that creates intelligent summaries of any text file using LLMs served with llama-server (e.g. Gemma-4 12B).

---

## ✨ Features

- Summarizes any text file (.txt, .md, .log, transcripts, etc.)
- Can use fully local AI (no API costs or data sharing)
- Smart llama-server management (auto-start & auto-stop)
- Saves summary in clean Markdown format
- Simple and intuitive CLI

---

## Prerequisites

- Python 3.10+
- [llama.cpp](https://github.com/ggerganov/llama.cpp) built with `llama-server`
- Gemma-4 12B (or any LLM)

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

