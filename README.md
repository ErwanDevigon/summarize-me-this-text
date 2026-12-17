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
- At start: choose **summarize** or **follow-up Q&A only** (no new summaries; reuse source / lean base)
- After summaries: interactive **follow-up Q&A** (multi-turn; Enter to end)
- Q&A stays **faithful to the source** (no invention / outside knowledge); answers printed in the terminal and saved beside the summaries
- Model invents a short **1–3 word filename label** when a focus is set
- Style + language suffix in filename → multiple summaries can coexist
- Drag & drop / copy-paste friendly
- Smart llama-server management (`--keep-server`, `--no-server-management`)
- **VRAM gate** before start: **Pepper-X is quit automatically** when needed (restarted after the model loads); other GPU AI processes still require confirmation
- When this tool **starts** llama-server: default **`-t 16`**, CPU capped at ~**80% per worker thread** via systemd (`CPUQuota=1280%` = 80×16), plus CPU affinity that leaves spare cores free
- **n_ctx ladder** on start: try 32k, then smaller windows until the model loads
- If the source is larger than the available window: **degrease** into a lean base (saved beside the source) used for summaries + Q&A; optional `--refuse-oversize`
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
cd ~/Projets/summarizers/summarize-me-this-text
rm -rf venv
python3 -m venv venv
# Prefer: python -m pip (avoids conda pip hijacking activate)
./venv/bin/python -m pip install -e .
```

---

### Recommended Aliases

Add to your `~/.zshrc` or `~/.bashrc`. If you keep a **RAM-disk mirror** of the install tree, the alias prefers it when `venv` + `src` are present (so edits there run without syncing to disk first); otherwise it uses `SUMMARIZERS_HOME`.

```bash
: "${SUMMARIZERS_HOME:=$HOME/Projets/summarizers}"
: "${SUMMARIZERS_RAM:=/dev/shm/ramdisk$HOME/Projets/summarizers}"   # optional mirror

_summarizers_resolve() {
    local name="$1" root proj
    for root in "${SUMMARIZERS_RAM%/}" "${SUMMARIZERS_HOME%/}"; do
        proj="$root/$name"
        [[ -x "$proj/venv/bin/python" && -d "$proj/src" ]] || continue
        printf '%s\n' "$proj"; return 0
    done
    return 1
}

rezm() {
    local project_dir
    project_dir="$(_summarizers_resolve summarize-me-this-text)" || {
        echo "❌ summarize-me-this-text introuvable" >&2; return 1
    }
    PYTHONPATH="$project_dir/src${PYTHONPATH:+:$PYTHONPATH}" \
        "$project_dir/venv/bin/python" -m summarize_me_this_text.main "$@"
}
```

Then `source ~/.bashrc` or `source ~/.zshrc` (or open a new terminal).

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

### Follow-up Q&A

After **all** summaries are written (TTY only), or immediately with `--qa-only`:

> 💬 Follow-up: deepen points from the analyzed text

- Several questions in a row; **empty Enter** (or Ctrl-D) ends the session
- Answers must stay **faithful to the source** (lean base if degrease ran, else the original file): no invention, no outside knowledge; if the text is silent, the model should say so; off-topic questions are refused
- Each answer is printed in the terminal and appended to `{title} - Q&A ({lang}).md` next to the summaries
- Skipped automatically when stdin is not interactive

### Oversized sources (degrease)

After the server is up, the tool compares text size to the live context budget:

1. Fits → use the original text
2. Too large → chunk → lean intermediate (temp) → consolidate → save `{stem} - Base degraissée ({lang}).md` → use that for summaries and Q&A
3. Still too large → repeat (quality may drift)
4. Or `--refuse-oversize` → abort with a clear message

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
| `--refuse-oversize` | Refuse instead of degreasing when the source exceeds n_ctx |
| `--qa-only` | Skip summaries; go straight to follow-up Q&A |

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
