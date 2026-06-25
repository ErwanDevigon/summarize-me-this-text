import requests
from pathlib import Path
from typing import Dict


class LocalSummarizer:
    def __init__(self, base_url: str = "http://localhost:8080/v1"):
        self.base_url = base_url.rstrip("/")

    def _build_prompt(self, text: str, title: str, style: str, language: str = "fr") -> str:
        style_instructions = {
            "concise": "Make a **very short** summary (300-500 words max). Get straight to the point.",
            "detailed": "Make a **complete and detailed** summary, keeping important nuances, examples and context.",
            "structured": "Use clear structure with ## headings, bullet points and sections: Key Points • Details • Conclusions.",
            "bullets": "Summarize **only in well-organized bullet points**. No introductory text, just clear bullets.",
            "transcript": "Summarize this video transcript: main themes, key takeaways, important moments and overall tone."
        }

        instruction = style_instructions.get(style.lower(), style_instructions["structured"])
        lang_name = "French" if language == "fr" else "English"

        return f"""You are an excellent document summarization assistant.

**Requested style:** {style}
**Language:** {lang_name} (answer in {lang_name} only)

{instruction}

**Rules:**
- Be clear, objective and professional
- Do not add any information not present in the text
- Use natural and fluent language in {lang_name}

**Document title:** {title}

**Text to summarize:**
{text[:32000]}
"""

    def summarize(self, text: str, title: str = "Document", language: str = "fr") -> Dict[str, str]:
        """
        Generate 3 summaries by default: detailed, structured, bullets.
        Returns a dictionary with style as key and summary text as value.
        """
        styles = ["detailed", "structured", "bullets"]
        results: Dict[str, str] = {}

        for style in styles:
            print(f"   📝 Generating {style} summary...")
            prompt = self._build_prompt(text, title, style, language)

            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    json={
                        "model": "local-model",
                        "messages": [
                            {"role": "system", "content": "You are a precise, structured and reliable summarization assistant."},
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": 0.3,
                        "max_tokens": 2048
                    },
                    timeout=180
                )

                if response.status_code == 200:
                    content = response.json()['choices'][0]['message']['content'].strip()
                    results[style] = content
                else:
                    results[style] = f"HTTP Error {response.status_code}"
            except requests.exceptions.ConnectionError:
                results[style] = "❌ Could not connect to llama-server (port 8080)."
            except Exception as e:
                results[style] = f"Error: {e}"

        return results


    def save_summaries(self, summaries: Dict[str, str], output_path: Path, title: str, source_file: str):
        """Save each summary to its own Markdown file"""
        for style, content in summaries.items():
            file_path = output_path / f"{title} - {style.capitalize()} Summary.md"
            
            header = f"""# Summary: {title}

**Style:** {style}
**Language:** fr
**Source:** {source_file}

---

"""

            file_path.write_text(header + content, encoding="utf-8")
            print(f"   ✅ Saved: {file_path.name}")
