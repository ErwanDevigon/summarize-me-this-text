import requests
from pathlib import Path

class LocalSummarizer:
    def __init__(self, base_url: str = "http://localhost:8080/v1"):
        self.base_url = base_url.rstrip("/")

    def summarize(self, text: str, title: str = "Document") -> str:
        prompt = f"""Tu es un excellent assistant. Fais un résumé clair, structuré et professionnel du texte suivant.

**Consignes :**
- Utilise des titres et des puces pour une bonne lisibilité
- Mets en avant les idées principales, les points clés et les conclusions
- Sois concis mais complet

Titre : {title}

Texte :
{text[:30000]}"""

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": "gemma4",
                    "messages": [
                        {"role": "system", "content": "Tu es un assistant technique précis et structuré."},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 2048
                },
                timeout=180
            )

            if response.status_code == 200:
                return response.json()['choices'][0]['message']['content']
            else:
                return f"Erreur {response.status_code}: Impossible de générer le résumé."
        except requests.exceptions.ConnectionError:
            return "❌ Impossible de se connecter à llama-server."
        except Exception as e:
            return f"Erreur : {e}"
