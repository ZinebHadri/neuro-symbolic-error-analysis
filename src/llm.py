
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

MODELS = {
    "small": "qwen2.5:3b",
    "large": "qwen2.5:7b"
}


def generate(prompt, model=MODELS["small"]):
    """Send a prompt to a local LLM using Ollama."""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "seed": 42
            }
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()["response"].strip()
