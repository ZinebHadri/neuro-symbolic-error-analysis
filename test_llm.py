
from src.llm import generate, MODELS

prompt = """
Translate the following sentence into first-order logic
using Prover9 syntax.

Sentence: All humans are mortal.

Return only the logical formula.
Do not include explanations or Markdown.
"""

for size, model in MODELS.items():
    print(f"\nModel: {model}")

    result = generate(prompt, model)

    print("Generated formula:", result)
