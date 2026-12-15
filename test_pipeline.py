
from src.translator import translate
from src.prover import prove
from src.llm import MODELS

premises = [
    "All birds have wings.",
    "Tweety is a bird."
]

conclusion = "Tweety has wings."

for size, model in MODELS.items():

    print("\n" + "=" * 50)
    print("MODEL:", model)

    translation = translate(
        premises,
        conclusion,
        model
    )

    print("Translation:", translation)

    if translation["status"] == "SUCCESS":

        result = prove(
            translation["premises"],
            translation["conclusion"]
        )

        print("Prover9 result:", result["status"])

    else:
        print("Translation failed.")

