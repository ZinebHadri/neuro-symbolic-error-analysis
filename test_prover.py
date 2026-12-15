
from src.prover import prove

premises = [
    "all x (human(x) -> mortal(x))",
    "human(socrates)"
]

conclusion = "mortal(socrates)"

result = prove(premises, conclusion)

print("Premises:", premises)
print("Conclusion:", conclusion)
print("Result:", result["status"])
