
import json
import random
from collections import Counter

# Load the validation dataset
with open("data/folio_validation.jsonl", encoding="utf-8-sig") as f:
    dataset = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

print("Total examples:", len(dataset))

# Inspect original labels
print("Original labels:")
print(Counter(item["label"] for item in dataset))

# Keep complete examples
valid_examples = [
    item for item in dataset
    if item.get("premises-FOL")
    and item.get("conclusion-FOL")
]

print("Complete examples:", len(valid_examples))

# Normalize labels
label_mapping = {
    "true": "True",
    "false": "False",
    "unknown": "Unknown",
    "uncertain": "Unknown"
}

for item in valid_examples:
    original = str(item["label"]).strip().lower()
    item["original_label"] = item["label"]
    item["label"] = label_mapping.get(original, original)

# Select 30 balanced examples
random.seed(42)

selected = []

for label in ["True", "False", "Unknown"]:

    examples = [
        item for item in valid_examples
        if item["label"] == label
    ]

    print(f"Available {label}: {len(examples)}")

    if len(examples) < 10:
        raise ValueError(f"Not enough examples for {label}")

    selected.extend(random.sample(examples, 10))

random.shuffle(selected)

# Save development dataset
with open(
    "data/folio_dev_30.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        selected,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\nSelected examples:", len(selected))

print("Label distribution:")
print(Counter(item["label"] for item in selected))

print("\nFirst example:")
print(json.dumps(
    selected[0],
    indent=4,
    ensure_ascii=False
))
