
# Where Do Errors Hide in an LLM + Prover9 Pipeline?

### An Empirical Analysis of Neuro-Symbolic Reasoning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Qwen2.5-blue)
![Reasoning](https://img.shields.io/badge/Reasoning-Prover9%20%26%20Mace4-orange)
![Dataset](https://img.shields.io/badge/Dataset-FOLIO-green)
![Status](https://img.shields.io/badge/Status-Research%20in%20Progress-yellow)

## Overview

Can symbolic reasoning improve the logical reasoning
capabilities of Large Language Models?

This project investigates where errors originate in a
neuro-symbolic reasoning pipeline combining Large Language
Models (LLMs), First-Order Logic (FOL), and automated
theorem proving.

Rather than focusing exclusively on final classification
accuracy, the study examines how errors emerge and propagate
across natural language translation, logical representation,
system integration, and symbolic reasoning.

The experimental pipeline compares two model sizes,
Qwen2.5 3B and 7B, across four reasoning configurations.

## Research Questions

- Does symbolic reasoning improve direct LLM reasoning?
- Where do errors originate in a neuro-symbolic pipeline?
- How does model size affect translation and reasoning?
- Can automatic validation and LLM-based self-correction
  recover failed predictions?
- How reliable are the reference logical annotations?

## System Architecture

```mermaid
flowchart TD
    A["Natural Language Premises and Conclusion"]
    A --> B["Qwen2.5 3B / 7B"]
    B --> C["Direct Classification - C1"]
    B --> D["Generated First-Order Logic"]
    D --> E["Raw Translation - C2"]
    D --> F["Normalization and Validation - C3"]
    F --> G{"Valid structure?"}
    G -->|Yes| I["Prover9 and Mace4"]
    G -->|No| H["LLM Correction"]
    H --> K["Revalidation"]
    K -->|Valid| I
    K -->|Invalid| L["Technical Failure"]
    E --> I
    I -->|"Unresolved or inconsistent in C3"| H
    M["Reference FOL - C4"] --> I
    I --> J["Logical Classification"]
    C --> N["Evaluation and Error Analysis"]
    J --> N
    L --> N
```

C3 permits at most one LLM correction attempt.

## Experimental Configurations

| ID | Configuration | Description |
|---|---|---|
| C1 | LLM Only | Direct logical classification |
| C2 | Neuro-Symbolic | LLM-generated FOL + Prover9/Mace4 |
| C3 | Corrected Neuro-Symbolic | Normalization, validation and one correction attempt |
| C4 | Gold FOL | Reference logical formulas + symbolic reasoning |

An additional controlled experiment replays C2 using
the repaired solver interface while preserving the original
LLM-generated formulas.

## Dataset

The experiments use a balanced development subset
of the FOLIO validation dataset.

- 30 logical reasoning problems
- 10 True examples
- 10 False examples
- 10 Unknown examples
- Fixed random seed: 42

Original FOLIO labels are preserved for evaluation,
with Uncertain mapped to Unknown.

Dataset source:
[Yale-LILY/FOLIO](https://github.com/Yale-LILY/FOLIO)

The current results are preliminary and should not be
interpreted as performance on the complete FOLIO benchmark.

## Logical Classification

Given a set of premises P and a conclusion C:

- True: C is logically entailed by P.
- False: the negation of C is logically entailed by P.
- Unknown: neither C nor its negation is entailed by P.

Prover9 searches for proofs, while Mace4 searches for
finite models.

The implemented classification policy conservatively
combines proof and model evidence. Technical failures
and inconsistent theories are reported separately
rather than automatically mapped to Unknown.

## Preliminary Results

The development study includes 210 main evaluations
and 60 control evaluations, for a total of 270 records.

### Accuracy

| Configuration | Qwen2.5 3B | Qwen2.5 7B |
|---|---:|---:|
| C1 - LLM Only | 56.67% | 63.33% |
| C2 - Neuro-Symbolic | 20.00% | 30.00% |
| C2 - Controlled | 20.00% | 30.00% |
| C3 - Corrected | 26.67% | 36.67% |
| C4 - Gold FOL | 93.33% | 93.33% |

C4 does not use an LLM. Its result is displayed
in both columns for comparison.

![Accuracy Comparison](results/analysis/01_accuracy_comparison.png)

### Coverage

Coverage measures the percentage of problems for which
the system returns True, False or Unknown.

| Configuration | Qwen2.5 3B | Qwen2.5 7B |
|---|---:|---:|
| C1 | 100.00% | 100.00% |
| C2 | 30.00% | 46.67% |
| C3 | 40.00% | 56.67% |
| C4 | 100.00% | 100.00% |

![Coverage Comparison](results/analysis/02_coverage_comparison.png)

### Conditional Accuracy

Conditional accuracy measures performance only among
successfully classified problems.

| Configuration | Qwen2.5 3B | Qwen2.5 7B |
|---|---:|---:|
| C1 | 56.67% | 63.33% |
| C2 | 66.67% | 64.29% |
| C3 | 66.67% | 64.71% |

![Conditional Accuracy](results/analysis/03_conditional_accuracy.png)

Conditional accuracy must be interpreted alongside
coverage because successfully classified examples
may represent an easier subset of the dataset.

## Key Findings

### 1. Symbolic reasoning does not automatically improve LLM performance

The reference FOL configuration achieves 93.33% accuracy,
whereas the pipeline using LLM-generated logical formulas
achieves substantially lower performance.

This highlights the importance of translation quality
and system integration.

### 2. Model size matters

Qwen2.5 7B achieves higher overall accuracy than
Qwen2.5 3B across all LLM-based configurations.

However, increasing model size does not eliminate
syntactic or semantic translation errors.

### 3. Validation and correction provide limited improvements

The correction mechanism improves accuracy by
6.67 percentage points for both models.

- 34 LLM correction attempts
- 4 recovered correct predictions
- 3 recoveries without additional LLM correction
- 1 recovery following LLM correction
- No previously correct predictions became incorrect

![Correction Effectiveness](results/analysis/07_correction_effectiveness.png)

### 4. Coverage is a major bottleneck

Many generated formulas fail to produce a usable
symbolic classification.

The results suggest that executable logical
representations are critical to reliable neuro-symbolic AI.

### 5. Reference annotations can contain discrepancies

Two development examples have reference FOL formulas
that do not support their original dataset labels
under the implemented reasoning procedure.

The original labels remain unchanged to preserve
benchmark integrity.

## Error Taxonomy

| Category | Description |
|---|---|
| E1 - Formatting | Invalid JSON or unsupported output format |
| E2 - Syntax | Malformed logical expressions |
| E3 - Semantics | Incorrect logical representation of meaning |
| E4 - Interface | Encoding and representation conversion errors |
| E5 - Solver Limitations | Inconclusive proof or model search |
| E6 - Inconsistency | Contradictory logical theories |
| E7 - Dataset Discrepancy | Reference formula and label disagreement |
| E8 - Correction Failure | Unsuccessful repair of generated formulas |

The taxonomy distinguishes observed technical outcomes
from confirmed, probable, and undetermined root causes.

![Outcome Distribution](results/analysis/06_outcome_distribution.png)

## Error Analysis Example

### Loss of Existential Information

Consider the conclusion:

> There is an animal.

Reference FOL:

    exists x (animal(x))

A generated translation may contain universal rules:

    all x (human(x) -> mammal(x))
    all x (mammal(x) -> animal(x))

However, universal implications do not establish that
an animal actually exists.

If existential information is lost during translation,
the symbolic reasoner may correctly return Unknown
for the generated formulas, even though the expected
dataset label is True.

This example illustrates the distinction between
translation errors and reasoning errors.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Large Language Models | Qwen2.5 3B and 7B |
| Local Inference | Ollama |
| Logical Representation | First-Order Logic |
| Automated Theorem Proving | Prover9 |
| Finite Model Finding | Mace4 |
| Data Analysis | Pandas |
| Visualization | Matplotlib, Seaborn |
| Benchmark | FOLIO |
| Version Control | Git and GitHub |

## Repository Structure

    neuro-symbolic-error-analysis/
    |
    |-- src/
    |   |-- llm.py
    |   |-- translator.py
    |   |-- baseline.py
    |   |-- prover.py
    |   |-- mace.py
    |   |-- reasoner.py
    |   |-- fol_converter.py
    |   |-- validator.py
    |   `-- corrector.py
    |
    |-- data/
    |-- results/
    |   `-- analysis/
    |
    |-- prepare_dataset.py
    |-- run_baseline.py
    |-- run_neuro_symbolic.py
    |-- run_corrected.py
    |-- run_controlled.py
    |-- run_gold_benchmark.py
    |-- analyze_results.py
    |
    |-- requirements.txt
    `-- README.md

## Installation

Clone the repository:

    git clone https://github.com/ZinebHadri/neuro-symbolic-error-analysis.git
    cd neuro-symbolic-error-analysis

Create a virtual environment on Windows:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1

Install Python dependencies:

    pip install -r requirements.txt

### Install Ollama

Download Ollama from:

https://ollama.com/

Download both models:

    ollama pull qwen2.5:3b
    ollama pull qwen2.5:7b

Ensure that the local Ollama server is running.

### Install Prover9 and Mace4

Download the reasoning tools from:

https://www.cs.unm.edu/~mccune/prover9/

The current implementation uses Windows executable paths.

Update the paths in `src/prover.py` and `src/mace.py`
according to your local installation.

### Prepare the Dataset

    python prepare_dataset.py

The development benchmark expects:

    data/folio_dev_30.json

The dataset preparation script may require downloading
the original FOLIO validation file first.

## Running Experiments

### C1 - Direct LLM Reasoning

    python run_baseline.py

### C2 - Neuro-Symbolic Reasoning

    python run_neuro_symbolic.py

### C2 - Controlled Replay

    python run_controlled.py

### C3 - Validation and Correction

    python run_corrected.py

### C4 - Reference FOL Reasoning

    python run_gold_benchmark.py

### Generate Graphs and Statistics

    python analyze_results.py

C3 and the controlled replay require the saved C2
results. Existing checkpoint files should be archived
before starting an independent experimental run.

## Reproducibility

- Fixed dataset sampling seed
- Temperature set to zero
- Fixed LLM generation seed
- Local inference through Ollama
- Saved raw model outputs
- Saved generated logical formulas
- Intermediate experimental checkpoints
- Consistent solver time budgets
- Paired experimental comparisons
- Exported CSV and JSON results

Exact reproducibility may depend on hardware,
software versions and solver search behavior.

## Limitations

- Small development dataset of 30 problems.
- Evaluation restricted to two models from one family.
- Preliminary structural validation rather than
  complete formal parsing.
- One LLM correction attempt per selected problem.
- Finite model search and execution time limits.
- Incomplete solver diagnostic messages.
- Potential reference annotation discrepancies.
- Error taxonomy includes heuristic annotations
  requiring further manual verification.

## Future Work

- Evaluate the pipeline on an independent test dataset.
- Introduce grammar-constrained FOL generation.
- Implement a complete logical syntax parser.
- Improve semantic consistency validation.
- Incorporate detailed solver feedback into correction.
- Investigate alternative symbolic reasoning systems.
- Compare additional LLM architectures.

## References

- FOLIO: Natural Language Reasoning with First-Order Logic.
  https://github.com/Yale-LILY/FOLIO
- Qwen2.5.
  https://github.com/QwenLM/Qwen2.5
- Prover9 and Mace4.
  https://www.cs.unm.edu/~mccune/prover9/
- Ollama.
  https://ollama.com/

## Author

**Zineb Hadri**

Master's Student in Data, Knowledge and Hybrid AI (DKAI)
at Université Paris-Saclay.

- [GitHub](https://github.com/ZinebHadri)
- [Portfolio](https://zineb-portfolio-beta.vercel.app/)

## Project Status

Research in progress.

The implementation and preliminary development experiments
are complete. Independent evaluation and scientific
reporting are ongoing.
