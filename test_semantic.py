"""Offline tests for C5. Ollama and Prover9 are not needed."""

import json
import unittest
from unittest.mock import patch

import requests

import run_semantic
from src import semantic_validator


SOLVED = {
    "label": "True",
    "positive_proof": "PROVED",
    "negative_proof": "NOT_PROVED",
    "positive_model": "MODEL_FOUND",
    "negative_model": "UNRESOLVED"
}

UNREADABLE = {
    "label": "UNRESOLVED",
    "positive_proof": "ERROR",
    "negative_proof": "ERROR",
    "positive_model": "ERROR",
    "negative_model": "ERROR"
}


def make_row(**changes):

    row = {
        "problem_id": 1,
        "model": "qwen2.5:7b",
        "expected": "True",
        "predicted": "Unknown",
        "natural_language_premises":
            ["All cats meow.", "Tom is a cat."],
        "natural_language_conclusion": "Tom meows.",
        "gold_premises": ["GOLD_SECRET"],
        "gold_conclusion": "GOLD_SECRET",
        "final_validation_passed": True,
        "final_premises":
            ["all x (meows(x) -> cat(x))", "cat(tom)"],
        "final_conclusion": "meows(tom)",
        "positive_proof": "NOT_PROVED",
        "negative_proof": "NOT_PROVED",
        "positive_model": "MODEL_FOUND",
        "negative_model": "MODEL_FOUND",
        "error": None
    }

    row.update(changes)
    return row


REVISION = {
    "premises": ["all x (cat(x) -> meows(x))", "cat(tom)"],
    "conclusion": "meows(tom)"
}


class FakeLLM:
    """Answers back-translation, comparison and correction."""

    def __init__(self, verdict="DIFFERENT", revision=REVISION):
        self.prompts = []
        self.verdict = verdict
        self.revision = revision

    def __call__(self, prompt, model):

        self.prompts.append(prompt)

        if "Formula: " in prompt:
            return "Everything that meows is a cat."

        if "TEXT B" in prompt:
            wrong = "TEXT A: All cats meow.\nTEXT B: Everything"
            verdict = (
                self.verdict if wrong in prompt else "EQUIVALENT"
            )
            return json.dumps({
                "verdict": verdict,
                "reason": "The implication is reversed."
            })

        return json.dumps(self.revision)


def run(row, llm, reasoning=SOLVED):

    with (
        patch("src.semantic_validator.generate", llm),
        patch("src.corrector.generate", llm),
        patch("run_semantic.classify", return_value=reasoning)
        as solver
    ):
        result = run_semantic.run_problem(row)

    return result, solver


class SemanticValidationTests(unittest.TestCase):

    def test_reversed_implication_is_repaired(self):
        llm = FakeLLM()
        row = make_row()
        result, _ = run(row, llm)
        record = run_semantic.build_record(row, result, 1)

        self.assertEqual(result["revision_outcome"], "ADOPTED")
        self.assertEqual(result["predicted"], "True")
        self.assertTrue(record["improved"])
        self.assertEqual(record["semantic_errors_detected"], 1)

    def test_only_one_correction(self):
        llm = FakeLLM()
        run(make_row(), llm)
        corrections = [
            p for p in llm.prompts if "detected_errors" in p
        ]
        self.assertEqual(len(corrections), 1)
        self.assertIn("implication is reversed", corrections[0])

    def test_no_gold_or_label_in_prompts(self):
        llm = FakeLLM()
        run(make_row(expected="LABEL_SECRET"), llm)
        self.assertNotIn("SECRET", "".join(llm.prompts))

    def test_back_translation_is_blind(self):
        llm = FakeLLM()
        run(make_row(), llm)
        blind = [
            p for p in llm.prompts
            if "Formula: " in p
        ]
        self.assertEqual(len(blind), 3)
        self.assertNotIn("All cats meow", "".join(blind))

    def test_consistent_keeps_c3(self):
        result, solver = run(
            make_row(), FakeLLM(verdict="EQUIVALENT")
        )
        self.assertEqual(result["semantic_status"], "CONSISTENT")
        self.assertEqual(result["predicted"], "Unknown")
        solver.assert_not_called()

    def test_judge_error_does_not_trigger_correction(self):
        result, _ = run(make_row(), FakeLLM(verdict="MAYBE"))
        self.assertFalse(result["semantic_correction_attempted"])
        self.assertEqual(
            result["semantic_validation"]["judge_errors"], 1
        )

    def test_invalid_syntax_is_rejected(self):
        bad = {"premises": ["cat(tom"], "conclusion": "meows(tom)"}
        result, solver = run(make_row(), FakeLLM(revision=bad))
        self.assertEqual(
            result["revision_outcome"], "REJECTED_SYNTAX"
        )
        self.assertEqual(result["predicted"], "Unknown")
        solver.assert_not_called()

    def test_reordered_formulas_are_unchanged(self):
        row = make_row()
        same = {
            "premises": row["final_premises"][::-1],
            "conclusion": row["final_conclusion"]
        }
        result, solver = run(row, FakeLLM(revision=same))
        self.assertEqual(result["revision_outcome"], "UNCHANGED")
        solver.assert_not_called()

    def test_solver_error_is_rejected(self):
        result, _ = run(
            make_row(), FakeLLM(), reasoning=UNREADABLE
        )
        self.assertEqual(
            result["revision_outcome"], "REJECTED_SOLVER"
        )
        self.assertEqual(result["predicted"], "Unknown")

    def test_ineligible_problem_uses_no_llm(self):
        llm = FakeLLM()
        result, _ = run(
            make_row(
                final_validation_passed=False,
                predicted="VALIDATION_ERROR"
            ),
            llm
        )
        self.assertEqual(llm.prompts, [])
        self.assertEqual(result["predicted"], "VALIDATION_ERROR")

    def test_ollama_failure_is_not_hidden(self):
        def offline(prompt, model):
            raise requests.ConnectionError("offline")

        with self.assertRaises(requests.ConnectionError):
            run(make_row(), offline)

    def test_matching_handles_split_and_reordered(self):
        match = semantic_validator.match_formulas
        formulas = [
            "all x (bird(x) -> flies(x))",
            "doctor(sami)",
            "doctor(rana)"
        ]
        self.assertEqual(
            sorted(match("Sami and Rana are doctors.", formulas)),
            [1, 2]
        )
        self.assertEqual(match("All birds fly.", formulas), [0])
        self.assertEqual(match("Lina owns a boat.", formulas), [])

    def test_markdown_json(self):
        parsed = semantic_validator.parse_json(
            '```json\n{"verdict": "MISSING"}\n```'
        )
        self.assertEqual(parsed["verdict"], "MISSING")


if __name__ == "__main__":
    unittest.main()
