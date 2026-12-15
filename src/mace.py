
import subprocess
import os
import re

MACE4_PATH = os.path.join(
    os.environ["LOCALAPPDATA"],
    "Programs",
    "Prover9-Mace4",
    "bin",
    "mace4.exe"
)


def find_model(formulas, timeout=10):

    formulas_text = "\n".join(
        formula.strip().rstrip(".") + "."
        for formula in formulas
    )

    mace_input = f"""
assign(max_seconds, {timeout}).
assign(max_models, 1).

formulas(assumptions).
{formulas_text}
end_of_list.
"""

    try:

        result = subprocess.run(
            [MACE4_PATH],
            input=mace_input,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout + 5
        )

        output = result.stdout + result.stderr

        if re.search(
            r"(?m)^\s*interpretation\s*\(\s*\d+\s*,",
            output
        ):
            status = "MODEL_FOUND"

        elif "exit (max_seconds)" in output:
            status = "TIMEOUT"

        elif "fatal error" in output.lower():
            status = "ERROR"

        else:
            status = "UNRESOLVED"

        return {
            "status": status,
            "output": output,
            "return_code": result.returncode
        }

    except subprocess.TimeoutExpired:

        return {
            "status": "TIMEOUT",
            "output": ""
        }

    except Exception as e:

        return {
            "status": "ERROR",
            "output": str(e)
        }
