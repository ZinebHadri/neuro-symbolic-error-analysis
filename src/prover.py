
import subprocess
import os

PROVER9_PATH = os.path.join(
    os.environ["LOCALAPPDATA"],
    "Programs",
    "Prover9-Mace4",
    "bin",
    "prover9.exe"
)


def prove(premises, conclusion, timeout=10):

    premises_text = "\n".join(
        formula.strip().rstrip(".") + "."
        for formula in premises
    )

    prover_input = f"""
assign(max_seconds, {timeout}).

formulas(assumptions).
{premises_text}
end_of_list.

formulas(goals).
{conclusion.strip().rstrip(".")}.
end_of_list.
"""

    try:

        result = subprocess.run(
            [PROVER9_PATH],
            input=prover_input,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout + 5
        )

        output = result.stdout + result.stderr

        if "THEOREM PROVED" in output:
            status = "PROVED"

        elif result.returncode == 2:
            status = "NOT_PROVED"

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
