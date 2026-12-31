import json
import math
import os
import re
import time

import pandas as pd
import sympy as sp
from dotenv import load_dotenv
from mistralai.client import Mistral
from mistralai.client.errors import SDKError

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(BASE_DIR, "datasets", "integralbench", "dataset.jsonl")

MODEL_NAME = "mistral-large-4-0"

OUTPUT_PATH = os.path.join(
    BASE_DIR, "eval", "integralbench", f"evaluation_{MODEL_NAME}.csv"
)

SUMMARY_PATH = os.path.join(
    BASE_DIR, "eval", "integralbench", f"evaluation_{MODEL_NAME}_summary.txt"
)


# Keep the same tolerance as in the original evaluation.
NUMERICAL_TOLERANCE = 1e-4

# Numerical answers should not require thousands of output tokens.
MAX_OUTPUT_TOKENS = 16384
RETRY_MAX_OUTPUT_TOKENS = 16384
MAX_ATTEMPTS = 1

x, y, z, t = sp.symbols("x y z t")

LOCAL_DICT = {
    "x": x,
    "y": y,
    "z": z,
    "t": t,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "asin": sp.asin,
    "arcsin": sp.asin,
    "acos": sp.acos,
    "arccos": sp.acos,
    "atan": sp.atan,
    "arctan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "asinh": sp.asinh,
    "acosh": sp.acosh,
    "atanh": sp.atanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "E": sp.E,
    "e": sp.E,
    "pi": sp.pi,
    "gamma": sp.gamma,
    "beta": sp.beta,
    "erf": sp.erf,
    "erfc": sp.erfc,
    "erfi": sp.erfi,
    "Si": sp.Si,
    "Ci": sp.Ci,
    "Ei": sp.Ei,
    "li": sp.li,
    "zeta": sp.zeta,
    "polylog": sp.polylog,
    "hyper": sp.hyper,
    "elliptic_k": sp.elliptic_k,
    "elliptic_e": sp.elliptic_e,
    "elliptic_f": sp.elliptic_f,
    "elliptic_pi": sp.elliptic_pi,
    "besselj": sp.besselj,
    "bessely": sp.bessely,
    "besseli": sp.besseli,
    "besselk": sp.besselk,
}

SYSTEM_PROMPT = """
You are a mathematical assistant evaluating definite integrals.

Calculate the numerical value of the definite integral supplied by the user.

Return ONLY a valid JSON object in exactly this format:
{
    "result_python": "numerical_value"
}

Rules:
- Return only the final numerical value, not a symbolic derivation.
- Do not provide explanations, reasoning, intermediate calculations, or steps.
- Aim for at least 15 significant decimal digits when possible.
- Do not return an unevaluated integral or an expression containing a free variable.
- The value must be valid Python/SymPy numeric syntax.
- Use a decimal number or a compact expression involving constants such as pi and E.
- Do not include Markdown or text outside the JSON object.
"""


# ============================================================
# DATASET LOADING
# ============================================================


def load_dataset(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        contents = file.read()

    if not contents.strip():
        return []

    if contents.lstrip().startswith("["):
        records = json.loads(contents)
    else:
        records = []
        for line_num, line in enumerate(contents.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSONL at line {line_num}: {error}"
                ) from error

    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise ValueError("Dataset must contain a list of JSON objects.")

    return records


# ============================================================
# LATEX VARIABLE EXTRACTION (METADATA ONLY)
# ============================================================


def extract_variables_from_latex(latex_problem):
    """Extract differential variables such as dx, dy, or dt."""
    if not isinstance(latex_problem, str):
        return ["x"]

    matches = re.findall(
        r"(?:\\mathrm\{d\}|\\text\{d\}|d)\s*([a-zA-Z])",
        latex_problem,
    )

    if not matches:
        return ["x"]

    return list(dict.fromkeys(matches))


# ============================================================
# MODEL RESPONSE PARSING
# ============================================================


def extract_json_from_text(response_text):
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Model returned an empty response.")

    cleaned = re.sub(
        r"```(?:json)?\s*(.*?)\s*```",
        r"\1",
        response_text,
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()

    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()

    decoder = json.JSONDecoder()

    for index, character in enumerate(cleaned):
        if character != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue

        if isinstance(obj, dict) and "result_python" in obj:
            return obj

    raise ValueError(
        "No valid JSON object with 'result_python' found: " f"{cleaned[:300]}"
    )


def get_message_text(message_content):
    """Handle string and content-block response formats."""
    if isinstance(message_content, str):
        return message_content

    if isinstance(message_content, list):
        parts = []
        for chunk in message_content:
            if isinstance(chunk, dict):
                value = chunk.get("text", "")
            else:
                value = getattr(chunk, "text", "")
            if isinstance(value, str):
                parts.append(value)
        return "".join(parts)

    return ""


# ============================================================
# NUMERICAL EVALUATION
# ============================================================


def evaluate_to_float(expression_text):
    if not isinstance(expression_text, str) or not expression_text.strip():
        raise ValueError("Model returned an empty numerical expression.")

    cleaned = expression_text.strip().replace("^", "**")
    expression = sp.sympify(cleaned, locals=LOCAL_DICT)

    # Reject expressions that still depend on a variable.
    if expression.free_symbols:
        raise ValueError(
            f"Model answer contains free variables: {expression.free_symbols}"
        )

    numeric_value = complex(expression.evalf(40))

    if abs(numeric_value.imag) > 1e-7:
        raise ValueError(
            f"Result has a non-negligible imaginary part: " f"{numeric_value.imag}"
        )

    value = float(numeric_value.real)

    if not math.isfinite(value):
        raise ValueError(f"Invalid non-finite numerical value: {value}")

    return value


def check_definite_integral(
    actual_output,
    expected_numerical,
    tolerance=NUMERICAL_TOLERANCE,
):
    actual_value = evaluate_to_float(actual_output)
    expected_value = float(expected_numerical)

    if not math.isfinite(expected_value):
        raise ValueError("Reference numerical answer is not finite.")

    absolute_difference = abs(actual_value - expected_value)

    # Same combined absolute/relative tolerance principle as the original file.
    is_correct = absolute_difference <= tolerance * max(1.0, abs(expected_value))

    return is_correct, absolute_difference, actual_value, expected_value


# ============================================================
# MISTRAL API
# ============================================================


def request_integral(problem, mistral):
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError("Dataset record has an empty or invalid problem.")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Calculate the numerical value of this definite integral "
                "with at least 15 significant digits when possible:\n\n"
                f"{problem}\n\n"
                "Return only the required JSON object."
            ),
        },
    ]

    last_error = None

    for attempt in range(MAX_ATTEMPTS):
        token_limit = MAX_OUTPUT_TOKENS if attempt == 0 else RETRY_MAX_OUTPUT_TOKENS

        try:
            response = mistral.chat.complete(
                model=MODEL_NAME,
                messages=messages,
                stream=False,
                temperature=0.0,
                max_tokens=token_limit,
                response_format={"type": "json_object"},
            )
        except SDKError as error:
            raise RuntimeError(f"Mistral API error: {error}") from error

        try:
            choice = response.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            content = get_message_text(choice.message.content)
        except (AttributeError, IndexError, TypeError) as error:
            raise ValueError(
                "Mistral API response does not contain message content."
            ) from error

        if finish_reason == "length":
            last_error = (
                f"Output truncated at max_tokens={token_limit} "
                f"(finish_reason={finish_reason!r})."
            )
            # Retry once with a larger output allowance.
            continue

        if not content.strip():
            raise ValueError(
                f"Mistral returned empty content " f"(finish_reason={finish_reason!r})."
            )

        parsed = extract_json_from_text(content)
        answer = parsed.get("result_python")

        if not isinstance(answer, (str, int, float)):
            raise ValueError("'result_python' must be a string or number.")

        return str(answer).strip()

    raise ValueError(last_error or "Could not obtain a complete response from Mistral.")


# ============================================================
# EVALUATE DATASET
# ============================================================


def evaluate_integrals_with_mistral(dataset, mistral):
    results = []

    for index, record in enumerate(dataset, start=1):
        problem_id = record.get("problem_number", index)
        source_category = record.get("source", "")
        difficulty = record.get("difficulty", "")
        problem = record.get("problem", "")
        symbolic_answer = record.get("symbolic_answer", "")
        numerical_answer = record.get("numerical_answer")

        variables_order = extract_variables_from_latex(problem)

        expected_output = (
            f"{numerical_answer} | {symbolic_answer}"
            if symbolic_answer
            else str(numerical_answer)
        )

        print(
            f"\n[{index}/{len(dataset)}] "
            f"Problem ID: {problem_id} | Source: {source_category}",
            flush=True,
        )

        started_at = time.perf_counter()

        result = {
            "id": problem_id,
            "category": source_category,
            "difficulty": difficulty,
            "prompt": problem,
            "integrand": problem,
            "variables_order": str(variables_order),
            "expected_output": expected_output,
            "symbolic_answer": symbolic_answer,
            "numerical_answer": numerical_answer,
            "model": MODEL_NAME,
            "actual_output": None,
            "actual_numeric": None,
            "correct": False,
            "difference": None,
            "time_seconds": None,
            "error_type": "",
            "error": "",
        }

        try:
            actual_output = request_integral(problem, mistral)
            result["actual_output"] = actual_output

            if numerical_answer is None or pd.isna(numerical_answer):
                raise ValueError("Missing 'numerical_answer' in dataset record.")

            correct, absolute_difference, actual_numeric, expected_numeric = (
                check_definite_integral(actual_output, numerical_answer)
            )

            result["actual_numeric"] = actual_numeric
            result["correct"] = correct
            result["difference"] = absolute_difference

            status = "Correct" if correct else "Incorrect"
            print(
                f"-> {status} | Pred: {actual_numeric:.10g} "
                f"vs Ref: {expected_numeric:.10g}"
            )

            if not correct:
                result["error_type"] = "incorrect_answer"
                result["error"] = (
                    f"Absolute difference: {absolute_difference:.8e}; "
                    f"tolerance: {NUMERICAL_TOLERANCE:.1e}"
                )
                print(
                    f"   Abs difference: {absolute_difference:.6e} "
                    f"| Raw output: {actual_output}"
                )

        except RuntimeError as error:
            result["error_type"] = "api_error"
            result["error"] = str(error)
            print(f"-> API ERROR: {error}")

        except ValueError as error:
            message = str(error)
            result["error_type"] = (
                "missing_reference"
                if "Missing 'numerical_answer'" in message
                else "invalid_response_or_answer"
            )
            result["error"] = message
            print(f"-> ERROR: {error}")

        except (TypeError, SyntaxError, sp.SympifyError) as error:
            result["error_type"] = "invalid_model_answer"
            result["error"] = str(error)
            print(f"-> INVALID ANSWER: {error}")

        except Exception as error:
            result["error_type"] = "unexpected_error"
            result["error"] = f"{type(error).__name__}: {error}"
            print(f"-> UNEXPECTED ERROR: {result['error']}")

        result["time_seconds"] = time.perf_counter() - started_at
        results.append(result)

    return results


# ============================================================
# SUMMARY
# ============================================================


def build_summary(results):
    if not results:
        return "No evaluation results."

    total = len(results)
    correct_count = sum(bool(item["correct"]) for item in results)
    average_time = sum(item["time_seconds"] for item in results) / total
    total_time = sum(item["time_seconds"] for item in results)

    lines = [
        "=" * 60,
        "EVALUATION SUMMARY (INTEGRALBENCH - MISTRAL)",
        "=" * 60,
        f"Model: {MODEL_NAME}",
        f"Total tasks: {total}",
        f"Correct answers: {correct_count}",
        f"Incorrect answers: {total - correct_count}",
        f"Accuracy: {correct_count / total * 100:.2f}%",
        f"Average time: {average_time:.2f}s",
        f"Total time: {total_time / 60:.2f} min",
    ]

    difficulty_groups = {}
    for item in results:
        difficulty = item.get("difficulty")
        if difficulty is None or difficulty == "":
            continue

        group = difficulty_groups.setdefault(
            difficulty, {"total": 0, "correct": 0, "time": 0.0}
        )
        group["total"] += 1
        group["correct"] += int(bool(item["correct"]))
        group["time"] += item["time_seconds"]

    if difficulty_groups:
        lines.extend(["", "RESULTS BY DIFFICULTY:"])
        for difficulty in sorted(difficulty_groups, key=lambda value: str(value)):
            group = difficulty_groups[difficulty]
            accuracy = group["correct"] / group["total"] * 100
            avg_time = group["time"] / group["total"]
            lines.append(
                f"{difficulty}: total={group['total']}, "
                f"correct={group['correct']}, "
                f"accuracy={accuracy:.2f}%, "
                f"average_time={avg_time:.2f}s"
            )

    error_counts = {}
    for item in results:
        error_type = item.get("error_type")
        if error_type:
            error_counts[error_type] = error_counts.get(error_type, 0) + 1

    if error_counts:
        lines.extend(["", "ERROR COUNTS:"])
        for error_type, count in sorted(error_counts.items()):
            lines.append(f"{error_type}: {count}")

    lines.extend(["", "=" * 60, "EVALUATION FINISHED", "=" * 60])
    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================


def main():
    load_dotenv()

    api_key = os.getenv("MISTRAL_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing API key. Set MISTRAL_API_KEY in the environment "
            "or in a .env file."
        )

    dataset = load_dataset(DATASET_PATH)

    print("=" * 60)
    print("MISTRAL INTEGRALBENCH EVALUATION (NUMERICAL ANSWERS)")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Loaded tasks: {len(dataset)}")

    if not dataset:
        raise ValueError("Dataset is empty; nothing to evaluate.")

    with Mistral(api_key=api_key) as mistral:
        evaluation_results = evaluate_integrals_with_mistral(dataset, mistral)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    results_df = pd.DataFrame(evaluation_results)
    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    summary = build_summary(evaluation_results)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as summary_file:
        summary_file.write(summary + "\n")

    print("\n" + summary)
    print(f"\nResults saved to:\n{OUTPUT_PATH}")
    print(f"Summary saved to:\n{SUMMARY_PATH}")


if __name__ == "__main__":
    main()
