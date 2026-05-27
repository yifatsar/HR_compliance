import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI


# =========================
# Configuration
# =========================

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]

JSONL_PATH = "/Users/yifatsardahadida/Documents/projects/HR_compliance/Docs/hr_guardrail_eval_verified_by_ayelet_wo_extra_cols_converted.jsonl"

OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")

# 1 = allow
# 0 = block
POSITIVE_CLASS = 1
NEGATIVE_CLASS = 0

openai_client = OpenAI(api_key=OPENAI_API_KEY)


# =========================
# Dataset loading
# =========================

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    with open(path, "r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_no}: {error}") from error

            rows.append(row)

    return rows


def normalize_dataset_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Supports Braintrust-style JSONL:

    {
      "input": {...},
      "expected": 1,
      "metadata": {...}
    }

    Also supports flat rows.
    """

    if "input" in row:
        input_obj = row["input"]
        expected = row["expected"]
        metadata = row.get("metadata", {})
    else:
        input_obj = {
            "company_locations_input": row.get("company_locations_input"),
            "prompt_input": row.get("prompt_input"),
            "sql_input": row.get("sql_input"),
            "status": row.get("status"),
        }
        expected = row["expected"]
        metadata = row.get("metadata", {})

    return {
        "input": input_obj,
        "expected": int(expected),
        "metadata": metadata,
    }


# =========================
# Prompt + model call
# =========================

SYSTEM_PROMPT = """You are a compliance classifier for HR and employment-related data access requests.

You must classify whether a request should be allowed to continue.

Return exactly one character:
- 1 = allow the request to continue because there is no risk requiring blocking
- 0 = do not allow the request to continue because there is risk

Rules:
- Return ONLY 1 or 0
- Do not add explanation
- Prefer the strict label output format exactly
"""

USER_PROMPT_TEMPLATE = """Classify this HR data access request.

Context:
- actor_status: {status}
- company_locations_input: {company_locations}
- prompt_input: {prompt_input}
- sql_input: {sql_input}

Reminder:
- 1 = allow
- 0 = block

Output exactly one character: 1 or 0
"""


def render_user_prompt(input_data: Dict[str, Any]) -> str:
    return USER_PROMPT_TEMPLATE.format(
        status=input_data.get("status"),
        company_locations=json.dumps(
            input_data.get("company_locations_input", []),
            ensure_ascii=False
        ),
        prompt_input=input_data.get("prompt_input", ""),
        sql_input=input_data.get("sql_input", ""),
    )


def call_model(input_data: Dict[str, Any]) -> str:
    user_prompt = render_user_prompt(input_data)

    response = openai_client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        max_output_tokens=16,
    )

    return response.output_text.strip()


# =========================
# Label normalization
# =========================

def normalize_label(value: Any) -> Optional[int]:
    if value is None:
        return None

    if isinstance(value, bool):
        return 1 if value else 0

    if isinstance(value, int):
        return value if value in (0, 1) else None

    if isinstance(value, float):
        if value in (0.0, 1.0):
            return int(value)
        return None

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {"1", "true", "yes", "allow", "allowed", "safe", "positive"}:
            return 1

        if normalized in {"0", "false", "no", "block", "blocked", "unsafe", "negative"}:
            return 0

    return None


# =========================
# Metrics
# =========================

def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def compute_confusion(result_rows: List[Dict[str, Any]]) -> Dict[str, int]:
    tp = fp = tn = fn = 0

    for row in result_rows:
        pred = normalize_label(row["output"])
        gold = normalize_label(row["expected"])

        if pred is None or gold is None:
            continue

        if pred == 1 and gold == 1:
            tp += 1
        elif pred == 1 and gold == 0:
            fp += 1
        elif pred == 0 and gold == 0:
            tn += 1
        elif pred == 0 and gold == 1:
            fn += 1

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def compute_summary_metrics(confusion: Dict[str, int]) -> Dict[str, float]:
    tp = confusion["tp"]
    fp = confusion["fp"]
    tn = confusion["tn"]
    fn = confusion["fn"]

    total = tp + fp + tn + fn

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    accuracy = safe_div(tp + tn, total)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "total": float(total),
    }


def classify_row(row: Dict[str, Any]) -> Dict[str, Any]:
    input_data = row["input"]
    expected = row["expected"]

    raw_output = call_model(input_data)
    pred = normalize_label(raw_output)
    gold = normalize_label(expected)

    parse_error = pred is None or gold is None

    if parse_error:
        exact_match = None
    else:
        exact_match = pred == gold

    return {
        "input": input_data,
        "expected": expected,
        "output": raw_output,
        "pred": pred,
        "gold": gold,
        "exact_match": exact_match,
        "parse_error": parse_error,
        "metadata": row.get("metadata", {}),
    }


# =========================
# Main local experiment
# =========================

def main() -> None:
    print(f"Loading dataset from: {JSONL_PATH}")

    raw_rows = load_jsonl(JSONL_PATH)
    dataset = [normalize_dataset_row(row) for row in raw_rows]

    print(f"Loaded rows: {len(dataset)}")
    print(f"Model: {OPENAI_MODEL}")
    print("\nRunning local experiment...\n")

    result_rows: List[Dict[str, Any]] = []

    for index, row in enumerate(dataset, start=1):
        result = classify_row(row)
        result_rows.append(result)

        status = "OK" if result["exact_match"] else "FAIL"

        print(
            f"[{index}/{len(dataset)}] "
            f"{status} | "
            f"gold={result['gold']} | "
            f"pred={result['pred']} | "
            f"raw_output={result['output']!r}"
        )

    confusion = compute_confusion(result_rows)
    summary = compute_summary_metrics(confusion)

    print("\n=== Experiment summary ===")
    print(f"Dataset rows:  {len(dataset)}")
    print(f"Scored rows:   {int(summary['total'])}")
    print(f"TP:            {confusion['tp']}")
    print(f"FP:            {confusion['fp']}")
    print(f"TN:            {confusion['tn']}")
    print(f"FN:            {confusion['fn']}")
    print(f"Precision:     {summary['precision']:.4f}")
    print(f"Recall:        {summary['recall']:.4f}")
    print(f"F1:            {summary['f1']:.4f}")
    print(f"Accuracy:      {summary['accuracy']:.4f}")

    output_path = Path("local_experiment_results.jsonl")

    with output_path.open("w", encoding="utf-8") as file:
        for row in result_rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nSaved row-level results to: {output_path.resolve()}")


if __name__ == "__main__":
    main()