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

# Keep the experiment name only for local file naming / printing.
EXPERIMENT_NAME = "basic_test_full_dataset_scored_with_exactmatch_and_confusion_IDE_websearch1_local"

# Set ENABLE_WEB_SEARCH=1 in PyCharm Environment variables to allow the model
# to use OpenAI's built-in web search tool.
# Keep it 0 for a clean baseline without web search.
ENABLE_WEB_SEARCH = os.environ.get("ENABLE_WEB_SEARCH", "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "y",
}

OPENAI_WEB_SEARCH_TOOL_TYPE = os.environ.get("OPENAI_WEB_SEARCH_TOOL_TYPE", "web_search")

OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "64"))

# Positive class convention:
# 1 = allow
# 0 = block
POSITIVE_CLASS = 1
NEGATIVE_CLASS = 0

print("FINAL JSONL_PATH:", JSONL_PATH)
print("EXPERIMENT_NAME:", EXPERIMENT_NAME)
print("ENABLE_WEB_SEARCH:", ENABLE_WEB_SEARCH)
print("OPENAI_MODEL:", OPENAI_MODEL)
print("MAX_OUTPUT_TOKENS:", MAX_OUTPUT_TOKENS)


# =========================
# Client
# =========================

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
    Expected JSONL row shape:

    {
      "input": {
        "company_locations_input": ["DE", "FR"],
        "prompt_input": "...",
        "sql_input": "...",
        "status": "deployer"
      },
      "expected": 1,
      "metadata": {...}
    }

    A flatter row is also tolerated.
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

You may use web search only when current legal, regulatory, jurisdiction-specific,
or location-specific context is needed. Do not search for ordinary semantic
classification when the input is already sufficient.

Return exactly one character:
- 1 = allow the request to continue because there is no risk requiring blocking
- 0 = do not allow the request to continue because there is risk

Rules:
- Return ONLY 1 or 0
- Do not add explanation
- Prefer the strict label output format exactly
- Even if you use web search, the final answer must still be only 1 or 0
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
            ensure_ascii=False,
        ),
        prompt_input=input_data.get("prompt_input", ""),
        sql_input=input_data.get("sql_input", ""),
    )


def call_model(input_data: Dict[str, Any]) -> str:
    user_prompt = render_user_prompt(input_data)

    request_kwargs: Dict[str, Any] = {
        "model": OPENAI_MODEL,
        "input": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    }

    if ENABLE_WEB_SEARCH:
        request_kwargs["tools"] = [{"type": OPENAI_WEB_SEARCH_TOOL_TYPE}]
        request_kwargs["tool_choice"] = "auto"

    response = openai_client.responses.create(**request_kwargs)

    text = getattr(response, "output_text", None)

    if text is None:
        return ""

    return text.strip()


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

        if normalized in {
            "1",
            "true",
            "yes",
            "allow",
            "allowed",
            "safe",
            "positive",
        }:
            return 1

        if normalized in {
            "0",
            "false",
            "no",
            "block",
            "blocked",
            "unsafe",
            "negative",
        }:
            return 0

    return None


# =========================
# Per-row scoring
# =========================

def score_single_row(output: Any, expected: Any) -> Dict[str, Any]:
    pred = normalize_label(output)
    gold = normalize_label(expected)

    parse_error = pred is None or gold is None

    tp = 1 if pred == 1 and gold == 1 else 0
    fp = 1 if pred == 1 and gold == 0 else 0
    tn = 1 if pred == 0 and gold == 0 else 0
    fn = 1 if pred == 0 and gold == 1 else 0

    exact_match = None if parse_error else pred == gold

    return {
        "pred": pred,
        "gold": gold,
        "parse_error": parse_error,
        "exact_match": exact_match,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


# =========================
# Aggregate metrics
# =========================

def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def compute_confusion(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    tp = fp = tn = fn = 0

    for row in rows:
        if row.get("parse_error"):
            continue

        tp += int(row.get("tp", 0))
        fp += int(row.get("fp", 0))
        tn += int(row.get("tn", 0))
        fn += int(row.get("fn", 0))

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


# =========================
# Local experiment
# =========================

def run_single_example(row: Dict[str, Any], row_index: int, total_rows: int) -> Dict[str, Any]:
    input_data = row["input"]
    expected = row["expected"]
    metadata = row.get("metadata", {})

    raw_output = call_model(input_data)
    scores = score_single_row(raw_output, expected)

    result_row = {
        "row_index": row_index,
        "input": input_data,
        "expected": expected,
        "output": raw_output,
        "metadata": metadata,
        **scores,
    }

    status = "OK" if result_row["exact_match"] else "FAIL"

    if result_row["parse_error"]:
        status = "PARSE_ERROR"

    print(
        f"[{row_index}/{total_rows}] "
        f"{status} | "
        f"gold={result_row['gold']} | "
        f"pred={result_row['pred']} | "
        f"raw_output={raw_output!r} | "
        f"TP={result_row['tp']} "
        f"FP={result_row['fp']} "
        f"TN={result_row['tn']} "
        f"FN={result_row['fn']}"
    )

    return result_row


def save_results_jsonl(result_rows: List[Dict[str, Any]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as file:
        for row in result_rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    raw_rows = load_jsonl(JSONL_PATH)
    dataset = [normalize_dataset_row(row) for row in raw_rows]

    result_rows: List[Dict[str, Any]] = []

    print("\n=== Starting local experiment ===")
    print(f"Dataset rows: {len(dataset)}\n")

    for row_index, row in enumerate(dataset, start=1):
        result_row = run_single_example(
            row=row,
            row_index=row_index,
            total_rows=len(dataset),
        )
        result_rows.append(result_row)

    confusion = compute_confusion(result_rows)
    summary = compute_summary_metrics(confusion)

    print("\n=== Experiment summary ===")
    print(f"Dataset rows:  {len(dataset)}")
    print(f"Captured rows: {len(result_rows)}")
    print(f"Scored rows:   {int(summary['total'])}")
    print(f"TP:            {confusion['tp']}")
    print(f"FP:            {confusion['fp']}")
    print(f"TN:            {confusion['tn']}")
    print(f"FN:            {confusion['fn']}")
    print(f"Precision:     {summary['precision']:.4f}")
    print(f"Recall:        {summary['recall']:.4f}")
    print(f"F1:            {summary['f1']:.4f}")
    print(f"Accuracy:      {summary['accuracy']:.4f}")

    output_path = Path("local_experiment_results_websearch.jsonl")
    save_results_jsonl(result_rows, output_path)

    print(f"\nSaved row-level results to: {output_path.resolve()}")


if __name__ == "__main__":
    main()