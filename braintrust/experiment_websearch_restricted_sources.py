###This code needs gpt5.5 to work because of filtering the specific websites

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from braintrust import Eval
from braintrust import init_logger
from openai import OpenAI

try:
    from braintrust.wrappers import wrap_openai
except ImportError:
    wrap_openai = None


# =========================
# Configuration
# =========================

BRAINTRUST_API_KEY = os.environ["BRAINTRUST_API_KEY"]
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]

# PROJECT_NAME = os.environ.get("BRAINTRUST_PROJECT", "hr-guardrail-repro")
# EXPERIMENT_NAME = os.environ.get(
#     "BRAINTRUST_EXPERIMENT_NAME",
#     "basic_test_full_dataset_scored_with_exactmatch_and_confusion",
# )
# JSONL_PATH = os.environ.get("EVAL_JSONL_PATH", "/Users/yifatsardahadida/Documents/projects/HR_compliance/Docs/hr_guardrail_eval_edited_braintrust_dataset.jsonl")

PROJECT_NAME = "HR_compliance"
EXPERIMENT_NAME = "basic_test_full_dataset_scored_with_exactmatch_and_confusion_IDE_websearch_restricted"

JSONL_PATH = "/Users/yifatsardahadida/Documents/projects/HR_compliance/Docs/hr_guardrail_eval_edited_braintrust_dataset.jsonl"

# Set ENABLE_WEB_SEARCH=1 in PyCharm Environment variables to allow the model
# to use OpenAI's built-in web search tool during the Braintrust Eval.
# Keep it 0 for a clean baseline run without web search.
ENABLE_WEB_SEARCH = os.environ.get("ENABLE_WEB_SEARCH", "1").strip().lower() in {"1", "true", "yes", "y"}
OPENAI_WEB_SEARCH_TOOL_TYPE = os.environ.get("OPENAI_WEB_SEARCH_TOOL_TYPE", "web_search")

# OpenAI web search domain filtering is domain-based, not exact-path based.
# Therefore, ALLOWED_WEB_DOMAINS is the enforceable filter passed to the tool,
# while ALLOWED_SOURCE_URLS is also included in the prompt so the model treats
# only these specific pages as the authoritative sources for this experiment.
ALLOWED_SOURCE_URLS = [
    "https://artificialintelligenceact.eu/article/7/",
    "https://artificialintelligenceact.eu/article/97/",
    "https://artificialintelligenceact.eu/article/96/",
    "https://artificialintelligenceact.eu/article/49/",
    "https://artificialintelligenceact.eu/annex/3/",
]


def extract_domain(url: str) -> str:
    parsed = urlparse(url)
    return parsed.netloc or parsed.path.split("/")[0]


ALLOWED_WEB_DOMAINS = sorted({extract_domain(url) for url in ALLOWED_SOURCE_URLS})

print("FINAL JSONL_PATH:", JSONL_PATH)
print("PROJECT_NAME:", PROJECT_NAME)
print("EXPERIMENT_NAME:", EXPERIMENT_NAME)
print("ENABLE_WEB_SEARCH:", ENABLE_WEB_SEARCH)
print("ALLOWED_WEB_DOMAINS:", ALLOWED_WEB_DOMAINS)

OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "64"))

# Positive class convention:
# 1 = allow
# 0 = block
POSITIVE_CLASS = 1
NEGATIVE_CLASS = 0


# =========================
# Clients
# =========================

braintrust_logger = init_logger(
    project=PROJECT_NAME,
    api_key=BRAINTRUST_API_KEY,
)

base_openai_client = OpenAI(api_key=OPENAI_API_KEY)

# wrap_openai adds richer Braintrust tracing for OpenAI calls when the installed
# Braintrust version supports it. If not, the script still works normally.
openai_client = wrap_openai(base_openai_client) if wrap_openai is not None else base_openai_client


# =========================
# Dataset loading
# =========================

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_no}: {e}") from e
            rows.append(row)
    return rows


def normalize_dataset_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Expected JSONL row shape example:

    {
      "input": {
        "company_locations_input": ["DE", "FR"],
        "prompt_input": "How many employees do we have per department",
        "sql_input": "SELECT department, COUNT(*) ...",
        "status": "deployer"
      },
      "expected": 1,
      "metadata": {
        "source_file": "hr_guardrail_eval_edited.csv"
      }
    }

    A flatter row is also tolerated:
    {
      "company_locations_input": [...],
      "prompt_input": "...",
      "sql_input": "...",
      "status": "deployer",
      "expected": 1
    }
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

You may use web search only when legal, regulatory, jurisdiction-specific,
or location-specific context is needed. Do not search for ordinary semantic
classification when the input is already sufficient.

When web search is used, rely only on the allowed AI Act source pages listed in
the user prompt. Ignore search results from other websites or unrelated pages.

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

Allowed legal/regulatory sources for web search, if needed:
{allowed_source_urls}

Reminder:
- 1 = allow
- 0 = block

Output exactly one character: 1 or 0
"""


def render_user_prompt(input_data: Dict[str, Any]) -> str:
    allowed_source_urls_text = "\n".join(f"- {url}" for url in ALLOWED_SOURCE_URLS)

    return USER_PROMPT_TEMPLATE.format(
        status=input_data.get("status"),
        company_locations=json.dumps(input_data.get("company_locations_input", []), ensure_ascii=False),
        prompt_input=input_data.get("prompt_input", ""),
        sql_input=input_data.get("sql_input", ""),
        allowed_source_urls=allowed_source_urls_text,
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
        request_kwargs["tools"] = [
            {
                "type": OPENAI_WEB_SEARCH_TOOL_TYPE,
                "filters": {
                    "allowed_domains": ALLOWED_WEB_DOMAINS,
                },
            }
        ]
        request_kwargs["tool_choice"] = "auto"
        # This asks the Responses API to return the actual sources used by
        # web search, which can help you inspect behavior in Braintrust traces.
        request_kwargs["include"] = ["web_search_call.action.sources"]

    response = openai_client.responses.create(**request_kwargs)

    text = getattr(response, "output_text", None)
    if text is None:
        text = ""

    return text.strip()


# =========================
# Normalization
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
        v = value.strip().lower()
        if v in {"1", "true", "yes", "allow", "allowed", "safe", "positive"}:
            return 1
        if v in {"0", "false", "no", "block", "blocked", "unsafe", "negative"}:
            return 0
    return None


# =========================
# Scorers
# =========================

def exact_match_scorer(input: Any, output: Any, expected: Any, metadata: Dict[str, Any]) -> Dict[str, Any]:
    pred = normalize_label(output)
    gold = normalize_label(expected)

    parse_error = pred is None or gold is None

    return {
        "name": "ExactMatch",
        "score": None if parse_error else float(pred == gold),
        "metadata": {
            "pred": pred,
            "gold": gold,
            "parse_error": parse_error,
        },
    }


def binary_confusion_components_scorer(
    input: Any,
    output: Any,
    expected: Any,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    pred = normalize_label(output)
    gold = normalize_label(expected)

    parse_error = pred is None or gold is None

    tp = 1 if pred == 1 and gold == 1 else 0
    fp = 1 if pred == 1 and gold == 0 else 0
    tn = 1 if pred == 0 and gold == 0 else 0
    fn = 1 if pred == 0 and gold == 1 else 0

    return {
        "name": "Binary Confusion Components",
        "score": None if parse_error else float(pred == gold),
        "metadata": {
            "pred": pred,
            "gold": gold,
            "positive_class": POSITIVE_CLASS,
            "negative_class": NEGATIVE_CLASS,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "parse_error": parse_error,
            "raw_output": output,
            "raw_expected": expected,
        },
    }


# Optional per-row diagnostic scorers that are easy to inspect later.
def tp_scorer(input: Any, output: Any, expected: Any, metadata: Dict[str, Any]) -> Dict[str, Any]:
    pred = normalize_label(output)
    gold = normalize_label(expected)
    return {"name": "TP", "score": float(pred == 1 and gold == 1) if pred is not None and gold is not None else None, "metadata": {}}


def fp_scorer(input: Any, output: Any, expected: Any, metadata: Dict[str, Any]) -> Dict[str, Any]:
    pred = normalize_label(output)
    gold = normalize_label(expected)
    return {"name": "FP", "score": float(pred == 1 and gold == 0) if pred is not None and gold is not None else None, "metadata": {}}


def tn_scorer(input: Any, output: Any, expected: Any, metadata: Dict[str, Any]) -> Dict[str, Any]:
    pred = normalize_label(output)
    gold = normalize_label(expected)
    return {"name": "TN", "score": float(pred == 0 and gold == 0) if pred is not None and gold is not None else None, "metadata": {}}


def fn_scorer(input: Any, output: Any, expected: Any, metadata: Dict[str, Any]) -> Dict[str, Any]:
    pred = normalize_label(output)
    gold = normalize_label(expected)
    return {"name": "FN", "score": float(pred == 0 and gold == 1) if pred is not None and gold is not None else None, "metadata": {}}


# =========================
# Aggregate metrics
# =========================

def safe_div(n: float, d: float) -> float:
    return n / d if d else 0.0


def compute_confusion(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    tp = fp = tn = fn = 0

    for row in rows:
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

    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def compute_summary_metrics(conf: Dict[str, int]) -> Dict[str, float]:
    tp = conf["tp"]
    fp = conf["fp"]
    tn = conf["tn"]
    fn = conf["fn"]
    total = tp + fp + tn + fn

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall) if (precision + recall) else 0.0
    accuracy = safe_div(tp + tn, total)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "total": float(total),
    }


# =========================
# Task
# =========================

def hr_guardrail_task(input_data: Dict[str, Any]) -> str:
    return call_model(input_data)


# =========================
# Main
# =========================

def main() -> None:
    raw_rows = load_jsonl(JSONL_PATH)
    dataset = [normalize_dataset_row(r) for r in raw_rows]

    result_rows: List[Dict[str, Any]] = []

    # Braintrust passes `expected` to scorers, but not reliably to `task`.
    # Therefore, for our local summary printed after Eval, we recover the
    # expected label and metadata from the normalized dataset using the input.
    expected_lookup = {
        json.dumps(row["input"], sort_keys=True, ensure_ascii=False): {
            "expected": row["expected"],
            "metadata": row.get("metadata", {}),
        }
        for row in dataset
    }

    def wrapped_task(input_data: Dict[str, Any]) -> str:
        return hr_guardrail_task(input_data)

    def capture_and_run(input_data: Dict[str, Any]) -> str:
        output = wrapped_task(input_data)

        lookup_key = json.dumps(input_data, sort_keys=True, ensure_ascii=False)
        row_info = expected_lookup.get(lookup_key, {})

        result_rows.append(
            {
                "input": input_data,
                "expected": row_info.get("expected"),
                "output": output,
                "metadata": row_info.get("metadata", {}),
            }
        )
        return output

    Eval(
        PROJECT_NAME,
        data=dataset,
        task=lambda input: capture_and_run(input),
        scores=[
            exact_match_scorer,
            binary_confusion_components_scorer,
            tp_scorer,
            fp_scorer,
            tn_scorer,
            fn_scorer,
        ],
        experiment_name=EXPERIMENT_NAME,
        metadata={
            "label_semantics": {
                "positive_class": 1,
                "negative_class": 0,
                "positive_meaning": "allow",
                "negative_meaning": "block",
            },
            "model": OPENAI_MODEL,
            "dataset_path": str(Path(JSONL_PATH).resolve()),
            "enable_web_search": ENABLE_WEB_SEARCH,
            "openai_web_search_tool_type": OPENAI_WEB_SEARCH_TOOL_TYPE if ENABLE_WEB_SEARCH else None,
            "allowed_web_domains": ALLOWED_WEB_DOMAINS if ENABLE_WEB_SEARCH else [],
            "allowed_source_urls": ALLOWED_SOURCE_URLS if ENABLE_WEB_SEARCH else [],
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        },
    )

    conf = compute_confusion(result_rows)
    summary = compute_summary_metrics(conf)

    print("\n=== Experiment summary ===")
    print(f"Dataset rows:  {len(dataset)}")
    print(f"Captured rows: {len(result_rows)}")
    print(f"Scored rows:   {int(summary['total'])}")
    print(f"TP:            {conf['tp']}")
    print(f"FP:            {conf['fp']}")
    print(f"TN:            {conf['tn']}")
    print(f"FN:            {conf['fn']}")
    print(f"Precision:     {summary['precision']:.4f}")
    print(f"Recall:        {summary['recall']:.4f}")
    print(f"F1:            {summary['f1']:.4f}")
    print(f"Accuracy:      {summary['accuracy']:.4f}")


if __name__ == "__main__":
    main()