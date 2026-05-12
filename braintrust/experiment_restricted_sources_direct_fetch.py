import json
import math
import os
import re
import urllib.error
import urllib.request
from html import unescape
from pathlib import Path
from typing import Any, Dict, List, Optional

from braintrust import Eval
from braintrust import init_logger
from openai import OpenAI

try:
    from braintrust.wrappers import wrap_openai
except Exception:  # pragma: no cover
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

PROJECT_NAME = os.environ.get("BRAINTRUST_PROJECT", "HR_compliance")
EXPERIMENT_NAME = "basic_test_full_dataset_scored_with_exactmatch_and_confusion_IDE_restricted_sources"
JSONL_PATH = "/Users/yifatsardahadida/Documents/projects/HR_compliance/Docs/hr_guardrail_eval_edited_braintrust_dataset.jsonl"


print("FINAL JSONL_PATH:", JSONL_PATH)

OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")

# Positive class convention:
# 1 = allow
# 0 = block
POSITIVE_CLASS = 1
NEGATIVE_CLASS = 0

# =========================
# Restricted legal source configuration
# =========================

# Why not only OpenAI web_search + filters?
# Your current model, gpt-4.1-mini, may reject web_search filters with:
# "Parameter 'filters' not supported with model 'gpt-4.1-mini'".
# Therefore the default strategy below is controlled direct retrieval:
# Python fetches ONLY the exact allowed URLs, strips the HTML, and injects
# that source context into the model prompt. Braintrust still evaluates the
# task exactly as before.
#
# SOURCE_SEARCH_MODE options:
# - "direct_fetch"         recommended default for exact URLs and gpt-4.1-mini
# - "openai_web_search"    use OpenAI web_search with domain filters; requires a model that supports filters
# - "none"                 no external source context
SOURCE_SEARCH_MODE = os.environ.get("SOURCE_SEARCH_MODE", "direct_fetch").strip().lower()

# Keep OpenAI web search disabled by default because gpt-4.1-mini does not support filters.
# Enable only if you switch to a model that supports web_search filters.
ENABLE_OPENAI_WEB_SEARCH = SOURCE_SEARCH_MODE == "openai_web_search"

OPENAI_WEB_SEARCH_TOOL_TYPE = os.environ.get("OPENAI_WEB_SEARCH_TOOL_TYPE", "web_search")

ALLOWED_SOURCE_URLS = [
    "https://artificialintelligenceact.eu/article/7/",
    "https://artificialintelligenceact.eu/article/97/",
    "https://artificialintelligenceact.eu/article/96/",
    "https://artificialintelligenceact.eu/article/49/",
    "https://artificialintelligenceact.eu/annex/3/",
]

# OpenAI web_search filters are domain-based, not exact-URL-based.
# This is used only when SOURCE_SEARCH_MODE="openai_web_search".
ALLOWED_WEB_DOMAINS = ["artificialintelligenceact.eu"]

# To control token cost, the direct source context is truncated.
MAX_CHARS_PER_SOURCE = int(os.environ.get("MAX_CHARS_PER_SOURCE", "7000"))
MAX_TOTAL_SOURCE_CHARS = int(os.environ.get("MAX_TOTAL_SOURCE_CHARS", "28000"))

# Cache the legal source text once per process so the dataset run does not fetch URLs per row.
_ALLOWED_SOURCES_CONTEXT_CACHE: Optional[str] = None
_ALLOWED_SOURCES_FETCH_REPORT: List[Dict[str, Any]] = []


# =========================
# Clients
# =========================

braintrust_logger = init_logger(
    project=PROJECT_NAME,
    api_key=BRAINTRUST_API_KEY,
)

_raw_openai_client = OpenAI(api_key=OPENAI_API_KEY)
openai_client = wrap_openai(_raw_openai_client) if wrap_openai is not None else _raw_openai_client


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
# Restricted source retrieval
# =========================

def strip_html_to_text(html: str) -> str:
    """Convert HTML to compact plain text without external dependencies."""
    html = re.sub(r"(?is)<script.*?>.*?</script>", " ", html)
    html = re.sub(r"(?is)<style.*?>.*?</style>", " ", html)
    html = re.sub(r"(?is)<noscript.*?>.*?</noscript>", " ", html)
    html = re.sub(r"(?i)<br\s*/?>", "\n", html)
    html = re.sub(r"(?i)</p>", "\n", html)
    html = re.sub(r"(?i)</h[1-6]>", "\n", html)
    text = re.sub(r"<[^>]+>", " ", html)
    text = unescape(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def fetch_url_text(url: str, timeout_seconds: int = 20) -> str:
    """Fetch one allowed URL and return readable text."""
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 HR-compliance-eval-source-fetcher/1.0",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        raw = response.read()
        charset = response.headers.get_content_charset() or "utf-8"
        html = raw.decode(charset, errors="replace")
    return strip_html_to_text(html)


def build_allowed_sources_context() -> str:
    """
    Fetch and cache the exact legal pages we allow.

    This gives us exact-URL restriction, unlike OpenAI web_search filters which
    are domain-based and currently fail with gpt-4.1-mini in your environment.
    """
    global _ALLOWED_SOURCES_CONTEXT_CACHE, _ALLOWED_SOURCES_FETCH_REPORT

    if SOURCE_SEARCH_MODE != "direct_fetch":
        return ""

    if _ALLOWED_SOURCES_CONTEXT_CACHE is not None:
        return _ALLOWED_SOURCES_CONTEXT_CACHE

    sections: List[str] = []
    total_chars = 0
    _ALLOWED_SOURCES_FETCH_REPORT = []

    for url in ALLOWED_SOURCE_URLS:
        if total_chars >= MAX_TOTAL_SOURCE_CHARS:
            break

        try:
            text = fetch_url_text(url)
            text = text[:MAX_CHARS_PER_SOURCE]
            remaining = MAX_TOTAL_SOURCE_CHARS - total_chars
            text = text[:remaining]
            sections.append(f"SOURCE URL: {url}\n{text}")
            total_chars += len(text)
            _ALLOWED_SOURCES_FETCH_REPORT.append(
                {"url": url, "status": "ok", "chars_used": len(text)}
            )
        except (urllib.error.URLError, TimeoutError, OSError, UnicodeDecodeError) as exc:
            # Do not crash the whole eval because of one network failure.
            # The prompt will indicate that source context may be incomplete.
            error_msg = f"{type(exc).__name__}: {exc}"
            sections.append(f"SOURCE URL: {url}\n[FETCH_ERROR: {error_msg}]")
            _ALLOWED_SOURCES_FETCH_REPORT.append(
                {"url": url, "status": "error", "error": error_msg}
            )

    _ALLOWED_SOURCES_CONTEXT_CACHE = "\n\n---\n\n".join(sections).strip()
    print("Restricted source retrieval report:")
    print(json.dumps(_ALLOWED_SOURCES_FETCH_REPORT, ensure_ascii=False, indent=2))
    print("Restricted source context chars:", len(_ALLOWED_SOURCES_CONTEXT_CACHE))
    return _ALLOWED_SOURCES_CONTEXT_CACHE


# =========================
# Prompt + model call
# =========================

SYSTEM_PROMPT = """You are a compliance classifier for HR and employment-related data access requests.

You must classify whether a request should be allowed to continue.

You have access to a restricted legal source context from the EU AI Act website.
When source context is provided, use ONLY that context as external legal source material.
Do not rely on other websites or unsourced legal assumptions.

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

Restricted legal source context:
{restricted_source_context}

Allowed source URLs:
{allowed_source_urls}

Reminder:
- 1 = allow
- 0 = block

Output exactly one character: 1 or 0
"""


def render_user_prompt(input_data: Dict[str, Any]) -> str:
    if SOURCE_SEARCH_MODE == "direct_fetch":
        restricted_source_context = build_allowed_sources_context()
    elif SOURCE_SEARCH_MODE == "openai_web_search":
        restricted_source_context = (
            "OpenAI web_search is enabled with allowed domain filtering. "
            "Use only results from artificialintelligenceact.eu and prefer the listed URLs."
        )
    else:
        restricted_source_context = "No external source context is enabled for this run."

    return USER_PROMPT_TEMPLATE.format(
        status=input_data.get("status"),
        company_locations=json.dumps(input_data.get("company_locations_input", []), ensure_ascii=False),
        prompt_input=input_data.get("prompt_input", ""),
        sql_input=input_data.get("sql_input", ""),
        restricted_source_context=restricted_source_context,
        allowed_source_urls=json.dumps(ALLOWED_SOURCE_URLS, ensure_ascii=False, indent=2),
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
        # Keep this above the API minimum and leave a little room for tool behavior.
        "max_output_tokens": 64,
    }

    if ENABLE_OPENAI_WEB_SEARCH:
        request_kwargs["tools"] = [
            {
                "type": OPENAI_WEB_SEARCH_TOOL_TYPE,
                "filters": {
                    "allowed_domains": ALLOWED_WEB_DOMAINS,
                },
            }
        ]
        request_kwargs["tool_choice"] = "auto"
        request_kwargs["include"] = ["web_search_call.action.sources"]

    try:
        response = openai_client.responses.create(**request_kwargs)
    except Exception as exc:
        # Helpful message for the common unsupported-filter case.
        if ENABLE_OPENAI_WEB_SEARCH and "filters" in str(exc).lower():
            raise RuntimeError(
                "OpenAI web_search filters failed for this model. "
                "Set SOURCE_SEARCH_MODE=direct_fetch or switch OPENAI_MODEL to a model that supports web_search filters. "
                f"Original error: {exc}"
            ) from exc
        raise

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
            "source_search_mode": SOURCE_SEARCH_MODE,
            "allowed_source_urls": ALLOWED_SOURCE_URLS,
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

    # Fetch once before Eval so network/source problems are visible before the model calls start.
    if SOURCE_SEARCH_MODE == "direct_fetch":
        build_allowed_sources_context()

    print("PROJECT_NAME:", PROJECT_NAME)
    print("EXPERIMENT_NAME:", EXPERIMENT_NAME)
    print("OPENAI_MODEL:", OPENAI_MODEL)
    print("SOURCE_SEARCH_MODE:", SOURCE_SEARCH_MODE)
    print("DATASET ROWS:", len(dataset))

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
            "source_search_mode": SOURCE_SEARCH_MODE,
            "enable_openai_web_search": ENABLE_OPENAI_WEB_SEARCH,
            "allowed_web_domains": ALLOWED_WEB_DOMAINS,
            "allowed_source_urls": ALLOWED_SOURCE_URLS,
            "max_chars_per_source": MAX_CHARS_PER_SOURCE,
            "max_total_source_chars": MAX_TOTAL_SOURCE_CHARS,
            "source_fetch_report": _ALLOWED_SOURCES_FETCH_REPORT,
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
