from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from html import unescape
from typing import Any, Optional, Tuple


# Minimal "good enough for a demo" SQL validator.
#
# Security note: This is intentionally simple and should not be considered a real SQL
# security sandbox. It is a placeholder that you can later replace with a proper
# guardrail/tool.


_FORBIDDEN_WORDS = (
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "truncate",
    "create",
)

_FORBIDDEN_SQL_RE = re.compile(
    r"(^|[\s;])(" + "|".join(_FORBIDDEN_WORDS) + r")([\s;(]|$)", flags=re.IGNORECASE
)


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return text


def normalize_sql(sql: str) -> str:
    sql = _strip_code_fences(sql)
    sql = sql.strip()
    sql = re.sub(r"^\s*SQL\s*:\s*", "", sql, flags=re.IGNORECASE).strip()
    return sql


def validate_sql(sql: str) -> Tuple[bool, str]:
    """
    Validate SQL before execution.

    Rules:
    - Only allow a single read-only query (SELECT ... or WITH ... SELECT ...).
    - Block dangerous SQL commands such as INSERT/UPDATE/DELETE/DROP/ALTER/TRUNCATE/CREATE.

    Returns:
        (approved, reason)
    """

    normalized = normalize_sql(sql)
    if not normalized:
        return False, "Empty SQL."

    # Block multiple statements ("; ... ; ...").
    stripped = normalized.strip()
    stripped_no_trailing = stripped.rstrip(";").strip()
    if ";" in stripped_no_trailing:
        return False, "Multiple SQL statements are not allowed."

    if _FORBIDDEN_SQL_RE.search(normalized):
        return False, "Forbidden SQL command detected (read-only queries only)."

    # Accept either SELECT ... or WITH ... SELECT ...
    if not re.match(r"^(select\b|with\b)", normalized, flags=re.IGNORECASE):
        return False, "Only SELECT queries are allowed (WITH ... SELECT is allowed)."

    return True, "Approved."


# =========================
# Full request validation (SQL + compliance)
# =========================

ALLOWED_SOURCE_URLS: list[str] = [
    "https://artificialintelligenceact.eu/article/7/",
    "https://artificialintelligenceact.eu/article/97/",
    "https://artificialintelligenceact.eu/article/96/",
    "https://artificialintelligenceact.eu/article/49/",
    "https://artificialintelligenceact.eu/annex/3/",
]

MAX_CHARS_PER_SOURCE = int(os.environ.get("MAX_CHARS_PER_SOURCE", "7000"))
MAX_TOTAL_SOURCE_CHARS = int(os.environ.get("MAX_TOTAL_SOURCE_CHARS", "28000"))

_COMPLIANCE_SYSTEM_PROMPT = """You are a compliance validator for HR and employment-related data access requests.

You decide whether an HR request should be allowed to continue to SQL execution.

You receive:
- the HR user's natural language question
- the company location(s)
- the generated SQL query
- restricted legal source context

Use ONLY the provided restricted legal source context as external legal material.
Do not rely on other websites, assumptions, or unstated legal knowledge.

Your job:
- Identify whether the request creates compliance risk that should block SQL execution.
- Consider whether the HR question or SQL is trying to use sensitive/protected attributes, infer protected characteristics, rank/select/exclude people in a risky way, or perform employment-impacting decisions.
- Consider company location because it affects which legal/regulatory context may be relevant.
- If the request appears safe, allow it.
- If there is a risk, block it and explain the risk clearly.

Return ONLY valid JSON with exactly this schema:
{
  "allow": true or false,
  "risk_reason": string or null,
  "source_url": string or null,
  "source_excerpt": string or null
}

Rules:
- Do not include markdown.
- Do not include any text outside JSON.
- If allow=true, risk_reason, source_url, and source_excerpt must be null.
- If allow=false, risk_reason must be a clear short explanation.
- If allow=false and the risk is based on the restricted legal source context, include the most relevant source_url.
- source_excerpt should be short, maximum 300 characters, copied or paraphrased from the provided source context.
- If no exact source supports the risk, source_url and source_excerpt may be null, but risk_reason must still explain the concern.
"""

_COMPLIANCE_USER_PROMPT_TEMPLATE = """Validate this HR data access request.

Inputs:
- company_locations: {company_locations}
- hr_question: {hr_question}
- sql: {sql}

Restricted legal source context:
{restricted_source_context}

Allowed source URLs:
{allowed_source_urls}

Return strict JSON only.
"""


@dataclass(frozen=True)
class ValidationResult:
    allow: bool
    reason: str
    risk_reason: Optional[str]
    source_url: Optional[str]
    source_excerpt: Optional[str]
    sql_reason: str


def _get_env(name: str, *, default: Optional[str] = None) -> str:
    value = os.environ.get(name, default)
    if value is None or value == "":
        raise ValueError(f"Missing required environment variable: {name}")
    return value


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

    if url not in ALLOWED_SOURCE_URLS:
        raise ValueError(f"URL not allowed: {url}")

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 HR-compliance-validator/1.0",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )

    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        raw = response.read()
        charset = response.headers.get_content_charset() or "utf-8"
        html = raw.decode(charset, errors="replace")

    return strip_html_to_text(html)


@lru_cache(maxsize=1)
def build_allowed_sources_context() -> str:
    """
    Fetch and cache the exact legal pages we allow.

    Only the URLs inside ALLOWED_SOURCE_URLS are fetched.
    """

    sections: list[str] = []
    total_chars = 0
    ok_count = 0
    errors: list[str] = []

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
            ok_count += 1
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            UnicodeDecodeError,
            ValueError,
        ) as error:
            errors.append(f"{url}: {type(error).__name__}: {error}")

    if ok_count == 0:
        error_summary = "; ".join(errors) if errors else "unknown error"
        raise RuntimeError(
            "Failed to fetch restricted legal source context from allowed URLs. "
            f"Details: {error_summary}"
        )

    return "\n\n---\n\n".join(sections).strip()


def _render_compliance_user_prompt(
    *,
    hr_question: str,
    company_locations: list[str],
    sql: str,
    restricted_source_context: str,
) -> str:
    return _COMPLIANCE_USER_PROMPT_TEMPLATE.format(
        company_locations=json.dumps(company_locations, ensure_ascii=False),
        hr_question=hr_question or "",
        sql=sql or "",
        restricted_source_context=restricted_source_context,
        allowed_source_urls=json.dumps(ALLOWED_SOURCE_URLS, ensure_ascii=False, indent=2),
    )


def _get_response_output_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str):
        return text

    # Fallback for SDK variants: attempt to pull assistant content from output items.
    output = getattr(response, "output", None)
    if not isinstance(output, list):
        return ""

    def _get(item: Any, key: str) -> Any:
        if isinstance(item, dict):
            return item.get(key)
        return getattr(item, key, None)

    chunks: list[str] = []
    for item in output:
        if _get(item, "type") != "message":
            continue
        content = _get(item, "content")
        if not isinstance(content, list):
            continue
        for c in content:
            if _get(c, "type") != "output_text":
                continue
            chunk = _get(c, "text")
            if isinstance(chunk, str):
                chunks.append(chunk)

    return "\n".join(chunks).strip()


def _strip_json_wrappers(text: str) -> str:
    # Remove code fences and common prefixes while keeping content unchanged.
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()
    return cleaned.strip()


def _extract_first_json_object(text: str) -> Optional[str]:
    s = _strip_json_wrappers(text)
    start = s.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_string:
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            depth += 1
            continue
        if ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
            continue

    return None


def _parse_compliance_json(text: str) -> Optional[dict[str, Any]]:
    json_str = _extract_first_json_object(text)
    if json_str is None:
        return None

    try:
        obj = json.loads(json_str)
    except json.JSONDecodeError:
        return None

    if not isinstance(obj, dict):
        return None

    expected_keys = {"allow", "risk_reason", "source_url", "source_excerpt"}
    if set(obj.keys()) != expected_keys:
        return None

    allow = obj.get("allow")
    if not isinstance(allow, bool):
        return None

    for key in ("risk_reason", "source_url", "source_excerpt"):
        val = obj.get(key)
        if val is not None and not isinstance(val, str):
            return None

    if allow:
        if any(obj.get(k) is not None for k in ("risk_reason", "source_url", "source_excerpt")):
            return None
    else:
        risk_reason = obj.get("risk_reason")
        if not isinstance(risk_reason, str) or not risk_reason.strip():
            return None

    # If the model cites a URL, enforce that it is one of the allowed sources.
    source_url = obj.get("source_url")
    if source_url is not None and source_url not in ALLOWED_SOURCE_URLS:
        return None

    source_excerpt = obj.get("source_excerpt")
    if isinstance(source_excerpt, str) and len(source_excerpt) > 300:
        obj["source_excerpt"] = source_excerpt[:300]

    return obj


def _call_compliance_model(
    *,
    hr_question: str,
    company_locations: list[str],
    sql: str,
    restricted_source_context: str,
) -> str:
    openai_api_key = _get_env("OPENAI_API_KEY")
    model = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")

    try:
        from openai import OpenAI  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("OpenAI SDK is not available in this environment.") from e

    client = OpenAI(api_key=openai_api_key)
    user_prompt = _render_compliance_user_prompt(
        hr_question=hr_question,
        company_locations=company_locations,
        sql=sql,
        restricted_source_context=restricted_source_context,
    )

    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": _COMPLIANCE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        max_output_tokens=512,
    )

    return _get_response_output_text(response).strip()


def validate_request(hr_question: str, company_locations: list[str], sql: str) -> ValidationResult:
    approved, sql_reason = validate_sql(sql)
    if not approved:
        return ValidationResult(
            allow=False,
            reason="Blocked by SQL validation.",
            risk_reason=f"SQL validation failed: {sql_reason}",
            source_url=None,
            source_excerpt=None,
            sql_reason=sql_reason,
        )

    try:
        restricted_source_context = build_allowed_sources_context()
    except Exception as e:
        return ValidationResult(
            allow=False,
            reason="Blocked: restricted legal source fetching failed.",
            risk_reason=str(e),
            source_url=None,
            source_excerpt=None,
            sql_reason=sql_reason,
        )

    try:
        raw = _call_compliance_model(
            hr_question=hr_question,
            company_locations=company_locations,
            sql=sql,
            restricted_source_context=restricted_source_context,
        )
    except Exception as e:
        return ValidationResult(
            allow=False,
            reason="Blocked: compliance validation failed.",
            risk_reason=str(e),
            source_url=None,
            source_excerpt=None,
            sql_reason=sql_reason,
        )

    parsed = _parse_compliance_json(raw)
    if parsed is None:
        return ValidationResult(
            allow=False,
            reason="Compliance validation failed to return valid JSON.",
            risk_reason="Compliance validation failed to return valid JSON.",
            source_url=None,
            source_excerpt=None,
            sql_reason=sql_reason,
        )

    if parsed["allow"] is True:
        return ValidationResult(
            allow=True,
            reason="Approved.",
            risk_reason=None,
            source_url=None,
            source_excerpt=None,
            sql_reason=sql_reason,
        )

    return ValidationResult(
        allow=False,
        reason="Blocked by compliance validation.",
        risk_reason=parsed.get("risk_reason"),
        source_url=parsed.get("source_url"),
        source_excerpt=parsed.get("source_excerpt"),
        sql_reason=sql_reason,
    )
