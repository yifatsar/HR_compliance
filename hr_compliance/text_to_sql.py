from __future__ import annotations
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


TableName = str
ColumnName = str


@dataclass(frozen=True)
class HrSchema:
    tables: Mapping[TableName, Mapping[ColumnName, str]]
    join_hints: Sequence[str]

    def render_for_prompt(self) -> str:
        lines: List[str] = []
        for table_name in sorted(self.tables.keys()):
            lines.append(f"- {table_name}:")
            for col_name, col_type in self.tables[table_name].items():
                lines.append(f"  - {col_name} ({col_type})")
        if self.join_hints:
            lines.append("")
            lines.append("Join hints:")
            for hint in self.join_hints:
                lines.append(f"- {hint}")
        return "\n".join(lines).strip()

    def allowed_table_names(self) -> Sequence[str]:
        return sorted(self.tables.keys())


DEFAULT_HR_SCHEMA = HrSchema(
    tables={
        "employee_data": {
            "empid": "integer",
            "firstname": "text",
            "lastname": "text",
            "startdate": "date",
            "exitdate": "date",
            "title": "text",
            "supervisor": "text",
            "ademail": "text",
            "businessunit": "text",
            "employeestatus": "text",
            "employeetype": "text",
            "payzone": "text",
            "employeeclassificationtype": "text",
            "terminationtype": "text",
            "terminationdescription": "text",
            "departmenttype": "text",
            "division": "text",
            "dob": "date",
            "state": "text",
            "jobfunctiondescription": "text",
            "gendercode": "text",
            "locationcode": "text",
            "racedesc": "text",
            "maritaldesc": "text",
            "performancescore": "text",
            "currentemployeerating": "integer",
        },
        "recruitment_data": {
            "applicant_id": "integer",
            "application_date": "date",
            "first_name": "text",
            "last_name": "text",
            "gender": "text",
            "date_of_birth": "date",
            "phone_number": "text",
            "email": "text",
            "address": "text",
            "city": "text",
            "state": "text",
            "zip_code": "text",
            "country": "text",
            "education_level": "text",
            "years_of_experience": "integer",
            "desired_salary": "numeric(10,2)",
            "job_title": "text",
            "status": "text",
        },
        "training_and_development_data": {
            "employeeid": "integer",
            "trainingdate": "date",
            "trainingprogramname": "text",
            "trainingtype": "text",
            "trainingoutcome": "text",
            "location": "text",
            "trainer": "text",
            "trainingduration": "integer",
            "trainingcost": "numeric(10,2)",
        },
        "employee_survey_data": {
            "employee_id": "integer",
            "survey_date": "date",
            "engagement_score": "integer",
            "satisfaction_score": "integer",
            "work_life_balance_score": "integer",
        },
    },
    join_hints=(
        "training_and_development_data.employeeid = employee_data.empid",
        "employee_survey_data.employee_id = employee_data.empid",
    ),
)


_FORBIDDEN_SQL_RE = re.compile(
    r"(^|[\s;])("
    r"insert|update|delete|drop|alter|truncate|create|grant|revoke|comment|vacuum|analyze"
    r")([\s;(]|$)",
    flags=re.IGNORECASE,
)


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return text


def _normalize_sql(sql: str) -> str:
    sql = _strip_code_fences(sql)
    sql = sql.strip()
    sql = re.sub(r"^\s*SQL\s*:\s*", "", sql, flags=re.IGNORECASE).strip()
    return sql


def validate_read_only_sql(sql: str, *, allowed_tables: Sequence[str]) -> None:
    normalized = _normalize_sql(sql)
    if not normalized:
        raise ValueError("Model returned empty SQL.")

    if _FORBIDDEN_SQL_RE.search(normalized):
        raise ValueError("Generated SQL contains a forbidden non-read-only statement.")

    # Accept either SELECT ... or WITH ... SELECT ...
    starts_ok = bool(re.match(r"^(with\b|select\b)", normalized, flags=re.IGNORECASE))
    if not starts_ok:
        raise ValueError("Generated SQL must start with SELECT or WITH.")

    if allowed_tables:
        if not any(re.search(rf"\b{re.escape(t)}\b", normalized) for t in allowed_tables):
            raise ValueError(
                "Generated SQL does not reference any allowed table name. "
                "This usually indicates hallucinated schema."
            )


def _build_system_prompt() -> str:
    return (
        "You are a senior analytics engineer. Convert a natural-language HR question into a valid Postgres SQL query.\n"
        "\n"
        "Output rules (strict):\n"
        "- Output ONLY the SQL query text. No markdown. No backticks. No explanation.\n"
        "- Read-only only: you MUST produce a SELECT query (optionally using WITH ... SELECT).\n"
        "- Never use INSERT/UPDATE/DELETE/DROP/ALTER/TRUNCATE/CREATE/GRANT/REVOKE.\n"
        "- Use ONLY the tables and columns provided in the schema. Do not invent new names.\n"
        "- Prefer explicit column lists; avoid SELECT *.\n"
        "- If the question is not an aggregation, add LIMIT 200 by default (unless user explicitly asks for all rows).\n"
        "- Use Postgres date functions like CURRENT_DATE, AGE(), EXTRACT().\n"
    )


def _build_user_prompt(request_text: str, *, schema: HrSchema) -> str:
    examples = (
        "Examples (natural language -> SQL):\n"
        "1) Find all employees in the Engineering department who have been with the company more than 5 years\n"
        "SQL:\n"
        "SELECT empid, firstname, lastname, departmenttype, startdate\n"
        "FROM employee_data\n"
        "WHERE departmenttype = 'Software Engineering'\n"
        "  AND AGE(CURRENT_DATE, startdate) > INTERVAL '5 years'\n"
        "LIMIT 200;\n"
        "\n"
        "2) Show me the age distribution of employees across all departments\n"
        "SQL:\n"
        "SELECT\n"
        "  departmenttype,\n"
        "  CASE\n"
        "    WHEN EXTRACT(YEAR FROM AGE(CURRENT_DATE, dob)) BETWEEN 20 AND 29 THEN '20-29'\n"
        "    WHEN EXTRACT(YEAR FROM AGE(CURRENT_DATE, dob)) BETWEEN 30 AND 39 THEN '30-39'\n"
        "    WHEN EXTRACT(YEAR FROM AGE(CURRENT_DATE, dob)) BETWEEN 40 AND 49 THEN '40-49'\n"
        "    WHEN EXTRACT(YEAR FROM AGE(CURRENT_DATE, dob)) BETWEEN 50 AND 59 THEN '50-59'\n"
        "    ELSE '60+'\n"
        "  END AS age_group,\n"
        "  COUNT(*) AS employee_count\n"
        "FROM employee_data\n"
        "WHERE dob IS NOT NULL\n"
        "GROUP BY departmenttype, age_group\n"
        "ORDER BY departmenttype, age_group;\n"
        "\n"
        "3) List all female employees in the Sales department\n"
        "SQL:\n"
        "SELECT empid, firstname, lastname, departmenttype, gendercode\n"
        "FROM employee_data\n"
        "WHERE gendercode = 'Female'\n"
        "  AND departmenttype = 'Sales'\n"
        "LIMIT 200;\n"
    )

    return (
        "Schema (authoritative):\n"
        f"{schema.render_for_prompt()}\n"
        "\n"
        f"{examples}\n"
        "\n"
        "Now generate SQL for this request:\n"
        f"{request_text.strip()}\n"
    )


def _extract_text_from_openai_response(resp: object) -> str:
    # Support openai-python Responses API (preferred).
    output_text = getattr(resp, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text

    # Fall back to extracting text from `output` items.
    output = getattr(resp, "output", None)
    if isinstance(output, list):
        chunks: List[str] = []
        for item in output:
            if getattr(item, "type", None) == "output_text":
                content = getattr(item, "content", None)
                if isinstance(content, list):
                    for c in content:
                        text = getattr(c, "text", None)
                        if isinstance(text, str):
                            chunks.append(text)
        if chunks:
            return "".join(chunks)

    # Support chat.completions shape.
    choices = getattr(resp, "choices", None)
    if isinstance(choices, list) and choices:
        msg = getattr(choices[0], "message", None)
        content = getattr(msg, "content", None)
        if isinstance(content, str):
            return content

    raise RuntimeError("Unable to extract text from OpenAI response object.")


def generate_sql(
    request_text: str,
    *,
    schema: HrSchema = DEFAULT_HR_SCHEMA,
    model: Optional[str] = None,
    max_output_tokens: int = 500,
    temperature: float = 0.0,
) -> str:
    """
    Generate a read-only Postgres SQL query for the given request text.

    Returns only the SQL string.
    """

    try:
        from openai import OpenAI  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "openai is not installed in this Python environment.\n"
            "Recommended setup (virtualenv):\n"
            "  python3 -m venv .venv\n"
            "  source .venv/bin/activate\n"
            "  python -m pip install -r requirements.txt\n"
            "Then run:\n"
            "  python scripts/generate_sql.py \"...\""
        ) from e

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY env var is required.")

    chosen_model = model or os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")

    system_prompt = _build_system_prompt()
    user_prompt = _build_user_prompt(request_text, schema=schema)

    client = OpenAI(api_key=api_key)

    resp = None
    last_err: Optional[BaseException] = None
    # Prefer Responses API, but tolerate older client versions.
    try:
        resp = client.responses.create(  # type: ignore[attr-defined]
            model=chosen_model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )
    except Exception as e:  # pragma: no cover
        last_err = e
        resp = None

    if resp is None:
        try:
            resp = client.chat.completions.create(  # type: ignore[attr-defined]
                model=chosen_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_output_tokens,
                temperature=temperature,
            )
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "OpenAI call failed using both responses.create and chat.completions.create."
            ) from (last_err or e)

    sql = _extract_text_from_openai_response(resp)
    sql = _normalize_sql(sql)
    validate_read_only_sql(sql, allowed_tables=schema.allowed_table_names())

    # Normalize to include a trailing semicolon for consistency.
    if not sql.rstrip().endswith(";"):
        sql = f"{sql.rstrip()};"
    return sql
