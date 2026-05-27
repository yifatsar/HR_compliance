from __future__ import annotations

import os


def generate_sql_from_question(question: str) -> str:
    """
    Placeholder HR "SQL agent".

    For now this is rule-based / keyword-based. Later you can swap the internals
    to an LLM-based agent.

    Optional:
      Set HR_SQL_AGENT_MODE=openai to use the existing OpenAI-based generator in
      hr_compliance/text_to_sql.py (requires OPENAI_API_KEY).
    """

    mode = os.environ.get("HR_SQL_AGENT_MODE", "rules").strip().lower()
    if mode == "openai":
        from hr_compliance.text_to_sql import generate_sql  # local module in this repo

        return generate_sql(question)

    q = (question or "").strip().lower()
    if not q:
        return "SELECT empid, firstname, lastname FROM employee_data LIMIT 20;"

    # Examples the HR user might ask:
    if "each department" in q or ("by department" in q and "count" in q):
        return (
            "SELECT departmenttype, COUNT(*) AS employee_count\n"
            "FROM employee_data\n"
            "GROUP BY departmenttype\n"
            "ORDER BY employee_count DESC;"
        )

    if "average salary" in q or "avg salary" in q:
        # Note: This dataset does not contain an employee salary column.
        # For demo purposes we use recruitment_data.desired_salary.
        return (
            "SELECT job_title, AVG(desired_salary) AS avg_desired_salary\n"
            "FROM recruitment_data\n"
            "WHERE desired_salary IS NOT NULL\n"
            "GROUP BY job_title\n"
            "ORDER BY avg_desired_salary DESC\n"
            "LIMIT 50;"
        )

    if ("joined after" in q) or ("hired after" in q) or ("started after" in q):
        # Very small heuristic for the demo (extract a 4-digit year if present).
        import re

        m = re.search(r"(19|20)\\d{2}", q)
        year = int(m.group(0)) if m else 2020
        return (
            "SELECT empid, firstname, lastname, startdate, departmenttype, title\n"
            "FROM employee_data\n"
            f"WHERE startdate >= DATE '{year}-01-01'\n"
            "ORDER BY startdate DESC\n"
            "LIMIT 200;"
        )

    if "training" in q and ("cost" in q or "spend" in q):
        return (
            "SELECT trainingprogramname, SUM(trainingcost) AS total_training_cost\n"
            "FROM training_and_development_data\n"
            "WHERE trainingcost IS NOT NULL\n"
            "GROUP BY trainingprogramname\n"
            "ORDER BY total_training_cost DESC\n"
            "LIMIT 50;"
        )

    # Default fallback query.
    return (
        "SELECT empid, firstname, lastname, title, departmenttype, startdate\n"
        "FROM employee_data\n"
        "ORDER BY startdate DESC\n"
        "LIMIT 50;"
    )

