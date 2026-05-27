from __future__ import annotations

import pandas as pd
import streamlit as st

from agent import generate_sql_from_question
from db import run_sql
from validator import validate_request


st.set_page_config(page_title="HR SQL Agent Demo", layout="wide")

st.title("HR SQL Agent (Demo)")
st.caption(
    "Type an HR question → generate SQL → validate it → execute against PostgreSQL → view results."
)

with st.form("ask_form"):
    question = st.text_input(
        "HR question",
        placeholder="e.g. How many employees are in each department?",
    )
    company_locations_raw = st.text_input(
        "Company location(s)",
        placeholder="EU, Israel, US, Germany, France",
        help="Comma-separated list, e.g. 'Germany, France'.",
    )
    submitted = st.form_submit_button("Ask")

if submitted:
    def _parse_company_locations(raw: str) -> list[str]:
        normalized = (raw or "").replace("\n", ",").replace(";", ",")
        parts = [p.strip() for p in normalized.split(",")]
        return [p for p in parts if p]

    st.subheader("User Question")
    st.write(question)

    company_locations = _parse_company_locations(company_locations_raw)
    st.subheader("Company Location(s)")
    st.write(company_locations if company_locations else "[]")

    sql = generate_sql_from_question(question)

    st.subheader("Generated SQL")
    st.code(sql, language="sql")

    validation_result = validate_request(
        hr_question=question,
        company_locations=company_locations,
        sql=sql,
    )
    st.subheader("Validation Status")
    if validation_result.allow:
        st.success(validation_result.reason)
        st.caption(f"SQL validation: {validation_result.sql_reason}")
    else:
        st.error(validation_result.reason)
        st.caption(f"SQL validation: {validation_result.sql_reason}")
        if validation_result.risk_reason:
            st.write("Risk reason:")
            st.write(validation_result.risk_reason)
        if validation_result.source_url:
            st.write("Source URL:")
            st.write(validation_result.source_url)
        if validation_result.source_excerpt:
            st.write("Source excerpt:")
            st.write(validation_result.source_excerpt)
        st.stop()

    st.subheader("Query Result")
    try:
        df = run_sql(sql)
    except Exception as e:
        st.error(f"SQL execution failed: {e}")
        st.stop()

    if df is None or df.empty:
        st.info("Query ran successfully, but returned no rows.")
        st.dataframe(pd.DataFrame(), width="stretch")
    else:
        st.dataframe(df, width="stretch")
