from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Iterable, Mapping

import pandas as pd
from sqlalchemy import text

from db import get_engine


def _to_snake(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^\w]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def _clean_dataframe(df: pd.DataFrame, *, column_map: Mapping[str, str]) -> pd.DataFrame:
    df = df.copy()

    # Normalize column names first.
    df.columns = [_to_snake(c) for c in df.columns]
    if column_map:
        df = df.rename(columns=dict(column_map))

    # Strip whitespace from string columns (helps with values like "Production       ").
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype("string").str.strip()

    return df


def _parse_dates(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        if col in df.columns:
            # Store as DATE (not TIMESTAMP) to align with the demo schema.
            parsed = pd.to_datetime(df[col], errors="coerce", dayfirst=True)
            df[col] = parsed.dt.date
    return df


def load_table(
    csv_path: Path,
    *,
    table_name: str,
    column_map: Mapping[str, str],
    date_cols: Iterable[str] = (),
    if_exists: str = "replace",
) -> None:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df = _clean_dataframe(df, column_map=column_map)
    df = _parse_dates(df, date_cols)

    print(f"Loading {csv_path} -> {table_name} ({len(df):,} rows)")

    engine = get_engine()
    df.to_sql(
        table_name,
        con=engine,
        if_exists=if_exists,
        index=False,
        chunksize=1000,
        method="multi",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load Kaggle HR CSVs into PostgreSQL.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/hr"),
        help="Folder containing the Kaggle HR CSV files.",
    )
    parser.add_argument(
        "--if-exists",
        choices=["fail", "replace", "append"],
        default="replace",
        help="pandas.to_sql if_exists behavior (default: replace).",
    )
    args = parser.parse_args(argv)

    data_dir: Path = args.data_dir
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}\n"
            "Create it and place the Kaggle CSV files inside."
        )

    # Column mappings to match the schema used by hr_compliance/text_to_sql.py
    employee_column_map: Dict[str, str] = {
        "performance_score": "performancescore",
        "current_employee_rating": "currentemployeerating",
    }

    training_column_map: Dict[str, str] = {
        "employee_id": "employeeid",
        "training_date": "trainingdate",
        "training_program_name": "trainingprogramname",
        "training_type": "trainingtype",
        "training_outcome": "trainingoutcome",
        "training_duration_days": "trainingduration",
        "training_cost": "trainingcost",
    }

    survey_column_map: Dict[str, str] = {
        "employee_id": "employee_id",
        "survey_date": "survey_date",
        "engagement_score": "engagement_score",
        "satisfaction_score": "satisfaction_score",
        "work_life_balance_score": "work_life_balance_score",
    }

    recruitment_column_map: Dict[str, str] = {
        # the snake_case normalization already matches our target schema
    }

    # Expected filenames from the Kaggle dataset.
    employee_csv = data_dir / "employee_data.csv"
    recruitment_csv = data_dir / "recruitment_data.csv"
    training_csv = data_dir / "training_and_development_data.csv"
    engagement_csv = data_dir / "employee_engagement_survey_data.csv"

    if not employee_csv.exists():
        raise FileNotFoundError(f"Missing required CSV: {employee_csv}")

    # Required by your spec: load employee_data.csv into a table called "employees".
    load_table(
        employee_csv,
        table_name="employees",
        column_map=employee_column_map,
        date_cols=("startdate", "exitdate", "dob"),
        if_exists=args.if_exists,
    )

    # Compatibility view for the existing hr_compliance/text_to_sql.py schema.
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS employee_data;"))
        conn.execute(text("DROP TABLE IF EXISTS employee_data;"))
        conn.execute(text("CREATE VIEW employee_data AS SELECT * FROM employees;"))

    # Optional: load the other tables if present in the data folder.
    if recruitment_csv.exists():
        load_table(
            recruitment_csv,
            table_name="recruitment_data",
            column_map=recruitment_column_map,
            date_cols=("application_date", "date_of_birth"),
            if_exists=args.if_exists,
        )

    if training_csv.exists():
        load_table(
            training_csv,
            table_name="training_and_development_data",
            column_map=training_column_map,
            date_cols=("trainingdate",),
            if_exists=args.if_exists,
        )

    if engagement_csv.exists():
        # This repo's schema uses "employee_survey_data".
        load_table(
            engagement_csv,
            table_name="employee_survey_data",
            column_map=survey_column_map,
            date_cols=("survey_date",),
            if_exists=args.if_exists,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
