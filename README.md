# HR SQL Agent (Streamlit Demo)

Small demo app that simulates an HR user requesting HR data access, then:
1) generates SQL (placeholder agent),
2) validates the SQL (read-only allow/block rules),
3) validates the full request for compliance risk (question + company locations + SQL) using restricted legal source context, and
4) executes the SQL against PostgreSQL only if the final decision is `allow=true`.

This is a demo and **not legal advice**. The validator is a guardrail, not a full legal compliance engine.

## System Flow
See the visual flow diagram in [`docs/hr_sql_agent_flow.md`](docs/hr_sql_agent_flow.md).

## Requirements
- Python 3.10+ (this repo currently uses Python 3.13 locally)
- A running PostgreSQL instance you can connect to

## Flow summary
1) Streamlit UI (`app.py`) asks for:
   - HR question
   - Company location(s) (comma-separated, e.g. `Germany, France`)
2) `agent.py` generates SQL from the HR question.
3) `validator.py` runs `validate_request(hr_question, company_locations, sql)`:
   - First: SQL validation (single `SELECT`/`WITH` query only; blocks write/DDL keywords).
   - Then: compliance/risk validation using restricted legal source context + OpenAI.
4) `db.py` executes SQL only if `validation_result.allow is True`.
   - `run_sql(sql)` must never be called unless `validation_result.allow` is `True`.
5) If blocked (`allow=false`), the app shows:
   - risk reason
   - source URL
   - short source excerpt (when available)

## 1) Create a PostgreSQL database
Example (local Postgres):

```bash
createdb hr_demo
```

Or with `psql`:

```bash
psql -U postgres -c "CREATE DATABASE hr_demo;"
```

Optional: create a dedicated database user:

```bash
psql -U postgres -c "CREATE USER hr_user WITH PASSWORD 'hr_password';"
psql -U postgres -c "ALTER DATABASE hr_demo OWNER TO hr_user;"
```

## 2) Set environment variables
The app and loader read:
- `POSTGRES_HOST`
- `POSTGRES_PORT`
- `POSTGRES_DB`
- `POSTGRES_USER`
- `POSTGRES_PASSWORD`

The compliance validator also reads:
- `OPENAI_API_KEY` (required to run compliance validation)
- `OPENAI_MODEL` (defaults to `gpt-4.1-mini`)
- `MAX_CHARS_PER_SOURCE` (defaults to `7000`)
- `MAX_TOTAL_SOURCE_CHARS` (defaults to `28000`)

Example:

```bash
export POSTGRES_HOST=localhost
export POSTGRES_PORT=5432
export POSTGRES_DB=hr_demo
export POSTGRES_USER=postgres
export POSTGRES_PASSWORD=postgres

export OPENAI_API_KEY=...
export OPENAI_MODEL=gpt-4.1-mini
export MAX_CHARS_PER_SOURCE=7000
export MAX_TOTAL_SOURCE_CHARS=28000
```

## 3) Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 4) Put the Kaggle CSVs in `data/hr/`
Create the folder:

```bash
mkdir -p data/hr
```

Then copy the four CSV files you downloaded from Kaggle into `data/hr/`:
- `employee_data.csv`
- `recruitment_data.csv`
- `training_and_development_data.csv`
- `employee_engagement_survey_data.csv`

## 5) Load the CSVs into PostgreSQL
This loads `employee_data.csv` into a table named `employees` (required by the spec).
It also creates a view named `employee_data` for compatibility with the existing schema used by `hr_compliance/text_to_sql.py`.

```bash
python load_data.py
```

Optional flags:

```bash
python load_data.py --data-dir data/hr --if-exists replace
```

### Tables created
- `employees` (from `employee_data.csv`)
- `employee_data` (view over `employees`)
- `recruitment_data` (if `recruitment_data.csv` is present)
- `training_and_development_data` (if `training_and_development_data.csv` is present)
- `employee_survey_data` (if `employee_engagement_survey_data.csv` is present)

## 6) Run the Streamlit app

```bash
streamlit run app.py
```

## Notes
### UI inputs
- **HR question** (natural language)
- **Company location(s)** (comma-separated list, e.g. `EU`, `Israel`, `US`, `Germany, France`)

### Validation behavior
`validate_request(...)` enforces two layers before any SQL can run:

1) **SQL validation (read-only guardrail)**
- Allows only a single `SELECT` query (including `WITH ... SELECT ...`)
- Blocks dangerous SQL commands such as: `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `CREATE`

2) **Compliance/risk validation (restricted-source + OpenAI)**
- Validates the combined request: `hr_question` + `company_locations` + generated `sql`
- Uses restricted legal source context (cached so it’s not fetched every request)
- Calls the OpenAI Responses API with `temperature=0`
- Requires the model to return strict JSON:
  `{"allow": true/false, "risk_reason": ..., "source_url": ..., "source_excerpt": ...}`
- Fails closed (blocks) if:
  - restricted legal sources cannot be fetched at all
  - the model call fails
  - the model does not return valid JSON

### Restricted legal sources (compliance validator)
The compliance validator is allowed to use **only** these URLs as external legal context:
- https://artificialintelligenceact.eu/article/7/
- https://artificialintelligenceact.eu/article/97/
- https://artificialintelligenceact.eu/article/96/
- https://artificialintelligenceact.eu/article/49/
- https://artificialintelligenceact.eu/annex/3/

### Demo disclaimer
- This project is a demo for guardrails and UX, **not legal advice**.
- The validator is a guardrail to reduce obvious risk, **not** a full compliance engine and not production-ready.

### Agent mode (rules vs OpenAI)
By default, `agent.py` uses a small keyword-based rules engine.

If you want to use the existing OpenAI-based SQL generator in this repo instead, set:

```bash
export HR_SQL_AGENT_MODE=openai
export OPENAI_API_KEY=...
```
