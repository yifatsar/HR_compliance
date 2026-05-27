# HR SQL Agent — System Flow

```mermaid
flowchart TD
    A[HR user] --> B[Streamlit UI: app.py]
    B --> C[Inputs: HR question + company locations]
    C --> D[agent.py: generate_sql_from_question]
    D --> E[Generated SQL]

    E --> F[validator.py: validate_request]
    F --> G{SQL valid?}

    G -- No --> H[Block: show SQL validation reason]
    H --> Z[Stop (no SQL execution)]

    G -- Yes --> I[Build/reuse cached restricted legal source context]
    I --> J[OpenAI Responses API compliance validator]
    J --> K{"allow=true?"}

    K -- No --> L[Block: show risk reason + source URL + excerpt]
    L --> Z

    K -- Yes --> M[db.py: run_sql]
    M --> N[(PostgreSQL HR database)]
    N --> O[Query results dataframe]
    O --> P[Streamlit displays results]
```

