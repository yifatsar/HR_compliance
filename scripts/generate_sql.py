from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from hr_compliance.text_to_sql import generate_sql  # noqa: E402


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Generate Postgres SQL from natural language.")
    parser.add_argument("request", help="Natural-language request to translate into SQL.")
    parser.add_argument("--model", default=None, help="Override OPENAI_MODEL.")
    args = parser.parse_args(argv)

    sql = generate_sql(args.request, model=args.model)
    sys.stdout.write(sql)
    if not sql.endswith("\n"):
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
