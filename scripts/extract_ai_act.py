#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow running as a script without installing the package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from hr_compliance.ai_act_loader import dump_jsonl, load_ai_act_documents


DEFAULT_URLS = [
    "https://artificialintelligenceact.eu/article/7/",
    "https://artificialintelligenceact.eu/article/97/",
    "https://artificialintelligenceact.eu/article/96/",
    "https://artificialintelligenceact.eu/article/49/",
    "https://artificialintelligenceact.eu/annex/3/",
]


def _read_urls_file(path: Path) -> list[str]:
    urls: list[str] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        urls.append(s)
    return urls


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Fetch and extract EU AI Act pages from artificialintelligenceact.eu into JSONL."
    )
    ap.add_argument(
        "urls",
        nargs="*",
        help="URLs to fetch. If omitted, uses the 5 default URLs from the project.",
    )
    ap.add_argument(
        "--urls-file",
        type=Path,
        help="Optional text file with one URL per line (comments with # are ignored).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("data/ai_act.jsonl"),
        help="Output JSONL path (default: data/ai_act.jsonl).",
    )
    ap.add_argument(
        "--include-raw-markdown",
        action="store_true",
        help="Include raw_markdown in the output JSONL (larger, mostly for debugging).",
    )
    # Back-compat: earlier versions used --no-raw when raw markdown was included by default.
    ap.add_argument(
        "--no-raw",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    args = ap.parse_args()

    urls: list[str] = []
    if args.urls_file:
        urls.extend(_read_urls_file(args.urls_file))
    urls.extend(args.urls)
    if not urls:
        urls = list(DEFAULT_URLS)

    docs = load_ai_act_documents(urls)
    out_text = dump_jsonl(docs, include_raw_markdown=args.include_raw_markdown)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(out_text, encoding="utf-8")
    print(f"Wrote {len(docs)} docs -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
