#!/usr/bin/env python3
from __future__ import annotations

"""
Structure-aware hierarchical chunking for EU AI Act JSONL.

Input JSONL schema (one record per line):
  {"url": "...", "title": "...", "body": "..."}

Output JSONL schema (one chunk per line):
  {
    "chunk_id": "article_7_p2_c",
    "source_type": "article",
    "source_number": "7",
    "title": "Article 7: Amendments to Annex III",
    "url": "...",
    "paragraph": "2",
    "point": "c",
    "subpoint": null,
    "text": "...",
    "paragraph_context": "...",
    "article_context": "...",
    "parent_context": "..."
  }

Main rule:
  Legal structure first, token size second.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional


# --- Regexes / constants ---

TITLE_RE = re.compile(r"^(Article|Annex)\s+([0-9]+|[IVXLCDM]+)\s*:\s*(.+?)\s*$", re.I)

PARA_RE = re.compile(r"(?m)^\s*(?P<num>\d+)\.\s*")

# Any "(...)" marker at the start of a line.
LINE_MARKER_RE = re.compile(r"(?m)^\s*\((?P<token>[A-Za-z]+)\)\s*")

POINT_TOKEN_RE = re.compile(r"^[a-z]$")

# Lower roman numerals as typically used in EU drafting (romanettes).
ROMANETTES: set[str] = {
    "i",
    "ii",
    "iii",
    "iv",
    "v",
    "vi",
    "vii",
    "viii",
    "ix",
    "x",
    "xi",
    "xii",
    "xiii",
    "xiv",
    "xv",
    "xvi",
    "xvii",
    "xviii",
    "xix",
    "xx",
}


# --- IO ---

def read_jsonl(input_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {input_path}:{lineno}") from e
            if not isinstance(obj, dict):
                raise ValueError(f"Expected object per line at {input_path}:{lineno}")
            records.append(obj)
    return records


def write_jsonl(chunks: Iterable[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False, separators=(",", ": ")))
            f.write("\n")


# --- Cleaning / normalization ---

def clean_body(text: str) -> str:
    """
    Clean navigation / helper leftovers, while keeping structural newlines
    for paragraph/point detection.
    """

    if not text:
        return ""

    # Normalize newlines and common weird spaces.
    t = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")

    # Remove navigation arrows if they leaked in.
    t = t.replace("←", "").replace("→", "")

    # Drop known footer-ish junk if present.
    footer_line_re = re.compile(
        r"^(Feedback\b|Receive EU AI Act updates\b|Manage Consent\b)\s*$", re.I
    )

    lines: list[str] = []
    in_related_block = False
    for raw in t.splitlines():
        s = raw.strip()
        if not s:
            continue

        # "Related:" blocks (site-added) are not legal text. Skip until next numbered paragraph.
        if re.match(r"^Related\b", s, flags=re.I):
            in_related_block = True
            continue
        if in_related_block:
            if re.match(r"^\d+\.\s*", s):
                in_related_block = False  # fallthrough to handle this line
            else:
                continue

        if footer_line_re.match(s):
            break

        lines.append(s)

    # Collapse multiple blank lines already removed; keep one newline between kept lines.
    return "\n".join(lines).strip()


def _normalize_unit_text(text: str) -> str:
    """
    Normalize whitespace for chunk text (deterministic):
      - remove line wraps
      - remove spaces before punctuation
      - fix "Article 6 (3)" -> "Article 6(3)" when parenthesis starts with digits
    """

    t = re.sub(r"\s+", " ", text).strip()
    # Punctuation should be closed-up to the preceding word.
    t = re.sub(r"\s+([,.;:])", r"\1", t)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    # Fix common cross-reference formatting from line breaks: "Article 6 (3)" -> "Article 6(3)".
    t = re.sub(r"([A-Za-z0-9])\s+\((?=\d)", r"\1(", t)
    return t


def _short_context(text: str, max_chars: int = 240) -> Optional[str]:
    """
    Keep parent context short (1-2 lines max). Deterministic truncation.
    """

    t = _normalize_unit_text(text)
    if not t:
        return None
    if len(t) <= max_chars:
        return t

    # Prefer cutting on a boundary.
    cut_candidates = [":", ";", ".", ","]
    window = t[: max_chars + 1]
    cut_at = -1
    for ch in cut_candidates:
        pos = window.rfind(ch)
        if pos > cut_at and pos >= max_chars // 2:
            cut_at = pos
    if cut_at >= 0:
        return window[: cut_at + 1].rstrip()
    return window[:max_chars].rstrip() + "..."


# --- Title helpers ---

def detect_source_type(title: str) -> str:
    if not title:
        return "unknown"
    if title.lower().startswith("article "):
        return "article"
    if title.lower().startswith("annex "):
        return "annex"
    m = TITLE_RE.match(title.strip())
    if m:
        return m.group(1).lower()
    return "unknown"


def extract_source_number(title: str) -> Optional[str]:
    if not title:
        return None
    m = TITLE_RE.match(title.strip())
    if not m:
        return None
    return m.group(2)


def _source_number_for_id(source_number: Optional[str]) -> str:
    if not source_number:
        return "unknown"
    return re.sub(r"[^0-9a-z]+", "_", source_number.lower()).strip("_") or "unknown"


# --- Splitting ---

def split_numbered_paragraphs(body: str) -> list[tuple[str, str]]:
    """
    Return [(paragraph_number, paragraph_text_without_marker), ...]
    """

    matches = list(PARA_RE.finditer(body))
    if not matches:
        cleaned = body.strip()
        return [("0", cleaned)] if cleaned else []

    paras: list[tuple[str, str]] = []
    for idx, m in enumerate(matches):
        num = m.group("num")
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        chunk = body[start:end].strip()
        if chunk:
            paras.append((num, chunk))
    return paras


def split_points(paragraph_text: str) -> tuple[str, list[tuple[str, str]]]:
    """
    Split a paragraph into an intro (chapeau) and top-level letter points.

    Returns: (intro_text, [(point_letter, point_text_without_marker), ...])
    """

    matches = list(LINE_MARKER_RE.finditer(paragraph_text))
    if not matches:
        return paragraph_text.strip(), []

    # Select only top-level letter points (a)-(z).
    top_level: list[re.Match[str]] = []
    for idx, m in enumerate(matches):
        tok = m.group("token").strip()
        low = tok.lower()
        if not POINT_TOKEN_RE.match(low):
            continue

        # Disambiguate nested romanettes: "(i)" can be either a letter point or a roman subpoint.
        # If the next marker is a multi-letter romanette (e.g. "(ii)"), treat this "(i)" as roman,
        # hence NOT a top-level letter point.
        if low == "i" and idx + 1 < len(matches):
            nxt = matches[idx + 1].group("token").strip().lower()
            if nxt in ROMANETTES and len(nxt) > 1:
                continue

        top_level.append(m)

    if not top_level:
        return paragraph_text.strip(), []

    intro = paragraph_text[: top_level[0].start()].strip()
    points: list[tuple[str, str]] = []
    for idx, m in enumerate(top_level):
        label = m.group("token").strip().lower()
        start = m.end()
        end = top_level[idx + 1].start() if idx + 1 < len(top_level) else len(paragraph_text)
        text = paragraph_text[start:end].strip()
        if text:
            points.append((label, text))

    return intro, points


def split_nested_subpoints(point_text: str) -> tuple[str, list[tuple[str, str]]]:
    """
    Split a point into an intro and nested romanettes (i), (ii), ...

    Returns: (intro_text, [(romanette, subpoint_text_without_marker), ...])
    """

    matches = list(LINE_MARKER_RE.finditer(point_text))
    roman_matches: list[re.Match[str]] = []
    for idx, m in enumerate(matches):
        tok = m.group("token").strip().lower()
        if tok in ROMANETTES:
            roman_matches.append(m)

    if not roman_matches:
        return point_text.strip(), []

    # If there's only a single "(i)" and no "(ii)" etc, treat it as text (avoid over-splitting).
    has_multi = any(len(m.group("token").strip()) > 1 for m in roman_matches)
    if len(roman_matches) < 2 and not has_multi:
        return point_text.strip(), []

    intro = point_text[: roman_matches[0].start()].strip()
    subpoints: list[tuple[str, str]] = []
    for idx, m in enumerate(roman_matches):
        label = m.group("token").strip().lower()
        start = m.end()
        end = (
            roman_matches[idx + 1].start()
            if idx + 1 < len(roman_matches)
            else len(point_text)
        )
        text = point_text[start:end].strip()
        if text:
            subpoints.append((label, text))

    return intro, subpoints


# --- Chunk building ---

def _iter_chunks_for_record(record: dict[str, Any]) -> Iterator[dict[str, Any]]:
    url = str(record.get("url", "") or "").strip()
    title = str(record.get("title", "") or "").strip()
    body = clean_body(str(record.get("body", "") or ""))

    source_type = detect_source_type(title)
    source_number = extract_source_number(title) or "unknown"
    source_number_id = _source_number_for_id(source_number)

    article_context = title

    for para_num, para_text in split_numbered_paragraphs(body):
        para_intro, points = split_points(para_text)
        paragraph_context = _short_context(para_intro) if points else _short_context(para_text)

        parent_context = f"{article_context} | Paragraph {para_num}"
        if paragraph_context:
            parent_context = f"{parent_context}: {paragraph_context}"

        if not points:
            text = _normalize_unit_text(para_text)
            if not text:
                continue
            chunk_id = f"{source_type}_{source_number_id}_p{para_num}"
            yield {
                "chunk_id": chunk_id,
                "source_type": source_type,
                "source_number": str(source_number),
                "title": title,
                "url": url,
                "paragraph": str(para_num),
                "point": None,
                "subpoint": None,
                "text": text,
                "paragraph_context": paragraph_context,
                "article_context": article_context,
                "parent_context": parent_context,
            }
            continue

        for point_label, point_text in points:
            point_intro, subpoints = split_nested_subpoints(point_text)

            if subpoints:
                # Use the point chapeau as extra context; keep it short.
                point_context = _short_context(point_intro)
                sub_parent_context = parent_context
                if point_context:
                    sub_parent_context = f"{parent_context} | Point ({point_label}): {point_context}"

                for sub_label, sub_text in subpoints:
                    text = _normalize_unit_text(sub_text)
                    if not text:
                        continue
                    chunk_id = (
                        f"{source_type}_{source_number_id}_p{para_num}_{point_label}_{sub_label}"
                    )
                    yield {
                        "chunk_id": chunk_id,
                        "source_type": source_type,
                        "source_number": str(source_number),
                        "title": title,
                        "url": url,
                        "paragraph": str(para_num),
                        "point": point_label,
                        "subpoint": sub_label,
                        "text": text,
                        "paragraph_context": paragraph_context,
                        "article_context": article_context,
                        "parent_context": sub_parent_context,
                    }
                continue

            text = _normalize_unit_text(point_text)
            if not text:
                continue
            chunk_id = f"{source_type}_{source_number_id}_p{para_num}_{point_label}"
            yield {
                "chunk_id": chunk_id,
                "source_type": source_type,
                "source_number": str(source_number),
                "title": title,
                "url": url,
                "paragraph": str(para_num),
                "point": point_label,
                "subpoint": None,
                "text": text,
                "paragraph_context": paragraph_context,
                "article_context": article_context,
                "parent_context": parent_context,
            }


def build_chunks(record: dict[str, Any]) -> list[dict[str, Any]]:
    return list(_iter_chunks_for_record(record))


# --- Validation / CLI ---

def _validate_chunks(chunks: list[dict[str, Any]]) -> None:
    required = {"chunk_id", "title", "url", "text"}
    for idx, ch in enumerate(chunks):
        missing = [k for k in required if not ch.get(k)]
        if missing:
            raise ValueError(f"Chunk #{idx} missing required fields: {missing}")
        if not str(ch["text"]).strip():
            raise ValueError(f"Chunk #{idx} has empty text")


def main() -> int:
    ap = argparse.ArgumentParser(description="Hierarchical chunking for ai_act.jsonl")
    ap.add_argument(
        "input",
        nargs="?",
        default="data/ai_act.jsonl",
        help="Input JSONL path (default: data/ai_act.jsonl)",
    )
    ap.add_argument(
        "output",
        nargs="?",
        default="data/ai_act_chunks.jsonl",
        help="Output JSONL path (default: data/ai_act_chunks.jsonl)",
    )
    args = ap.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    records = read_jsonl(input_path)
    all_chunks: list[dict[str, Any]] = []
    for rec in records:
        all_chunks.extend(build_chunks(rec))

    _validate_chunks(all_chunks)
    write_jsonl(all_chunks, output_path)

    print(f"Input records: {len(records)}")
    print(f"Output chunks: {len(all_chunks)}")
    print("Example chunks (first 5):")
    for ch in all_chunks[:5]:
        print(json.dumps(ch, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

