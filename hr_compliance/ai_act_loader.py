from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable, Optional


try:
    import httpx  # type: ignore
except Exception:  # pragma: no cover
    httpx = None  # type: ignore


_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_AI_ACT_H1_RE = re.compile(
    r"^#{1,6}\s+(Article|Annex)\s+([0-9]+|[IVXLCDM]+)\s*:\s*", re.IGNORECASE
)
_AI_ACT_TITLE_TEXT_RE = re.compile(
    r"^(Article|Annex)\s+([0-9]+|[IVXLCDM]+)\s*:\s*(.+?)\s*$", re.IGNORECASE
)


def _strip_md_links(text: str) -> str:
    # Convert inline markdown links like: [label](https://...) -> label
    return _MD_LINK_RE.sub(r"\1", text)


def _clean_lines(text: str) -> list[str]:
    lines = [ln.rstrip() for ln in text.splitlines()]
    # Trim surrounding empties.
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def _trim_to_ai_act_title(md: str) -> str:
    """Remove site chrome (incl. table of contents) by trimming everything before the H1 title."""

    lines = md.splitlines()
    for i, ln in enumerate(lines):
        if _AI_ACT_H1_RE.match(ln):
            return "\n".join(lines[i:]).strip()
    # Fallback: some extractors may output a plain title line without markdown heading markers.
    for i, ln in enumerate(lines):
        if re.match(r"^(Article|Annex)\s+([0-9]+|[IVXLCDM]+)\s*:\s+", ln.strip(), re.IGNORECASE):
            return "\n".join(lines[i:]).strip()
    return md.strip()


def extract_ai_act_title_from_html(html: str) -> Optional[str]:
    """Extract the visible page title (the H1 text) from the HTML."""

    try:
        from bs4 import BeautifulSoup  # type: ignore
    except Exception:
        return None

    soup = BeautifulSoup(html, "lxml")

    # Primary: first H1 that looks like "Article 97: ..."/"Annex III: ...".
    for h1 in soup.find_all("h1"):
        text = " ".join(h1.stripped_strings)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        m = _AI_ACT_TITLE_TEXT_RE.match(text)
        if m:
            return f"{m.group(1).title()} {m.group(2)}: {m.group(3).strip()}"

    # Fallback: OpenGraph title.
    og = soup.find("meta", attrs={"property": "og:title"})
    if og and og.get("content"):
        text = str(og.get("content") or "").strip()
        text = re.sub(r"\s+", " ", text).strip()
        # Common pattern: "Article 97: ... | EU Artificial Intelligence Act"
        text = re.sub(r"\s*\|\s*EU Artificial Intelligence Act\s*$", "", text).strip()
        m = _AI_ACT_TITLE_TEXT_RE.match(text)
        if m:
            return f"{m.group(1).title()} {m.group(2)}: {m.group(3).strip()}"
        return text or None

    return None


def fetch_html(url: str, timeout_s: float = 30.0) -> str:
    """Fetch HTML from a URL.

    Uses httpx when available for better defaults (redirects, timeouts).
    """

    if httpx is None:
        raise RuntimeError(
            "httpx is not installed. Install dependencies: pip install -r requirements.txt"
        )

    headers = {
        # Be a polite, explicit client.
        "User-Agent": "HR_compliance/ai-act-loader (+https://example.local)",
        "Accept": "text/html,application/xhtml+xml",
    }
    with httpx.Client(follow_redirects=True, timeout=timeout_s, headers=headers) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.text


def extract_main_markdown(html: str, url: str) -> str:
    """Extract main content as markdown.

    Primary strategy: trafilatura (best boilerplate removal).
    Fallback strategy: BeautifulSoup-based text extraction.
    """

    # 1) Prefer trafilatura when installed.
    try:
        import trafilatura  # type: ignore

        md = trafilatura.extract(
            html,
            url=url,
            output_format="markdown",
            favor_precision=True,
            include_comments=False,
            # Keep the anchor text but drop the href targets; for RAG we want clean text,
            # and URLs tend to add noise.
            include_links=False,
            include_tables=True,
            deduplicate=True,
        )
        if md and md.strip():
            return _trim_to_ai_act_title(md)
    except Exception:
        pass

    # 2) Fallback: basic HTML -> text conversion.
    try:
        from bs4 import BeautifulSoup  # type: ignore

        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        for tag in soup(["header", "footer", "nav", "aside", "form"]):
            tag.decompose()

        container = soup.find("main") or soup.find("article") or soup.body or soup
        text = container.get_text("\n")
        # Collapse excessive blank lines.
        lines = [ln.strip() for ln in text.splitlines()]
        out: list[str] = []
        blank = False
        for ln in lines:
            if not ln:
                if not blank:
                    out.append("")
                blank = True
                continue
            blank = False
            out.append(ln)
        return "\n".join(out).strip()
    except Exception as e:
        raise RuntimeError("Failed to extract content (missing deps?)") from e


@dataclass
class AiActDocument:
    url: str
    title: Optional[str] = None
    body: Optional[str] = None

    raw_markdown: Optional[str] = None


_TITLE_RE = re.compile(
    r"^#{1,6}\s+(Article|Annex)\s+([0-9]+|[IVXLCDM]+)\s*:\s*(.+?)\s*$",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^#{2,6}\s*(.+?)\s*$")


def _is_nav_line(line: str) -> bool:
    # WordPress pages often include small "Previous / Next" navigation lines inside the main content.
    # Remove only very short, navigation-like lines to avoid dropping legitimate legal text.
    normalized = re.sub(r"[^A-Za-z]+", " ", _strip_md_links(line)).strip().lower()
    return normalized in {"previous", "next", "previous next", "next previous"}


def _slice_section(lines: list[str], start_idx: int, end_idx: int) -> str:
    kept: list[str] = []
    for ln in lines[start_idx:end_idx]:
        if _is_nav_line(ln):
            continue
        # Drop site-added cross references which are not part of the legal text.
        # Example: "Related: Recital 54"
        cleaned = re.sub(r"\s*Related:\s.*$", "", ln, flags=re.IGNORECASE).rstrip()
        if cleaned:
            kept.append(cleaned)
    chunk = "\n".join(kept).strip()
    return chunk


def parse_ai_act_markdown(md: str, url: str) -> AiActDocument:
    """Parse markdown extracted from artificialintelligenceact.eu pages.

    The site has a consistent structure (title, entry-into-force metadata, Summary,
    then the legal text; some pages also include Suitable Recitals).

    This parser is intentionally tolerant (it works even if some fields are absent).
    """

    raw_lines = _clean_lines(md)

    # Hard-stop at footer-ish markers if present.
    footer_regexes = [
        # The site places "Feedback" after the article/annex content (and after Suitable Recitals when present).
        re.compile(r"^\s*Feedback\b", re.IGNORECASE),
        re.compile(r"^\s*Receive EU AI Act updates\b", re.IGNORECASE),
        re.compile(r"^\s*Manage Consent\b", re.IGNORECASE),
    ]

    lines: list[str] = []
    for ln in raw_lines:
        if any(rx.search(ln) for rx in footer_regexes):
            break
        lines.append(ln)

    # Find title line (H1 heading).
    title_idx = None
    title = None
    doc_type = "unknown"

    for i, ln in enumerate(lines):
        m = _TITLE_RE.match(ln)
        if m:
            title_idx = i
            doc_type = m.group(1).lower()
            title = f"{m.group(1).title()} {m.group(2)}: {m.group(3).strip()}"
            break

    # If extraction didn't preserve markdown headings, fall back to plain-text title.
    if title_idx is None:
        for i, ln in enumerate(lines):
            m2 = re.match(
                r"^(Article|Annex)\s+([0-9]+|[IVXLCDM]+)\s*:\s*(.+?)\s*$",
                _strip_md_links(ln).strip(),
                re.IGNORECASE,
            )
            if m2:
                title_idx = i
                doc_type = m2.group(1).lower()
                title = f"{m2.group(1).title()} {m2.group(2)}: {m2.group(3).strip()}"
                break

    doc = AiActDocument(
        url=url,
        title=title,
        raw_markdown=md,
    )

    if title_idx is None:
        # Give caller something rather than failing hard.
        doc.body = _strip_md_links("\n".join(lines)).strip() or None
        return doc

    # Locate headings for Summary / Suitable Recitals so we can exclude them from the body.
    summary_h_idx = None
    recitals_h_idx = None
    for i, ln in enumerate(lines):
        hm = _HEADING_RE.match(ln)
        if not hm:
            continue
        htxt = hm.group(1).strip().lower()
        if htxt == "summary" and summary_h_idx is None:
            summary_h_idx = i
        if htxt == "suitable recitals" and recitals_h_idx is None:
            recitals_h_idx = i

    summary_end_idx: Optional[int] = None
    if summary_h_idx is not None:
        # Summary ends at the first NOTE / generator line (or, as a fallback, when the legal text begins).
        summary_end_idx = len(lines)
        for j in range(summary_h_idx + 1, len(lines)):
            sj = _strip_md_links(lines[j]).strip()
            if not sj:
                continue
            low = sj.lower()
            if (
                low.startswith("generated by")
                or low.startswith("note:")
                or low.startswith("this webpage is a machine translation")
            ):
                summary_end_idx = j
                break
            if re.match(r"^\d+\.\s+", sj):
                summary_end_idx = j
                break

    # Body: exclude summary + generator/note noise, and stop before Suitable Recitals when present.
    # For articles, we start at the first numbered paragraph ("1. ...").
    # For annexes, we start at the first non-empty line after the NOTE/generator blocks.
    body_start = None
    for i in range(title_idx + 1, len(lines)):
        if (
            summary_h_idx is not None
            and summary_end_idx is not None
            and summary_h_idx <= i < summary_end_idx
        ):
            continue
        s = _strip_md_links(lines[i]).strip()
        if not s:
            continue
        if s.lower().startswith("generated by"):
            continue
        if s.lower().startswith("this webpage is a machine translation"):
            continue
        if s.lower().startswith("note:"):
            # Skip translation note block.
            continue
        if s.lower() == "copy url":
            continue
        if doc_type == "article":
            if re.match(r"^\d+\.\s+", s):
                body_start = i
                break
        elif doc_type == "annex":
            # Annexes often begin with an introductory sentence before the numbered points.
            body_start = i
            break

    if body_start is None:
        body_start = title_idx + 1

    # End body before Suitable Recitals heading if present.
    body_end = recitals_h_idx if recitals_h_idx is not None else len(lines)
    doc.body = _strip_md_links(_slice_section(lines, body_start, body_end)) or None

    return doc


def load_ai_act_documents(urls: Iterable[str]) -> list[AiActDocument]:
    docs: list[AiActDocument] = []
    for url in urls:
        html = fetch_html(url)
        html_title = extract_ai_act_title_from_html(html)
        md = extract_main_markdown(html, url=url)
        doc = parse_ai_act_markdown(md, url=url)
        if html_title:
            doc.title = html_title
        docs.append(doc)
    return docs


def dump_jsonl(docs: Iterable[AiActDocument], *, include_raw_markdown: bool = False) -> str:
    """Serialize docs as JSON Lines (one JSON object per line)."""

    lines: list[str] = []
    for d in docs:
        # Emit a minimal schema by default: only what we need for RAG.
        obj = {
            "url": d.url,
            "title": d.title,
            "body": d.body,
        }
        if include_raw_markdown:
            obj["raw_markdown"] = d.raw_markdown
        lines.append(json.dumps(obj, ensure_ascii=False))
    return "\n".join(lines) + "\n"
