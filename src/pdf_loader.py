"""Load health insurance PDFs page by page, extracting both text and tables."""

from __future__ import annotations

import re
from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber
from pydantic import BaseModel, Field


class PageContent(BaseModel):
    """Extracted text and tables for a single PDF page."""

    page: int = Field(..., ge=1, description="1-based page number")
    text: str = Field(default="", description="Main text extracted via PyMuPDF")
    tables_markdown: list[str] = Field(
        default_factory=list, description="Tables extracted via pdfplumber"
    )
    combined_text: str = Field(
        default="", description="Text plus formatted tables for extraction"
    )


def _clean_text(raw: str) -> str:
    """Normalize excessive blank lines while keeping paragraph structure."""
    lines = [line.rstrip() for line in raw.splitlines()]
    text = "\n".join(lines)
    # Collapse 3+ consecutive newlines down to 2
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _format_table_as_markdown(table: list[list[str | None]]) -> str:
    """Convert a 2D pdfplumber table into a readable Markdown table."""
    cleaned_rows: list[list[str]] = []
    for row in table:
        cells = [(cell or "").replace("\n", " ").strip() for cell in row]
        if any(cells):
            cleaned_rows.append(cells)

    if not cleaned_rows:
        return ""

    # Pad rows to the same column count so Markdown renders cleanly
    col_count = max(len(row) for row in cleaned_rows)
    padded = [row + [""] * (col_count - len(row)) for row in cleaned_rows]

    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(row) + " |" for row in padded[1:]]
    return "\n".join([header, separator, *body])


def load_pdf_pages(pdf_path: str | Path) -> list[PageContent]:
    """Extract text (PyMuPDF) and tables (pdfplumber) for every page in a PDF."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    pages: list[PageContent] = []
    with fitz.open(path) as fitz_doc, pdfplumber.open(path) as plumber_doc:
        for idx in range(len(fitz_doc)):
            page_num = idx + 1
            raw_text = fitz_doc[idx].get_text("text") or ""
            cleaned_text = _clean_text(raw_text)

            raw_tables = plumber_doc.pages[idx].extract_tables() or []
            tables_md = [
                md for table in raw_tables if (md := _format_table_as_markdown(table))
            ]

            if tables_md:
                combined = (
                    f"{cleaned_text}\n\n[TABLES ON PAGE {page_num}]\n"
                    + "\n\n".join(tables_md)
                ).strip()
            else:
                combined = cleaned_text

            pages.append(
                PageContent(
                    page=page_num,
                    text=cleaned_text,
                    tables_markdown=tables_md,
                    combined_text=combined,
                )
            )

    return pages


def get_page_with_overlap(
    pages: list[PageContent], index: int, overlap_chars: int = 300
) -> str:
    """Return page text plus trailing characters from the previous page for boundary continuity."""
    current = pages[index]
    if index == 0 or overlap_chars <= 0:
        return current.combined_text

    prev_text = pages[index - 1].combined_text
    if not prev_text:
        return current.combined_text

    tail = prev_text[-overlap_chars:].strip()
    return (
        f"[CONTEXT FROM END OF PAGE {current.page - 1} — FOR CONTINUITY ONLY]\n"
        f"{tail}\n\n"
        f"[PAGE {current.page} CONTENT]\n"
        f"{current.combined_text}"
    )
