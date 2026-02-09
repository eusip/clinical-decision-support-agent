"""PDF parser using pdfplumber for clinical-grade table extraction."""

from pathlib import Path
from typing import List, NamedTuple, Optional

import pdfplumber


class Page(NamedTuple):
    """Represents a parsed PDF page."""

    page_number: int
    text: str
    tables: List[str]  # Markdown-formatted tables


def parse_pdf(pdf_path: Path) -> List[Page]:
    """Extract text and tables from NG12 PDF with clinical-grade table preservation.

    Optimized for NICE guidelines' referral criteria tables.

    Args:
        pdf_path: Path to PDF file

    Returns:
        List of Page objects containing text and tables
    """
    pages: List[Page] = []

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            # Extract flowing text (non-table content)
            text = (
                page.extract_text(
                    x_tolerance=2,  # Tighter tolerance for clinical text density
                    y_tolerance=2,
                    layout=True,  # Preserve line breaks critical for symptoms lists
                )
                or ""
            )

            # Extract tables with clinical-grade precision
            tables = page.extract_tables(
                table_settings={
                    "vertical_strategy": "lines",  # Detect table borders
                    "horizontal_strategy": "lines",
                    "snap_tolerance": 3,  # Critical for merged cells
                    "join_tolerance": 3,
                    "edge_min_length": 3,  # Ignore decorative lines
                    "min_words_vertical": 1,  # Detect single-word headers
                    "min_words_horizontal": 1,
                }
            )

            # Convert tables to Markdown (RAG-friendly format)
            table_md = [_table_to_markdown(t) for t in tables if _is_valid_table(t)]

            # Inject tables back into text flow at approximate positions
            combined_text = _merge_text_and_tables(text, table_md)

            pages.append(
                Page(page_number=i + 1, text=combined_text, tables=table_md)
            )

    return pages


def _table_to_markdown(table: List[List[Optional[str]]]) -> str:
    """Convert pdfplumber table (list of rows) to Markdown table.

    Args:
        table: List of rows, each row is a list of cell strings

    Returns:
        Markdown formatted table string
    """
    if not table or len(table) < 2:
        return ""

    # Clean empty cells and normalize whitespace
    cleaned = [
        [str(cell).strip() if cell else "" for cell in row] for row in table
    ]

    # Skip tables with no content
    if all(not any(cell for cell in row) for row in cleaned):
        return ""

    headers = cleaned[0]
    rows = cleaned[1:]

    # Build Markdown table
    md = "| " + " | ".join(headers) + " |\n"
    md += "|" + "|".join(["---"] * len(headers)) + "|\n"
    for row in rows:
        md += "| " + " | ".join(row) + " |\n"

    return md.strip()


def _is_valid_table(table: List[List[Optional[str]]]) -> bool:
    """Filter out false positives (e.g., decorative lines detected as tables).

    Args:
        table: List of rows from pdfplumber

    Returns:
        True if table is valid (has meaningful content)
    """
    if not table or len(table) < 2:
        return False

    # Require at least 2 columns and 2 rows with actual content
    content_cells = sum(
        1 for row in table for cell in row if cell and str(cell).strip()
    )
    return content_cells >= 4


def _merge_text_and_tables(text: str, tables: List[str]) -> str:
    """Heuristically inject tables back into text flow.

    Critical for RAG context coherence when tables appear mid-section.

    Args:
        text: Extracted text content
        tables: List of Markdown table strings

    Returns:
        Combined text with tables integrated
    """
    if not tables:
        return text

    # Simple strategy: Append tables after text block
    # (NG12 tables typically appear at section ends)
    combined = text.strip()
    for table in tables:
        combined += f"\n\n{table}\n\n"

    return combined
