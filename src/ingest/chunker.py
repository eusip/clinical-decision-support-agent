"""Section-aware text chunker with variable chunk sizes.

Implements the chunking strategy from the implementation plan:
- Front Matter (pages 1-8): 2000 chars, 100 overlap
- Clinical sections (pages 9-82): 1000 chars, 200 overlap
- Reference sections (pages 83-95): 2000 chars, 100 overlap
"""

from typing import Dict, List, NamedTuple, Optional, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingest.pdf_parser import Page


class SectionConfig(NamedTuple):
    """Configuration for a document section."""

    start_page: int
    end_page: int
    section_name: str
    subsection: Optional[str]
    section_type: str  # "clinical" | "reference" | "front_matter"
    chunk_size: int
    chunk_overlap: int


class DocumentChunk(NamedTuple):
    """Represents a chunk of document text with rich metadata."""

    text: str
    page_number: int
    chunk_id: str
    metadata: dict


# Section hierarchy based on NG12 PDF structure (pages 1-95)
SECTION_HIERARCHY: List[SectionConfig] = [
    # Front Matter
    SectionConfig(1, 1, "Front Matter", "Title", "front_matter", 2000, 100),
    SectionConfig(2, 2, "Front Matter", "Your Responsibility", "front_matter", 2000, 100),
    SectionConfig(3, 5, "Front Matter", "Contents", "front_matter", 2000, 100),
    SectionConfig(6, 6, "Front Matter", "Overview", "front_matter", 2000, 100),
    SectionConfig(7, 8, "Front Matter", "Introduction", "front_matter", 2000, 100),
    # Clinical Core
    SectionConfig(9, 32, "Recommendations by Site", None, "clinical", 1000, 200),
    SectionConfig(33, 36, "Patient Support", None, "clinical", 1000, 200),
    SectionConfig(37, 82, "Recommendations by Symptom", None, "clinical", 1000, 200),
    # Reference Material
    SectionConfig(83, 85, "Reference", "Terms", "reference", 2000, 100),
    SectionConfig(86, 87, "Reference", "Research", "reference", 2000, 100),
    SectionConfig(88, 89, "Reference", "Rationale", "reference", 2000, 100),
    SectionConfig(90, 91, "Reference", "Context", "reference", 2000, 100),
    SectionConfig(92, 94, "Reference", "Information", "reference", 2000, 100),
]


def get_section_for_page(page_number: int) -> SectionConfig:
    """Get section configuration for a given page number.

    Args:
        page_number: Page number (1-indexed)

    Returns:
        SectionConfig for the page
    """
    for section in SECTION_HIERARCHY:
        if section.start_page <= page_number <= section.end_page:
            return section

    # Default to clinical settings if page not in hierarchy
    return SectionConfig(
        start_page=page_number,
        end_page=page_number,
        section_name="Unknown",
        subsection=None,
        section_type="clinical",
        chunk_size=1000,
        chunk_overlap=200,
    )


def chunk_pages(pages: List[Page]) -> List[DocumentChunk]:
    """Split pages into chunks with section-aware sizing and rich metadata.

    Implements variable chunk sizes based on document sections:
    - Front Matter (1-8): 2000 chars, 100 overlap (rarely queried)
    - Clinical sections (9-82): 1000 chars, 200 overlap (critical content)
    - Reference (83-95): 2000 chars, 100 overlap (definitions/context)

    Args:
        pages: List of Page objects from PDF parser

    Returns:
        List of DocumentChunk objects with rich metadata
    """
    chunks: List[DocumentChunk] = []
    chunk_global_index = 0

    # Group pages by section for boundary-aware chunking
    section_groups: Dict[Tuple[str, Optional[str]], List[Page]] = {}
    for page in pages:
        section = get_section_for_page(page.page_number)
        key = (section.section_name, section.subsection)
        if key not in section_groups:
            section_groups[key] = []
        section_groups[key].append(page)

    # Process each section group
    for (section_name, subsection), section_pages in section_groups.items():
        if not section_pages:
            continue

        # Get section config from first page
        section = get_section_for_page(section_pages[0].page_number)

        # Create section-specific splitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=section.chunk_size,
            chunk_overlap=section.chunk_overlap,
            separators=["\n\n| ", "\n\n", "\n", " ", ""],  # Protect tables
        )

        # Combine pages in this section
        section_text_parts = []
        page_map: List[int] = []  # Track which page each part came from

        for page in section_pages:
            if page.text.strip():
                section_text_parts.append(page.text)
                page_map.append(page.page_number)

        if not section_text_parts:
            continue

        section_text = "\n\n".join(section_text_parts)

        # Split the combined section text
        section_chunks = splitter.split_text(section_text)

        # Create DocumentChunk objects with rich metadata
        for i, chunk_text in enumerate(section_chunks):
            # Determine primary page for this chunk (approximate)
            # Use proportional allocation based on chunk position
            if len(section_chunks) == 1:
                primary_page = page_map[0] if page_map else section_pages[0].page_number
            else:
                # Approximate page based on chunk position
                chunk_ratio = i / len(section_chunks)
                page_idx = int(chunk_ratio * len(page_map))
                primary_page = page_map[min(page_idx, len(page_map) - 1)]

            # Determine if chunk contains a table
            has_table = "| " in chunk_text and "\n|" in chunk_text

            chunks.append(
                DocumentChunk(
                    text=chunk_text,
                    page_number=primary_page,
                    chunk_id=f"ng12_{primary_page:04d}_{chunk_global_index:04d}",
                    metadata={
                        "page_number": primary_page,
                        "section": section.section_name,
                        "subsection": section.subsection or "",
                        "section_type": section.section_type,
                        "has_table": has_table,
                        "chunk_index": i,
                        "section_chunk_count": len(section_chunks),
                    },
                )
            )
            chunk_global_index += 1

    return chunks


def get_citation_format(chunk: DocumentChunk) -> str:
    """Generate rich citation format for a chunk.

    Format: [NG12 > Section > Subsection, p.X]

    Args:
        chunk: DocumentChunk with metadata

    Returns:
        Formatted citation string
    """
    meta = chunk.metadata
    section = meta.get("section", "Unknown")
    subsection = meta.get("subsection", "")
    page = meta.get("page_number", 0)

    if subsection:
        return f"[NG12 > {section} > {subsection}, p.{page}]"
    else:
        return f"[NG12 > {section}, p.{page}]"


def get_section_stats(chunks: List[DocumentChunk]) -> dict:
    """Get statistics about chunked sections.

    Args:
        chunks: List of DocumentChunk objects

    Returns:
        Dict with section statistics
    """
    stats: Dict[str, dict] = {}

    for chunk in chunks:
        section = chunk.metadata.get("section", "Unknown")
        section_type = chunk.metadata.get("section_type", "unknown")

        if section not in stats:
            stats[section] = {
                "count": 0,
                "type": section_type,
                "pages": set(),
            }

        stats[section]["count"] += 1
        stats[section]["pages"].add(chunk.page_number)

    # Convert sets to sorted lists for JSON serialization
    for section in stats:
        stats[section]["pages"] = sorted(stats[section]["pages"])
        stats[section]["page_count"] = len(stats[section]["pages"])

    return stats
