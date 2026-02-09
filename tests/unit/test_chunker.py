"""Unit tests for section-aware chunker."""

import pytest

from src.ingest.chunker import (
    chunk_pages,
    get_section_for_page,
    get_citation_format,
    get_section_stats,
    SectionConfig,
    DocumentChunk,
    SECTION_HIERARCHY,
)
from src.ingest.pdf_parser import Page


class TestGetSectionForPage:
    """Tests for section lookup."""

    def test_front_matter_pages(self):
        """Test front matter section detection."""
        section = get_section_for_page(1)
        assert section.section_name == "Front Matter"
        assert section.section_type == "front_matter"
        assert section.chunk_size == 2000

        section = get_section_for_page(5)
        assert section.section_name == "Front Matter"

    def test_clinical_section_pages(self):
        """Test clinical section detection."""
        section = get_section_for_page(10)
        assert section.section_name == "Recommendations by Site"
        assert section.section_type == "clinical"
        assert section.chunk_size == 1000

        section = get_section_for_page(45)
        assert section.section_name == "Recommendations by Symptom"
        assert section.section_type == "clinical"

    def test_reference_section_pages(self):
        """Test reference section detection."""
        section = get_section_for_page(85)
        assert section.section_name == "Reference"
        assert section.section_type == "reference"
        assert section.chunk_size == 2000

    def test_unknown_page(self):
        """Test unknown page returns default."""
        section = get_section_for_page(200)
        assert section.section_name == "Unknown"
        assert section.section_type == "clinical"
        assert section.chunk_size == 1000


class TestChunkPages:
    """Tests for page chunking."""

    def test_single_page_chunking(self):
        """Test chunking a single page."""
        pages = [
            Page(
                page_number=10,
                text="This is clinical content about lung cancer referral.",
                tables=[],
            )
        ]

        chunks = chunk_pages(pages)

        assert len(chunks) >= 1
        assert all(isinstance(c, DocumentChunk) for c in chunks)
        assert all(c.page_number == 10 for c in chunks)

    def test_multiple_pages_same_section(self):
        """Test chunking pages from the same section."""
        pages = [
            Page(
                page_number=10,
                text="Clinical content page 10.",
                tables=[],
            ),
            Page(
                page_number=11,
                text="Clinical content page 11.",
                tables=[],
            ),
        ]

        chunks = chunk_pages(pages)

        assert len(chunks) >= 1
        # All chunks should have section metadata
        for chunk in chunks:
            assert "section" in chunk.metadata
            assert chunk.metadata["section"] == "Recommendations by Site"

    def test_section_boundary_chunking(self):
        """Test that chunks respect section boundaries."""
        pages = [
            Page(
                page_number=8,  # Front Matter
                text="Introduction content.",
                tables=[],
            ),
            Page(
                page_number=9,  # Recommendations by Site
                text="Clinical recommendation content.",
                tables=[],
            ),
        ]

        chunks = chunk_pages(pages)

        # Each section should be processed separately
        sections_found = set(c.metadata.get("section") for c in chunks)
        assert "Front Matter" in sections_found
        assert "Recommendations by Site" in sections_found

    def test_table_detection_in_metadata(self):
        """Test that table presence is detected."""
        pages = [
            Page(
                page_number=10,
                text="| Header |\n| --- |\n| Value |",
                tables=["| Header |\n| --- |\n| Value |"],
            )
        ]

        chunks = chunk_pages(pages)

        assert len(chunks) >= 1
        # At least one chunk should have has_table=True
        assert any(c.metadata.get("has_table") for c in chunks)

    def test_chunk_metadata_completeness(self):
        """Test that all chunks have complete metadata."""
        pages = [
            Page(
                page_number=45,
                text="Clinical content with sufficient length to create meaningful chunks.",
                tables=[],
            )
        ]

        chunks = chunk_pages(pages)

        for chunk in chunks:
            assert "page_number" in chunk.metadata
            assert "section" in chunk.metadata
            assert "subsection" in chunk.metadata
            assert "section_type" in chunk.metadata
            assert "has_table" in chunk.metadata
            assert "chunk_index" in chunk.metadata

    def test_chunk_id_format(self):
        """Test chunk ID format."""
        pages = [
            Page(
                page_number=10,
                text="Test content for chunk ID format.",
                tables=[],
            )
        ]

        chunks = chunk_pages(pages)

        for chunk in chunks:
            assert chunk.chunk_id.startswith("ng12_")
            assert len(chunk.chunk_id.split("_")) >= 3

    def test_variable_chunk_sizes(self):
        """Test that different sections use different chunk sizes."""
        # Front matter uses 2000 char chunks
        front_pages = [Page(page_number=1, text="x" * 2500, tables=[])]
        front_chunks = chunk_pages(front_pages)

        # Clinical uses 1000 char chunks
        clinical_pages = [Page(page_number=10, text="x" * 2500, tables=[])]
        clinical_chunks = chunk_pages(clinical_pages)

        # Front matter should have fewer chunks for same content size
        assert len(front_chunks) <= len(clinical_chunks)


class TestGetCitationFormat:
    """Tests for citation formatting."""

    def test_citation_with_subsection(self):
        """Test citation format with subsection."""
        chunk = DocumentChunk(
            text="Test",
            page_number=10,
            chunk_id="test",
            metadata={
                "page_number": 10,
                "section": "Recommendations by Site",
                "subsection": "Lung cancer",
            },
        )

        citation = get_citation_format(chunk)

        assert "NG12 > Recommendations by Site > Lung cancer" in citation
        assert "p.10" in citation

    def test_citation_without_subsection(self):
        """Test citation format without subsection."""
        chunk = DocumentChunk(
            text="Test",
            page_number=45,
            chunk_id="test",
            metadata={
                "page_number": 45,
                "section": "Recommendations by Symptom",
                "subsection": "",
            },
        )

        citation = get_citation_format(chunk)

        assert "NG12 > Recommendations by Symptom" in citation
        assert "p.45" in citation
        assert "> >" not in citation  # Should not have empty subsection


class TestGetSectionStats:
    """Tests for section statistics."""

    def test_section_stats_calculation(self):
        """Test section stats calculation."""
        chunks = [
            DocumentChunk(
                text="Test",
                page_number=10,
                chunk_id="test1",
                metadata={"section": "Clinical", "section_type": "clinical"},
            ),
            DocumentChunk(
                text="Test",
                page_number=11,
                chunk_id="test2",
                metadata={"section": "Clinical", "section_type": "clinical"},
            ),
            DocumentChunk(
                text="Test",
                page_number=1,
                chunk_id="test3",
                metadata={"section": "Front Matter", "section_type": "front_matter"},
            ),
        ]

        stats = get_section_stats(chunks)

        assert "Clinical" in stats
        assert "Front Matter" in stats
        assert stats["Clinical"]["count"] == 2
        assert stats["Front Matter"]["count"] == 1
        assert stats["Clinical"]["type"] == "clinical"
        assert stats["Front Matter"]["type"] == "front_matter"


class TestSectionHierarchy:
    """Tests for section hierarchy constants."""

    def test_section_coverage(self):
        """Test that all pages 1-95 are covered."""
        # Check that we have sections for all pages
        covered_pages = set()
        for section in SECTION_HIERARCHY:
            for page in range(section.start_page, section.end_page + 1):
                covered_pages.add(page)

        # Pages 1-94 should be covered (95 is empty)
        expected_pages = set(range(1, 95))
        assert covered_pages == expected_pages

    def test_no_overlapping_sections(self):
        """Test that sections don't overlap."""
        page_assignments = {}

        for section in SECTION_HIERARCHY:
            for page in range(section.start_page, section.end_page + 1):
                assert page not in page_assignments, f"Page {page} assigned to multiple sections"
                page_assignments[page] = section.section_name

    def test_chunk_size_consistency(self):
        """Test that chunk sizes follow the expected pattern."""
        for section in SECTION_HIERARCHY:
            if section.section_type == "clinical":
                assert section.chunk_size == 1000, f"Clinical section {section.section_name} should use 1000 char chunks"
                assert section.chunk_overlap == 200, f"Clinical section should use 200 char overlap"
            else:
                assert section.chunk_size == 2000, f"Non-clinical section {section.section_name} should use 2000 char chunks"
                assert section.chunk_overlap == 100, f"Non-clinical section should use 100 char overlap"
