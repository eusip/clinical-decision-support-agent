"""Unit tests for PDF parser."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ingest.pdf_parser import Page, parse_pdf, _table_to_markdown, _is_valid_table


class TestTableToMarkdown:
    """Tests for table to Markdown conversion."""

    def test_simple_table(self):
        """Test converting a simple table."""
        table = [
            ["Symptom", "Age", "Action"],
            ["Cough", "40+", "Refer"],
            ["Fatigue", "50+", "Investigate"],
        ]

        result = _table_to_markdown(table)

        assert "| Symptom | Age | Action |" in result
        assert "|---|---|---|" in result  # Actual output format
        assert "| Cough | 40+ | Refer |" in result
        assert "| Fatigue | 50+ | Investigate |" in result

    def test_empty_cells(self):
        """Test table with empty cells."""
        table = [
            ["Symptom", "Action"],
            ["Cough", ""],
            ["", "Refer"],
        ]

        result = _table_to_markdown(table)

        assert "| Symptom | Action |" in result
        assert "| Cough |  |" in result  # Actual output has space
        assert "|  | Refer |" in result

    def test_single_row(self):
        """Test single row table (should return empty)."""
        table = [["Header1", "Header2"]]

        result = _table_to_markdown(table)

        assert result == ""

    def test_empty_table(self):
        """Test empty table."""
        table = []

        result = _table_to_markdown(table)

        assert result == ""

    def test_none_cells(self):
        """Test table with None cells."""
        table = [
            ["Header", "Value"],
            ["Test", None],
        ]

        result = _table_to_markdown(table)

        assert "| Test |  |" in result  # Actual output has space


class TestIsValidTable:
    """Tests for table validation."""

    def test_valid_table(self):
        """Test a valid table with content."""
        table = [
            ["H1", "H2"],
            ["A", "B"],
            ["C", "D"],
        ]

        assert _is_valid_table(table) is True

    def test_too_few_rows(self):
        """Test table with only one row."""
        table = [["Header"]]

        assert _is_valid_table(table) is False

    def test_empty_table(self):
        """Test completely empty table."""
        table = []

        assert _is_valid_table(table) is False

    def test_table_with_insufficient_content(self):
        """Test table with not enough content cells."""
        table = [
            ["H1", "H2", "H3"],
            ["", "", ""],
        ]

        assert _is_valid_table(table) is False

    def test_table_with_exactly_four_cells(self):
        """Test table with exactly 4 content cells (minimum)."""
        table = [
            ["H1", "H2"],
            ["A", "B"],
        ]

        assert _is_valid_table(table) is True


class TestParsePDF:
    """Tests for PDF parsing."""

    @patch("src.ingest.pdf_parser.pdfplumber.open")
    def test_parse_simple_pdf(self, mock_open):
        """Test parsing a simple PDF."""
        # Mock PDF pages
        mock_page1 = MagicMock()
        mock_page1.extract_text.return_value = "Page 1 content"
        mock_page1.extract_tables.return_value = []

        mock_page2 = MagicMock()
        mock_page2.extract_text.return_value = "Page 2 content"
        mock_page2.extract_tables.return_value = []

        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page1, mock_page2]
        mock_open.return_value.__enter__.return_value = mock_pdf

        pages = parse_pdf(Path("test.pdf"))

        assert len(pages) == 2
        assert pages[0].page_number == 1
        assert pages[0].text == "Page 1 content"
        assert pages[1].page_number == 2
        assert pages[1].text == "Page 2 content"

    @patch("src.ingest.pdf_parser.pdfplumber.open")
    def test_parse_pdf_with_tables(self, mock_open):
        """Test parsing PDF with tables."""
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "Clinical guidelines"
        mock_page.extract_tables.return_value = [
            [["Symptom", "Action"], ["Cough", "Refer"]],
        ]

        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page]
        mock_open.return_value.__enter__.return_value = mock_pdf

        pages = parse_pdf(Path("test.pdf"))

        assert len(pages) == 1
        assert len(pages[0].tables) == 1
        assert "| Symptom | Action |" in pages[0].tables[0]

    @patch("src.ingest.pdf_parser.pdfplumber.open")
    def test_parse_pdf_with_empty_page(self, mock_open):
        """Test parsing PDF with empty page."""
        mock_page = MagicMock()
        mock_page.extract_text.return_value = None  # Empty page
        mock_page.extract_tables.return_value = []

        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page]
        mock_open.return_value.__enter__.return_value = mock_pdf

        pages = parse_pdf(Path("test.pdf"))

        assert len(pages) == 1
        assert pages[0].text == ""  # Should handle None gracefully

    @patch("src.ingest.pdf_parser.pdfplumber.open")
    def test_table_extraction_settings(self, mock_open):
        """Verify table extraction settings are configured."""
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "Test"
        mock_page.extract_tables.return_value = []

        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page]
        mock_open.return_value.__enter__.return_value = mock_pdf

        parse_pdf(Path("test.pdf"))

        # Verify table extraction was called with expected settings
        call_args = mock_page.extract_tables.call_args
        assert call_args is not None
        settings = call_args[1].get("table_settings", {})
        assert settings.get("vertical_strategy") == "lines"
        assert settings.get("horizontal_strategy") == "lines"


class TestPageNamedTuple:
    """Tests for Page named tuple."""

    def test_page_creation(self):
        """Test creating a Page object."""
        page = Page(
            page_number=1,
            text="Test content",
            tables=["| Header |\n| --- |"],
        )

        assert page.page_number == 1
        assert page.text == "Test content"
        assert len(page.tables) == 1

    def test_page_immutability(self):
        """Test that Page is immutable."""
        page = Page(page_number=1, text="Test", tables=[])

        with pytest.raises(AttributeError):
            page.page_number = 2
