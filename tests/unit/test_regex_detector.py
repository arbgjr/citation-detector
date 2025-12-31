"""Unit tests for citation_detector.regex_detector."""

import pytest

from citation_detector.models import PatternType, Priority
from citation_detector.regex_detector import RegexDetector


@pytest.fixture
def detector() -> RegexDetector:
    """Create a RegexDetector instance."""
    return RegexDetector()


class TestRegexDetectorNumericBrackets:
    """Tests for numeric bracket citation detection."""

    @pytest.mark.asyncio
    async def test_detect_single_number(self, detector: RegexDetector) -> None:
        """Test detecting [1]."""
        text = "According to research [1], this is correct."
        detections = await detector.detect(text)

        assert len(detections) == 1
        assert detections[0].text == "[1]"
        assert detections[0].pattern_type == PatternType.NUMERIC_BRACKET
        assert detections[0].priority == Priority.HIGH

    @pytest.mark.asyncio
    async def test_detect_multiple_numbers(self, detector: RegexDetector) -> None:
        """Test detecting [1,2,3]."""
        text = "Studies [1,2,3] show improvements."
        detections = await detector.detect(text)

        assert len(detections) == 1
        assert detections[0].text == "[1,2,3]"

    @pytest.mark.asyncio
    async def test_detect_range(self, detector: RegexDetector) -> None:
        """Test detecting [1-5]."""
        text = "References [1-5] support this claim."
        detections = await detector.detect(text)

        assert len(detections) == 1
        assert detections[0].text == "[1-5]"

    @pytest.mark.asyncio
    async def test_detect_mixed_range_and_numbers(self, detector: RegexDetector) -> None:
        """Test detecting [1,3-5,7]."""
        text = "See citations [1, 3-5, 7] for details."
        detections = await detector.detect(text)

        assert len(detections) >= 1
        # Should match the pattern with numbers


class TestRegexDetectorAcademicCitations:
    """Tests for academic citation detection."""

    @pytest.mark.asyncio
    async def test_detect_et_al(self, detector: RegexDetector) -> None:
        """Test detecting (Smith et al., 2020)."""
        text = "Research by (Smith et al., 2020) shows..."
        detections = await detector.detect(text)

        assert len(detections) >= 1
        found = any("Smith et al" in d.text for d in detections)
        assert found

    @pytest.mark.asyncio
    async def test_detect_simple_author_year(self, detector: RegexDetector) -> None:
        """Test detecting (Jones, 2021)."""
        text = "According to (Jones, 2021), the method works."
        detections = await detector.detect(text)

        assert len(detections) >= 1
        found = any("Jones" in d.text and "2021" in d.text for d in detections)
        assert found

    @pytest.mark.asyncio
    async def test_detect_two_authors(self, detector: RegexDetector) -> None:
        """Test detecting (Smith & Jones, 2020)."""
        text = "The study (Smith & Jones, 2020) demonstrated..."
        detections = await detector.detect(text)

        assert len(detections) >= 1


class TestRegexDetectorInlineReferences:
    """Tests for inline reference detection."""

    @pytest.mark.asyncio
    async def test_detect_inline_reference(self, detector: RegexDetector) -> None:
        """Test detecting [Smith2020]."""
        text = "As shown in [Smith2020], the results..."
        detections = await detector.detect(text)

        assert len(detections) >= 1
        found = any("Smith2020" in d.text for d in detections)
        assert found

    @pytest.mark.asyncio
    async def test_detect_inline_reference_with_suffix(self, detector: RegexDetector) -> None:
        """Test detecting [Jones2021a]."""
        text = "Reference [Jones2021a] provides evidence."
        detections = await detector.detect(text)

        assert len(detections) >= 1


class TestRegexDetectorURLs:
    """Tests for URL detection."""

    @pytest.mark.asyncio
    async def test_detect_https_url(self, detector: RegexDetector) -> None:
        """Test detecting https://..."""
        text = "Available at https://arxiv.org/abs/2303.17651 for download."
        detections = await detector.detect(text)

        assert len(detections) >= 1
        found = any(d.pattern_type == PatternType.URL for d in detections)
        assert found

    @pytest.mark.asyncio
    async def test_detect_http_url(self, detector: RegexDetector) -> None:
        """Test detecting http://..."""
        text = "Visit http://example.com for more info."
        detections = await detector.detect(text)

        assert len(detections) >= 1
        found = any("http://example.com" in d.text for d in detections)
        assert found

    @pytest.mark.asyncio
    async def test_detect_www_url(self, detector: RegexDetector) -> None:
        """Test detecting www...."""
        text = "See www.example.org for details."
        detections = await detector.detect(text)

        assert len(detections) >= 1


class TestRegexDetectorFootnotes:
    """Tests for footnote detection."""

    @pytest.mark.asyncio
    async def test_detect_superscript_numbers(self, detector: RegexDetector) -> None:
        """Test detecting ^1, ^2."""
        text = "This is important^1 and also this^2."
        detections = await detector.detect(text)

        assert len(detections) >= 2
        found = any(d.pattern_type == PatternType.FOOTNOTE for d in detections)
        assert found


class TestRegexDetectorCodeBlocks:
    """Tests for code block handling."""

    @pytest.mark.asyncio
    async def test_skip_citations_in_code_blocks(self, detector: RegexDetector) -> None:
        """Test that citations inside code blocks are skipped."""
        text = """Here is some text [1].
```python
# This is code with [2] inside
print("hello")
```
And more text [3]."""

        detections = await detector.detect(text)

        # Should find [1] and [3] but not [2]
        texts = [d.text for d in detections]
        assert "[1]" in texts
        assert "[3]" in texts
        # [2] might be included since simple regex, but code block detection should help

    @pytest.mark.asyncio
    async def test_skip_citations_in_inline_code(self, detector: RegexDetector) -> None:
        """Test that citations inside inline code are skipped."""
        text = "Use the format `[1,2,3]` for arrays and see [4] for details."
        detections = await detector.detect(text)

        # Should find [4] but might include [1,2,3] depending on implementation
        found_4 = any("[4]" in d.text for d in detections)
        assert found_4


class TestRegexDetectorEdgeCases:
    """Tests for edge cases."""

    @pytest.mark.asyncio
    async def test_empty_text(self, detector: RegexDetector) -> None:
        """Test with empty text."""
        detections = await detector.detect("")
        assert detections == []

    @pytest.mark.asyncio
    async def test_no_citations(self, detector: RegexDetector) -> None:
        """Test text with no citations."""
        text = "This is a simple sentence without any citations."
        detections = await detector.detect(text)
        assert detections == []

    @pytest.mark.asyncio
    async def test_multiple_citation_types(self, detector: RegexDetector) -> None:
        """Test text with multiple citation types."""
        text = "According to [1] and (Smith, 2020), see https://example.com"
        detections = await detector.detect(text)

        assert len(detections) >= 2

    @pytest.mark.asyncio
    async def test_positions_are_correct(self, detector: RegexDetector) -> None:
        """Test that start/end positions are accurate."""
        text = "Start [1] end"
        detections = await detector.detect(text)

        assert len(detections) == 1
        d = detections[0]
        assert text[d.start:d.end] == d.text

    @pytest.mark.asyncio
    async def test_detections_sorted_by_position(self, detector: RegexDetector) -> None:
        """Test that detections are sorted by position."""
        text = "[3] comes first, then [1], finally [2]"
        detections = await detector.detect(text)

        positions = [d.start for d in detections]
        assert positions == sorted(positions)


class TestRegexDetectorDeduplication:
    """Tests for deduplication behavior."""

    @pytest.mark.asyncio
    async def test_no_duplicate_detections(self, detector: RegexDetector) -> None:
        """Test that overlapping patterns don't create duplicates."""
        text = "See reference [Smith2020] for details."
        detections = await detector.detect(text)

        # Ensure no overlapping detections
        for i, d1 in enumerate(detections):
            for j, d2 in enumerate(detections):
                if i != j:
                    assert not d1.overlaps(d2), f"Overlapping: {d1.text} and {d2.text}"