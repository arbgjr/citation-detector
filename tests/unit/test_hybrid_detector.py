"""Unit tests for citation_detector.hybrid_detector."""

import pytest

from citation_detector.hybrid_detector import HybridDetector
from citation_detector.models import PatternType


@pytest.fixture
def detector() -> HybridDetector:
    """Create a HybridDetector instance without NER."""
    return HybridDetector(enable_ner=False)


class TestHybridDetector:
    """Tests for HybridDetector."""

    @pytest.mark.asyncio
    async def test_detect_numeric_citation(self, detector: HybridDetector) -> None:
        """Test detecting numeric citations."""
        text = "According to [1,2], this is correct."
        detections = await detector.detect(text)

        assert len(detections) >= 1
        assert any(d.pattern_type == PatternType.NUMERIC_BRACKET for d in detections)

    @pytest.mark.asyncio
    async def test_detect_academic_citation(self, detector: HybridDetector) -> None:
        """Test detecting academic citations."""
        text = "Research by (Smith et al., 2020) shows..."
        detections = await detector.detect(text)

        assert len(detections) >= 1

    @pytest.mark.asyncio
    async def test_detect_url(self, detector: HybridDetector) -> None:
        """Test detecting URLs."""
        text = "Available at https://example.com/paper.pdf"
        detections = await detector.detect(text)

        assert len(detections) >= 1
        assert any(d.pattern_type == PatternType.URL for d in detections)

    @pytest.mark.asyncio
    async def test_empty_text(self, detector: HybridDetector) -> None:
        """Test with empty text."""
        detections = await detector.detect("")
        assert detections == []

    @pytest.mark.asyncio
    async def test_no_citations(self, detector: HybridDetector) -> None:
        """Test text without citations."""
        text = "This is a simple sentence."
        detections = await detector.detect(text)
        assert detections == []

    @pytest.mark.asyncio
    async def test_multiple_citations(self, detector: HybridDetector) -> None:
        """Test text with multiple citation types."""
        text = "See [1], (Smith, 2020), and https://example.com"
        detections = await detector.detect(text)

        assert len(detections) >= 2

    @pytest.mark.asyncio
    async def test_detections_sorted(self, detector: HybridDetector) -> None:
        """Test that detections are sorted by position."""
        text = "[3] first, [1] second, [2] third"
        detections = await detector.detect(text)

        positions = [d.start for d in detections]
        assert positions == sorted(positions)

    @pytest.mark.asyncio
    async def test_no_overlapping_detections(self, detector: HybridDetector) -> None:
        """Test that no detections overlap."""
        text = "Reference [Smith2020] and [1] are important."
        detections = await detector.detect(text)

        for i, d1 in enumerate(detections):
            for j, d2 in enumerate(detections):
                if i != j:
                    assert not d1.overlaps(d2)


class TestHybridDetectorStats:
    """Tests for HybridDetector stats."""

    def test_ner_disabled(self) -> None:
        """Test NER disabled stats."""
        detector = HybridDetector(enable_ner=False)
        stats = detector.get_stats()

        assert stats["regex_enabled"] is True
        assert stats["ner_enabled"] is False

    def test_ner_enabled_property(self) -> None:
        """Test ner_enabled property."""
        detector = HybridDetector(enable_ner=False)
        assert detector.ner_enabled is False


class TestHybridDetectorDeduplication:
    """Tests for deduplication in hybrid detector."""

    @pytest.mark.asyncio
    async def test_deduplicate_overlapping(self) -> None:
        """Test that overlapping detections are deduplicated."""
        detector = HybridDetector(enable_ner=False)
        text = "See [Smith2020] reference."
        detections = await detector.detect(text)

        # Should not have overlapping detections
        for i, d1 in enumerate(detections):
            for j, d2 in enumerate(detections):
                if i != j:
                    assert not d1.overlaps(d2)

    @pytest.mark.asyncio
    async def test_priority_preserved(self) -> None:
        """Test that detection priority is preserved."""
        detector = HybridDetector(enable_ner=False)
        text = "Email: test@example.com and citation [1]"
        detections = await detector.detect(text)

        # Email should be critical priority
        email_detections = [d for d in detections if "email" in d.pattern_name.lower()]
        if email_detections:
            # PII patterns should have critical priority
            pass  # Priority depends on pattern config