"""Unit tests for citation_detector.models."""

import pytest

from citation_detector.models import Detection, PatternType, Priority


class TestPatternType:
    """Tests for PatternType enum."""

    def test_all_pattern_types_exist(self) -> None:
        """Verify all expected pattern types are defined."""
        assert PatternType.NUMERIC_BRACKET.value == "numeric_bracket"
        assert PatternType.ACADEMIC_CITATION.value == "academic_citation"
        assert PatternType.INLINE_REFERENCE.value == "inline_reference"
        assert PatternType.URL.value == "url"
        assert PatternType.FOOTNOTE.value == "footnote"
        assert PatternType.PII.value == "pii"


class TestPriority:
    """Tests for Priority enum."""

    def test_all_priorities_exist(self) -> None:
        """Verify all expected priorities are defined."""
        assert Priority.CRITICAL.value == "critical"
        assert Priority.HIGH.value == "high"
        assert Priority.MEDIUM.value == "medium"
        assert Priority.LOW.value == "low"


class TestDetection:
    """Tests for Detection dataclass."""

    def test_create_detection(self) -> None:
        """Test creating a valid detection."""
        detection = Detection(
            pattern_type=PatternType.NUMERIC_BRACKET,
            pattern_name="numeric_bracket",
            text="[1,2]",
            start=10,
            end=15,
            confidence=0.95,
            priority=Priority.HIGH,
        )

        assert detection.pattern_type == PatternType.NUMERIC_BRACKET
        assert detection.pattern_name == "numeric_bracket"
        assert detection.text == "[1,2]"
        assert detection.start == 10
        assert detection.end == 15
        assert detection.confidence == 0.95
        assert detection.priority == Priority.HIGH

    def test_detection_length(self) -> None:
        """Test length property."""
        detection = Detection(
            pattern_type=PatternType.URL,
            pattern_name="url",
            text="https://example.com",
            start=0,
            end=19,
            confidence=0.9,
            priority=Priority.MEDIUM,
        )

        assert detection.length == 19

    def test_invalid_confidence_too_high(self) -> None:
        """Test that confidence > 1.0 raises error."""
        with pytest.raises(ValueError, match="Confidence must be between"):
            Detection(
                pattern_type=PatternType.URL,
                pattern_name="url",
                text="test",
                start=0,
                end=4,
                confidence=1.5,
                priority=Priority.LOW,
            )

    def test_invalid_confidence_negative(self) -> None:
        """Test that negative confidence raises error."""
        with pytest.raises(ValueError, match="Confidence must be between"):
            Detection(
                pattern_type=PatternType.URL,
                pattern_name="url",
                text="test",
                start=0,
                end=4,
                confidence=-0.1,
                priority=Priority.LOW,
            )

    def test_invalid_start_position(self) -> None:
        """Test that negative start position raises error."""
        with pytest.raises(ValueError, match="Start position must be non-negative"):
            Detection(
                pattern_type=PatternType.URL,
                pattern_name="url",
                text="test",
                start=-1,
                end=4,
                confidence=0.9,
                priority=Priority.LOW,
            )

    def test_invalid_end_before_start(self) -> None:
        """Test that end < start raises error."""
        with pytest.raises(ValueError, match="End position"):
            Detection(
                pattern_type=PatternType.URL,
                pattern_name="url",
                text="test",
                start=10,
                end=5,
                confidence=0.9,
                priority=Priority.LOW,
            )

    def test_overlaps_true(self) -> None:
        """Test overlaps method returns True for overlapping detections."""
        d1 = Detection(
            pattern_type=PatternType.URL,
            pattern_name="url",
            text="test1",
            start=0,
            end=10,
            confidence=0.9,
            priority=Priority.LOW,
        )
        d2 = Detection(
            pattern_type=PatternType.URL,
            pattern_name="url",
            text="test2",
            start=5,
            end=15,
            confidence=0.9,
            priority=Priority.LOW,
        )

        assert d1.overlaps(d2)
        assert d2.overlaps(d1)

    def test_overlaps_false(self) -> None:
        """Test overlaps method returns False for non-overlapping detections."""
        d1 = Detection(
            pattern_type=PatternType.URL,
            pattern_name="url",
            text="test1",
            start=0,
            end=10,
            confidence=0.9,
            priority=Priority.LOW,
        )
        d2 = Detection(
            pattern_type=PatternType.URL,
            pattern_name="url",
            text="test2",
            start=15,
            end=25,
            confidence=0.9,
            priority=Priority.LOW,
        )

        assert not d1.overlaps(d2)
        assert not d2.overlaps(d1)

    def test_overlaps_adjacent(self) -> None:
        """Test adjacent detections don't overlap."""
        d1 = Detection(
            pattern_type=PatternType.URL,
            pattern_name="url",
            text="test1",
            start=0,
            end=10,
            confidence=0.9,
            priority=Priority.LOW,
        )
        d2 = Detection(
            pattern_type=PatternType.URL,
            pattern_name="url",
            text="test2",
            start=10,
            end=20,
            confidence=0.9,
            priority=Priority.LOW,
        )

        assert not d1.overlaps(d2)
        assert not d2.overlaps(d1)

    def test_contains(self) -> None:
        """Test contains method."""
        outer = Detection(
            pattern_type=PatternType.URL,
            pattern_name="url",
            text="outer",
            start=0,
            end=20,
            confidence=0.9,
            priority=Priority.LOW,
        )
        inner = Detection(
            pattern_type=PatternType.URL,
            pattern_name="url",
            text="inner",
            start=5,
            end=15,
            confidence=0.9,
            priority=Priority.LOW,
        )

        assert outer.contains(inner)
        assert not inner.contains(outer)