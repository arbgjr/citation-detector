"""Data models for citation detection."""

from dataclasses import dataclass
from enum import Enum


class PatternType(Enum):
    """Types of patterns that can be detected."""

    NUMERIC_BRACKET = "numeric_bracket"  # [1], [1,2,3], [1-5]
    ACADEMIC_CITATION = "academic_citation"  # (Smith et al., 2020)
    INLINE_REFERENCE = "inline_reference"  # [Smith2020], [Jones2021a]
    URL = "url"  # https://..., http://..., www....
    FOOTNOTE = "footnote"  # *, †, ‡, ^1, ^2
    PII = "pii"  # Personal identifiable information (from NER)


class Priority(Enum):
    """Priority levels for detection handling."""

    CRITICAL = "critical"  # Must remove (PII-related)
    HIGH = "high"  # Should remove (standard citations)
    MEDIUM = "medium"  # Consider removing (URLs)
    LOW = "low"  # Optional (footnotes)


@dataclass
class Detection:
    """Represents a detected pattern in text.

    Attributes:
        pattern_type: The type of pattern detected
        pattern_name: Specific pattern name (e.g., "numeric_bracket", "cpf")
        text: The actual text that was matched
        start: Start position in the original text
        end: End position in the original text
        confidence: Confidence score (0.0 - 1.0)
        priority: Priority level for handling
    """

    pattern_type: PatternType
    pattern_name: str
    text: str
    start: int
    end: int
    confidence: float
    priority: Priority

    def __post_init__(self) -> None:
        """Validate detection data."""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {self.confidence}")
        if self.start < 0:
            raise ValueError(f"Start position must be non-negative, got {self.start}")
        if self.end < self.start:
            raise ValueError(f"End position ({self.end}) must be >= start ({self.start})")

    @property
    def length(self) -> int:
        """Return the length of the detected text."""
        return self.end - self.start

    def overlaps(self, other: "Detection") -> bool:
        """Check if this detection overlaps with another."""
        return not (self.end <= other.start or self.start >= other.end)

    def contains(self, other: "Detection") -> bool:
        """Check if this detection fully contains another."""
        return self.start <= other.start and self.end >= other.end