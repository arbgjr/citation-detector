"""Protocol definitions for citation detection."""

from typing import Protocol

from citation_detector.models import Detection


class DetectorProtocol(Protocol):
    """Protocol for citation detectors."""

    async def detect(self, text: str) -> list[Detection]:
        """Detect citations and patterns in text.

        Args:
            text: The text to analyze for patterns

        Returns:
            List of Detection objects with positions and metadata
        """
        ...


class NERProviderProtocol(Protocol):
    """Protocol for Named Entity Recognition providers."""

    async def extract_entities(self, text: str) -> list[tuple[str, str, int, int, float]]:
        """Extract named entities from text.

        Args:
            text: The text to analyze

        Returns:
            List of tuples: (text, label, start, end, confidence)
            - text: The entity text
            - label: Entity label (PERSON, ORG, DATE, etc.)
            - start: Start position
            - end: End position
            - confidence: Confidence score (0.0 - 1.0)
        """
        ...