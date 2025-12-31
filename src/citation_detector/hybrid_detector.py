"""Hybrid detector combining Regex and NER detection."""

from typing import Any

from citation_detector.exceptions import DetectionError
from citation_detector.models import Detection, Priority
from citation_detector.ner_detector import NullNERDetector, SpaCyNERDetector, create_ner_detector
from citation_detector.patterns import load_patterns
from citation_detector.regex_detector import RegexDetector


class HybridDetector:
    """Hybrid citation detector combining Regex (Layer 1) and NER (Layer 2).

    Layer 1 (Regex): Fast pattern matching for common citation formats
    Layer 2 (NER): Named Entity Recognition for PII detection (optional)

    The detector automatically:
    - Runs regex detection on all text
    - Optionally runs NER on text with potential PII
    - Deduplicates and merges results
    - Returns sorted detections by position

    Example:
        >>> detector = HybridDetector()
        >>> detections = await detector.detect("According to [1], Dr. Smith said...")
        >>> for d in detections:
        ...     print(f"{d.pattern_type}: {d.text}")
        PatternType.NUMERIC_BRACKET: [1]
        PatternType.PII: Dr. Smith
    """

    def __init__(
        self,
        patterns_config: dict[str, Any] | None = None,
        enable_ner: bool = True,
        ner_model: str = "en_core_web_sm",
        skip_code_blocks: bool = True,
    ) -> None:
        """Initialize the hybrid detector.

        Args:
            patterns_config: Pattern configuration. If None, loads default patterns.
            enable_ner: Whether to enable NER detection (requires spaCy).
            ner_model: spaCy model name for NER.
            skip_code_blocks: Whether to skip detections inside code blocks.
        """
        if patterns_config is None:
            patterns_config = load_patterns()

        self._regex_detector = RegexDetector(patterns_config, skip_code_blocks=skip_code_blocks)

        if enable_ner:
            self._ner_detector: SpaCyNERDetector | NullNERDetector = create_ner_detector(ner_model)
        else:
            self._ner_detector = NullNERDetector()

        self._enable_ner = enable_ner and not isinstance(self._ner_detector, NullNERDetector)

    async def detect(self, text: str) -> list[Detection]:
        """Detect citations and PII using hybrid approach.

        Args:
            text: The text to analyze

        Returns:
            List of Detection objects sorted by position

        Raises:
            DetectionError: If detection fails
        """
        if not text:
            return []

        try:
            # Layer 1: Regex detection (always runs)
            regex_detections = await self._regex_detector.detect(text)

            # Layer 2: NER detection (if enabled)
            if self._enable_ner:
                ner_detections = await self._ner_detector.detect(text)
            else:
                ner_detections = []

            # Merge and deduplicate
            all_detections = regex_detections + ner_detections

            if len(all_detections) <= 1:
                return all_detections

            return self._deduplicate_and_sort(all_detections)

        except DetectionError:
            raise
        except Exception as e:
            raise DetectionError(f"Hybrid detection failed: {e}") from e

    def _deduplicate_and_sort(self, detections: list[Detection]) -> list[Detection]:
        """Deduplicate overlapping detections and sort by position.

        When detections overlap:
        1. Higher priority wins
        2. If same priority, higher confidence wins
        3. If same confidence, longer detection wins
        """
        if not detections:
            return []

        # Priority order (lower = higher priority)
        priority_order = {
            Priority.CRITICAL: 0,
            Priority.HIGH: 1,
            Priority.MEDIUM: 2,
            Priority.LOW: 3,
        }

        # Sort by priority, then confidence (desc), then length (desc)
        sorted_detections = sorted(
            detections,
            key=lambda d: (priority_order[d.priority], -d.confidence, -d.length),
        )

        result: list[Detection] = []
        used_ranges: list[tuple[int, int]] = []

        for detection in sorted_detections:
            # Check for overlap with existing detections
            has_overlap = False
            for start, end in used_ranges:
                if detection.overlaps(Detection(
                    pattern_type=detection.pattern_type,
                    pattern_name="",
                    text="",
                    start=start,
                    end=end,
                    confidence=1.0,
                    priority=Priority.LOW,
                )):
                    has_overlap = True
                    break

            if not has_overlap:
                result.append(detection)
                used_ranges.append((detection.start, detection.end))

        # Sort by position
        return sorted(result, key=lambda d: d.start)

    @property
    def ner_enabled(self) -> bool:
        """Check if NER is enabled and available."""
        return self._enable_ner

    def get_stats(self) -> dict[str, Any]:
        """Get detector statistics.

        Returns:
            Dictionary with detector configuration info
        """
        return {
            "regex_enabled": True,
            "ner_enabled": self._enable_ner,
            "ner_model": getattr(self._ner_detector, "_model_name", None),
        }