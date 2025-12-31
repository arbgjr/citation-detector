"""Regex-based citation detector (Layer 1)."""

import re
from typing import Any

from citation_detector.exceptions import DetectionError
from citation_detector.models import Detection, PatternType, Priority
from citation_detector.patterns import compile_patterns, compile_skip_regions, load_patterns


class RegexDetector:
    """Fast regex-based citation detector.

    This is Layer 1 of the hybrid detection system, providing fast pattern
    matching for common citation formats.

    Example:
        >>> detector = RegexDetector()
        >>> detections = await detector.detect("According to [1,2], this works.")
        >>> print(detections[0].text)
        '[1,2]'
    """

    def __init__(
        self,
        patterns_config: dict[str, Any] | None = None,
        skip_code_blocks: bool = True,
        confidence: float = 0.95,
    ) -> None:
        """Initialize the regex detector.

        Args:
            patterns_config: Pattern configuration dict. If None, loads default patterns.
            skip_code_blocks: Whether to skip detections inside code blocks.
            confidence: Default confidence score for regex matches (0.0 - 1.0).
        """
        if patterns_config is None:
            patterns_config = load_patterns()

        self._compiled_patterns = compile_patterns(patterns_config)
        self._skip_regions = compile_skip_regions(patterns_config) if skip_code_blocks else []
        self._skip_code_blocks = skip_code_blocks
        self._confidence = confidence

    async def detect(self, text: str) -> list[Detection]:
        """Detect citations using regex patterns.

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
            # Find regions to skip (code blocks, inline code)
            skip_ranges = self._find_skip_ranges(text) if self._skip_code_blocks else []

            detections: list[Detection] = []

            # Apply all compiled patterns
            for category, patterns in self._compiled_patterns.items():
                for compiled_regex, name, priority, pattern_type in patterns:
                    for match in compiled_regex.finditer(text):
                        start, end = match.start(), match.end()

                        # Skip if inside a code block
                        if self._is_in_skip_range(start, end, skip_ranges):
                            continue

                        detection = Detection(
                            pattern_type=pattern_type,
                            pattern_name=name,
                            text=match.group(),
                            start=start,
                            end=end,
                            confidence=self._confidence,
                            priority=priority,
                        )
                        detections.append(detection)

            # Sort by position
            detections.sort(key=lambda d: d.start)

            # Remove duplicates/overlaps, keeping higher priority
            return self._deduplicate(detections)

        except Exception as e:
            raise DetectionError(f"Regex detection failed: {e}") from e

    def _find_skip_ranges(self, text: str) -> list[tuple[int, int]]:
        """Find ranges to skip (code blocks, inline code).

        Returns:
            List of (start, end) tuples for regions to skip
        """
        ranges: list[tuple[int, int]] = []

        for start_pattern, end_pattern, _name in self._skip_regions:
            # Find all occurrences
            start_positions = [m.end() for m in start_pattern.finditer(text)]

            for start_pos in start_positions:
                # Find corresponding end
                end_match = end_pattern.search(text, start_pos)
                if end_match:
                    ranges.append((start_pos - 1, end_match.end()))

        # Merge overlapping ranges
        return self._merge_ranges(ranges)

    def _merge_ranges(self, ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Merge overlapping ranges."""
        if not ranges:
            return []

        # Sort by start position
        sorted_ranges = sorted(ranges, key=lambda r: r[0])
        merged = [sorted_ranges[0]]

        for current in sorted_ranges[1:]:
            last = merged[-1]
            if current[0] <= last[1]:
                # Overlapping - extend the last range
                merged[-1] = (last[0], max(last[1], current[1]))
            else:
                merged.append(current)

        return merged

    def _is_in_skip_range(self, start: int, end: int, skip_ranges: list[tuple[int, int]]) -> bool:
        """Check if a detection is inside a skip range."""
        for skip_start, skip_end in skip_ranges:
            if start >= skip_start and end <= skip_end:
                return True
        return False

    def _deduplicate(self, detections: list[Detection]) -> list[Detection]:
        """Remove duplicate/overlapping detections, keeping higher priority."""
        if not detections:
            return []

        # Priority order (higher = remove first)
        priority_order = {
            Priority.CRITICAL: 0,
            Priority.HIGH: 1,
            Priority.MEDIUM: 2,
            Priority.LOW: 3,
        }

        # Sort by priority (critical first), then by length (longer first)
        sorted_detections = sorted(
            detections,
            key=lambda d: (priority_order[d.priority], -d.length),
        )

        result: list[Detection] = []
        used_positions: set[tuple[int, int]] = set()

        for detection in sorted_detections:
            # Check if this detection overlaps with any already selected
            overlaps = False
            for used_start, used_end in used_positions:
                if not (detection.end <= used_start or detection.start >= used_end):
                    overlaps = True
                    break

            if not overlaps:
                result.append(detection)
                used_positions.add((detection.start, detection.end))

        # Re-sort by position
        return sorted(result, key=lambda d: d.start)