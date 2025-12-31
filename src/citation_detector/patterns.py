"""Pattern loading and compilation for citation detection."""

import re
from pathlib import Path
from typing import Any

import yaml

from citation_detector.exceptions import ConfigurationError, PatternLoadError
from citation_detector.models import PatternType, Priority

# Default patterns file location
DEFAULT_PATTERNS_PATH = Path(__file__).parent.parent.parent / "patterns" / "citation_patterns.yaml"


def load_patterns(yaml_path: str | Path | None = None) -> dict[str, Any]:
    """Load pattern definitions from YAML file.

    Args:
        yaml_path: Path to YAML file. If None, uses bundled default patterns.

    Returns:
        Dictionary with pattern definitions

    Raises:
        PatternLoadError: If file cannot be loaded or parsed
    """
    path = Path(yaml_path) if yaml_path else DEFAULT_PATTERNS_PATH

    if not path.exists():
        raise PatternLoadError(f"Patterns file not found: {path}")

    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise PatternLoadError(f"Invalid YAML in patterns file: {e}") from e
    except OSError as e:
        raise PatternLoadError(f"Cannot read patterns file: {e}") from e

    if not isinstance(data, dict):
        raise PatternLoadError("Patterns file must contain a dictionary")

    if "patterns" not in data:
        raise PatternLoadError("Patterns file must have a 'patterns' key")

    return data


def compile_patterns(patterns_dict: dict[str, Any]) -> dict[str, list[tuple[re.Pattern[str], str, Priority, PatternType]]]:
    """Compile regex patterns from pattern definitions.

    Args:
        patterns_dict: Dictionary from load_patterns()

    Returns:
        Dictionary mapping category to list of (compiled_regex, name, priority, pattern_type)

    Raises:
        ConfigurationError: If pattern compilation fails
    """
    compiled: dict[str, list[tuple[re.Pattern[str], str, Priority, PatternType]]] = {}

    patterns = patterns_dict.get("patterns", {})

    # Map category names to PatternType
    category_to_type = {
        "citations": PatternType.NUMERIC_BRACKET,  # Will be overridden per pattern
        "urls": PatternType.URL,
        "footnotes": PatternType.FOOTNOTE,
        "pii_lgpd": PatternType.PII,
    }

    for category, pattern_list in patterns.items():
        if not isinstance(pattern_list, list):
            raise ConfigurationError(f"Category '{category}' must be a list of patterns")

        compiled[category] = []

        for pattern_def in pattern_list:
            if not isinstance(pattern_def, dict):
                raise ConfigurationError(f"Pattern definition must be a dict in category '{category}'")

            name = pattern_def.get("name", "unnamed")
            regex_str = pattern_def.get("regex")
            priority_str = pattern_def.get("priority", "medium")

            if not regex_str:
                raise ConfigurationError(f"Pattern '{name}' missing 'regex' field")

            # Compile regex
            try:
                compiled_regex = re.compile(regex_str)
            except re.error as e:
                raise ConfigurationError(f"Invalid regex for pattern '{name}': {e}") from e

            # Parse priority
            try:
                priority = Priority(priority_str)
            except ValueError:
                raise ConfigurationError(f"Invalid priority '{priority_str}' for pattern '{name}'") from None

            # Determine pattern type from name or category
            pattern_type = _infer_pattern_type(name, category)

            compiled[category].append((compiled_regex, name, priority, pattern_type))

    return compiled


def compile_skip_regions(patterns_dict: dict[str, Any]) -> list[tuple[re.Pattern[str], re.Pattern[str], str]]:
    """Compile skip region patterns (code blocks, inline code, etc.).

    Args:
        patterns_dict: Dictionary from load_patterns()

    Returns:
        List of (start_pattern, end_pattern, name) tuples
    """
    skip_regions = patterns_dict.get("skip_regions", [])
    compiled = []

    for region in skip_regions:
        name = region.get("name", "unnamed")
        start = region.get("start")
        end = region.get("end")

        if not start or not end:
            continue

        try:
            start_pattern = re.compile(re.escape(start))
            end_pattern = re.compile(re.escape(end))
            compiled.append((start_pattern, end_pattern, name))
        except re.error:
            continue  # Skip invalid patterns

    return compiled


def _infer_pattern_type(name: str, category: str) -> PatternType:
    """Infer PatternType from pattern name and category."""
    name_lower = name.lower()

    if "bracket" in name_lower or "numeric" in name_lower:
        return PatternType.NUMERIC_BRACKET
    if "academic" in name_lower or "citation" in name_lower:
        return PatternType.ACADEMIC_CITATION
    if "inline" in name_lower or "reference" in name_lower:
        return PatternType.INLINE_REFERENCE
    if "url" in name_lower or "http" in name_lower or "www" in name_lower:
        return PatternType.URL
    if "footnote" in name_lower or "superscript" in name_lower:
        return PatternType.FOOTNOTE
    if category == "pii_lgpd":
        return PatternType.PII

    # Default based on category
    category_defaults = {
        "citations": PatternType.ACADEMIC_CITATION,
        "urls": PatternType.URL,
        "footnotes": PatternType.FOOTNOTE,
        "pii_lgpd": PatternType.PII,
    }

    return category_defaults.get(category, PatternType.ACADEMIC_CITATION)