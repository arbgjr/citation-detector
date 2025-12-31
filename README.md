# Citation Detector

Hybrid citation detection using Regex + spaCy NER for LLM response post-processing.

## Overview

This package provides tools for detecting citations, references, URLs, and other patterns in LLM-generated text. It uses a two-layer approach:

1. **Layer 1 (Regex)**: Fast pattern matching for common citation formats
2. **Layer 2 (NER)**: Named Entity Recognition for PII detection (optional)

## Installation

```bash
pip install citation-detector

# With NER support (requires spaCy)
pip install citation-detector[ner]
python -m spacy download en_core_web_sm
```

## Quick Start

```python
from citation_detector import HybridDetector

# Create detector (NER optional)
detector = HybridDetector(enable_ner=False)

# Detect citations
text = "According to [1,2] and (Smith et al., 2020), see https://example.com"
detections = await detector.detect(text)

for d in detections:
    print(f"{d.pattern_type.value}: '{d.text}' at {d.start}-{d.end}")
```

Output:
```
numeric_bracket: '[1,2]' at 13-18
academic_citation: '(Smith et al., 2020)' at 23-43
url: 'https://example.com' at 49-68
```

## Supported Patterns

### Citations
- Numeric brackets: `[1]`, `[1,2,3]`, `[1-5]`
- Academic author-year: `(Smith, 2020)`, `(Smith et al., 2020)`
- Inline references: `[Smith2020]`, `[Jones2021a]`

### URLs
- HTTP/HTTPS: `https://example.com/path`
- WWW: `www.example.com`

### Footnotes
- Symbols: `*`, `†`, `‡`, `§`, `¶`
- Superscripts: `^1`, `^2`, `¹`, `²`

### PII (with NER)
- Person names
- Email addresses
- Phone numbers
- CPF (Brazilian)

## API Reference

### HybridDetector

```python
class HybridDetector:
    def __init__(
        self,
        patterns_config: dict | None = None,
        enable_ner: bool = True,
        ner_model: str = "en_core_web_sm",
        skip_code_blocks: bool = True,
    ) -> None:
        """Initialize the hybrid detector."""

    async def detect(self, text: str) -> list[Detection]:
        """Detect citations and patterns in text."""
```

### Detection

```python
@dataclass
class Detection:
    pattern_type: PatternType  # NUMERIC_BRACKET, ACADEMIC_CITATION, URL, etc.
    pattern_name: str          # Specific pattern name
    text: str                  # Matched text
    start: int                 # Start position
    end: int                   # End position
    confidence: float          # 0.0 - 1.0
    priority: Priority         # CRITICAL, HIGH, MEDIUM, LOW
```

## Custom Patterns

Create a YAML file with custom patterns:

```yaml
version: "1.0"
patterns:
  custom:
    - name: "my_pattern"
      regex: '\[custom-\d+\]'
      priority: high
```

Load custom patterns:

```python
from citation_detector import HybridDetector, load_patterns

patterns = load_patterns("my_patterns.yaml")
detector = HybridDetector(patterns_config=patterns)
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run with coverage
pytest --cov=citation_detector --cov-report=term-missing

# Lint
ruff check src/ tests/

# Type check
mypy src/
```

## License

MIT License - See LICENSE.md for details.