"""
Citation Detector - Hybrid citation detection using Regex + spaCy NER.

This package provides tools for detecting citations, references, URLs, and other
patterns in LLM-generated text for post-processing and cleaning.
"""

__version__ = "1.0.0"

from citation_detector.models import Detection, PatternType, Priority
from citation_detector.protocols import DetectorProtocol, NERProviderProtocol
from citation_detector.exceptions import ConfigurationError, DetectionError, PatternLoadError
from citation_detector.patterns import compile_patterns, load_patterns
from citation_detector.regex_detector import RegexDetector
from citation_detector.hybrid_detector import HybridDetector

__all__ = [
    # Version
    "__version__",
    # Models
    "Detection",
    "PatternType",
    "Priority",
    # Protocols
    "DetectorProtocol",
    "NERProviderProtocol",
    # Exceptions
    "ConfigurationError",
    "DetectionError",
    "PatternLoadError",
    # Functions
    "load_patterns",
    "compile_patterns",
    # Detectors
    "RegexDetector",
    "HybridDetector",
]