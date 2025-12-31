"""Exceptions for citation detection."""


class CitationDetectorError(Exception):
    """Base exception for citation detector errors."""


class DetectionError(CitationDetectorError):
    """Raised when detection fails."""


class PatternLoadError(CitationDetectorError):
    """Raised when pattern loading fails."""


class ConfigurationError(CitationDetectorError):
    """Raised when configuration is invalid."""