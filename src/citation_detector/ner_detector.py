"""NER-based detection for PII and named entities (Layer 2)."""

from typing import TYPE_CHECKING

from citation_detector.models import Detection, PatternType, Priority
from citation_detector.protocols import NERProviderProtocol

if TYPE_CHECKING:
    pass


class SpaCyNERDetector:
    """spaCy-based Named Entity Recognition detector.

    This is Layer 2 of the hybrid detection system, providing NER-based
    detection for PII and named entities.

    Requires spaCy and a language model to be installed:
        pip install spacy
        python -m spacy download en_core_web_sm

    Example:
        >>> detector = SpaCyNERDetector()
        >>> entities = await detector.extract_entities("Dr. John Smith works at Google.")
        >>> print(entities[0])
        ('John Smith', 'PERSON', 4, 14, 0.85)
    """

    # Entity labels that map to PII
    PII_LABELS = {"PERSON", "ORG", "GPE", "LOC", "EMAIL", "PHONE", "DATE"}

    # Map entity labels to priority
    LABEL_PRIORITY = {
        "PERSON": Priority.CRITICAL,
        "EMAIL": Priority.CRITICAL,
        "PHONE": Priority.CRITICAL,
        "ORG": Priority.MEDIUM,
        "GPE": Priority.LOW,
        "LOC": Priority.LOW,
        "DATE": Priority.LOW,
    }

    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        """Initialize the spaCy NER detector.

        Args:
            model_name: Name of the spaCy model to use.

        Raises:
            ImportError: If spaCy is not installed
            OSError: If the model is not available
        """
        self._model_name = model_name
        self._nlp = None  # Lazy loading

    def _load_model(self) -> None:
        """Lazy load the spaCy model."""
        if self._nlp is not None:
            return

        try:
            import spacy

            self._nlp = spacy.load(self._model_name)
        except ImportError as e:
            raise ImportError("spaCy is required for NER detection. Install with: pip install spacy") from e
        except OSError as e:
            raise OSError(f"spaCy model '{self._model_name}' not found. Install with: python -m spacy download {self._model_name}") from e

    async def extract_entities(self, text: str) -> list[tuple[str, str, int, int, float]]:
        """Extract named entities from text.

        Args:
            text: The text to analyze

        Returns:
            List of tuples: (text, label, start, end, confidence)
        """
        if not text:
            return []

        self._load_model()
        assert self._nlp is not None

        doc = self._nlp(text)
        entities = []

        for ent in doc.ents:
            if ent.label_ in self.PII_LABELS:
                # spaCy doesn't provide confidence directly, estimate based on context
                confidence = self._estimate_confidence(ent)
                entities.append((ent.text, ent.label_, ent.start_char, ent.end_char, confidence))

        return entities

    async def detect(self, text: str) -> list[Detection]:
        """Detect PII entities and return as Detection objects.

        Args:
            text: The text to analyze

        Returns:
            List of Detection objects
        """
        entities = await self.extract_entities(text)
        detections = []

        for ent_text, label, start, end, confidence in entities:
            priority = self.LABEL_PRIORITY.get(label, Priority.LOW)

            detection = Detection(
                pattern_type=PatternType.PII,
                pattern_name=f"ner_{label.lower()}",
                text=ent_text,
                start=start,
                end=end,
                confidence=confidence,
                priority=priority,
            )
            detections.append(detection)

        return detections

    def _estimate_confidence(self, entity: "spacy.tokens.Span") -> float:  # type: ignore[name-defined]
        """Estimate confidence for an entity.

        spaCy doesn't provide confidence scores directly, so we estimate
        based on context and entity characteristics.
        """
        # Base confidence
        confidence = 0.75

        # Longer entities are typically more confident
        if len(entity.text) > 10:
            confidence += 0.05

        # Known entity types have higher confidence
        if entity.label_ in {"PERSON", "ORG", "GPE"}:
            confidence += 0.10

        # Cap at 0.95 (regex should be higher)
        return min(confidence, 0.95)


class NullNERDetector:
    """Null NER detector that returns no entities.

    Used as fallback when spaCy is not available.
    """

    async def extract_entities(self, text: str) -> list[tuple[str, str, int, int, float]]:
        """Return empty list (no NER capability)."""
        return []

    async def detect(self, text: str) -> list[Detection]:
        """Return empty list (no NER capability)."""
        return []


def create_ner_detector(model_name: str = "en_core_web_sm") -> SpaCyNERDetector | NullNERDetector:
    """Factory function to create NER detector with fallback.

    Args:
        model_name: spaCy model name

    Returns:
        SpaCyNERDetector if spaCy is available, NullNERDetector otherwise
    """
    try:
        detector = SpaCyNERDetector(model_name)
        detector._load_model()  # Test loading
        return detector
    except (ImportError, OSError):
        return NullNERDetector()