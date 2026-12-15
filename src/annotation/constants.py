"""Single source of truth for the label sets used across the annotation tooling.

Three-class scheme (infection / resistance / unknown), per the original project design.
Collapsed back from an interim six-class scheme (infection/replication/transmission/
susceptibility/resistance/unknown) on 2026-08-17 on domain-expert guidance:
replication, transmission, and susceptibility all fold into "infection" since each
asserts a positive infection-compatible outcome; resistance and unknown are unchanged.
Do not redefine these elsewhere -- import from here so a future scheme change only
happens in one place.
"""

RELATION_CLASSES: tuple[str, ...] = (
    "infection",
    "resistance",
    "unknown",
)

RESISTANCE_CLASS: str = "resistance"

NER_ENTITY_TYPES: tuple[str, ...] = (
    "virus",
    "host",
)
