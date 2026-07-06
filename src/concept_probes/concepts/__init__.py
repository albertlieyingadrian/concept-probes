from concept_probes.concepts.base import ConceptSpec, Example
from concept_probes.concepts.cat import CAT

CONCEPTS: dict[str, ConceptSpec] = {
    CAT.name: CAT,
}


def register_concept(spec: ConceptSpec) -> None:
    """Register a user-defined concept so `load_concept_dataset` finds it."""
    CONCEPTS[spec.name] = spec


def get_concept(name: str) -> ConceptSpec:
    try:
        return CONCEPTS[name]
    except KeyError:
        raise ValueError(f"Unknown concept {name!r}. Available: {sorted(CONCEPTS)}") from None


__all__ = ["ConceptSpec", "Example", "CONCEPTS", "register_concept", "get_concept"]
