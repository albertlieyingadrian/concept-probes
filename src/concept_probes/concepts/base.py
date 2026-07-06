"""Shared types for defining concept datasets."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Example:
    """A single labeled training example for a concept probe."""

    text: str
    label: int  # 1 = concept present, 0 = concept absent
    source: str  # "template" | "paraphrase" | "lexical_control"


@dataclass(frozen=True)
class ConceptSpec:
    """Everything needed to generate a contrast-pair dataset for one concept.

    `templates` contain a single `{x}` placeholder that is filled with each
    term in `positive_terms` (label=1) and `negative_terms` (label=0), so
    every positive/negative pair shares identical syntax and only differs in
    the concept term itself.

    `positive_paraphrases` / `negative_paraphrases` are free-form sentences
    (no literal concept word required) that keep the probe from collapsing
    onto a plain string-match on the concept's name.

    `lexical_control_negatives` mention the concept's literal token(s) (e.g.
    the substring "cat") without invoking the concept itself (e.g. "category",
    "concatenate"). They are label=0 but kept out of train/val/test and used
    only as a diagnostic set to check the probe isn't just a token detector.
    """

    name: str
    templates: list[str]
    positive_terms: list[str]
    negative_terms: list[str]
    positive_paraphrases: list[str] = field(default_factory=list)
    negative_paraphrases: list[str] = field(default_factory=list)
    lexical_control_negatives: list[str] = field(default_factory=list)
