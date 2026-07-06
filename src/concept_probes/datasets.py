"""Concept datasets: generated deterministically from a ConceptSpec.

`load_concept_dataset("cat")` returns the splits in memory - no files
needed. Positives and negatives are matched contrast pairs (identical
template syntax, only the concept term differs) plus free-form paraphrases
with no literal concept token, so a probe trained on them learns the
concept rather than a string match. Lexical controls (literal token,
concept absent) are held out of every split and used only as a diagnostic.
"""

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from concept_probes.concepts import get_concept
from concept_probes.concepts.base import ConceptSpec, Example

TRAIN_FRAC = 0.6
VAL_FRAC = 0.2
# remaining 0.2 goes to test


@dataclass(frozen=True)
class ConceptDataset:
    concept: str
    train: list[Example]
    val: list[Example]
    test: list[Example]
    control: list[Example]  # lexical controls; diagnostic only, never trained on

    def texts(self, split: str) -> list[str]:
        return [e.text for e in getattr(self, split)]

    def labels(self, split: str) -> list[int]:
        return [e.label for e in getattr(self, split)]

    @property
    def counts(self) -> dict[str, int]:
        return {s: len(getattr(self, s)) for s in ("train", "val", "test", "control")}


def generate_examples(spec: ConceptSpec) -> list[Example]:
    """All train/val/test-eligible examples: template cross-product plus
    paraphrases. Lexical controls are excluded on purpose so they never
    leak into training data.
    """
    examples = []
    for template in spec.templates:
        for term in spec.positive_terms:
            examples.append(Example(template.format(x=term), 1, "template"))
        for term in spec.negative_terms:
            examples.append(Example(template.format(x=term), 0, "template"))
    examples += [Example(s, 1, "paraphrase") for s in spec.positive_paraphrases]
    examples += [Example(s, 0, "paraphrase") for s in spec.negative_paraphrases]
    return examples


def split_examples(
    examples: list[Example],
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
    seed: int = 0,
) -> tuple[list[Example], list[Example], list[Example]]:
    """Shuffle deterministically and split into train/val/test, stratified by label."""
    rng = random.Random(seed)
    train, val, test = [], [], []
    for label in (0, 1):
        group = [e for e in examples if e.label == label]
        rng.shuffle(group)
        n_train = round(len(group) * train_frac)
        n_val = round(len(group) * val_frac)
        train += group[:n_train]
        val += group[n_train : n_train + n_val]
        test += group[n_train + n_val :]
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def load_concept_dataset(concept: str | ConceptSpec, seed: int = 0) -> ConceptDataset:
    """The one-liner: registry name (or your own ConceptSpec) -> splits."""
    spec = concept if isinstance(concept, ConceptSpec) else get_concept(concept)
    train, val, test = split_examples(generate_examples(spec), seed=seed)
    control = [Example(s, 0, "lexical_control") for s in spec.lexical_control_negatives]
    return ConceptDataset(concept=spec.name, train=train, val=val, test=test, control=control)


def write_jsonl(examples: list[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for example in examples:
            f.write(json.dumps(asdict(example)) + "\n")


def read_jsonl(path: Path) -> list[Example]:
    with path.open() as f:
        return [Example(**json.loads(line)) for line in f if line.strip()]


def export_dataset(dataset: ConceptDataset, out_dir: Path) -> dict:
    """Write the splits to JSONL plus a metadata.json, for sharing or
    inspection; training never requires files on disk.
    """
    out_dir = Path(out_dir)
    for split in ("train", "val", "test", "control"):
        write_jsonl(getattr(dataset, split), out_dir / f"{split}.jsonl")
    metadata = {
        "concept": dataset.concept,
        "counts": dataset.counts,
        "label_balance": {
            split: {
                "positive": sum(l == 1 for l in dataset.labels(split)),
                "negative": sum(l == 0 for l in dataset.labels(split)),
            }
            for split in ("train", "val", "test")
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata
