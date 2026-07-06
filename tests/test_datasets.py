from concept_probes import ConceptSpec, export_dataset, load_concept_dataset
from concept_probes.concepts.cat import CAT
from concept_probes.datasets import generate_examples, split_examples


def _tiny_spec() -> ConceptSpec:
    return ConceptSpec(
        name="tiny",
        templates=["The {x} sat there.", "A {x} appeared."],
        positive_terms=["cat", "kitten"],
        negative_terms=["dog", "rabbit"],
        positive_paraphrases=["It purred softly."],
        negative_paraphrases=["It barked loudly."],
        lexical_control_negatives=['The word "cat" was on the page.'],
    )


def test_generate_examples_cross_product_and_paraphrases():
    examples = generate_examples(_tiny_spec())
    assert len(examples) == 2 * 4 + 2
    assert sum(e.label == 1 for e in examples) == 5
    assert sum(e.label == 0 for e in examples) == 5
    assert all(e.source != "lexical_control" for e in examples)


def test_split_examples_is_stratified_and_deterministic():
    examples = generate_examples(_tiny_spec())
    train_a, val_a, test_a = split_examples(examples, seed=1)
    train_b, val_b, test_b = split_examples(examples, seed=1)
    assert (train_a, val_a, test_a) == (train_b, val_b, test_b)
    assert len(train_a) + len(val_a) + len(test_a) == len(examples)
    for split in (train_a, val_a, test_a):
        assert sum(e.label == 1 for e in split) == sum(e.label == 0 for e in split)


def test_load_concept_dataset_by_name_and_spec():
    by_name = load_concept_dataset("cat")
    assert by_name.concept == "cat"
    assert by_name.counts["control"] == len(CAT.lexical_control_negatives)
    assert all(e.source == "lexical_control" for e in by_name.control)

    by_spec = load_concept_dataset(_tiny_spec())
    assert by_spec.concept == "tiny"
    texts = by_spec.texts("train") + by_spec.texts("val") + by_spec.texts("test")
    assert len(texts) == len(set(texts)) == 10


def test_export_dataset_writes_expected_files(tmp_path):
    metadata = export_dataset(load_concept_dataset(_tiny_spec()), tmp_path)
    for name in ("train", "val", "test", "control"):
        assert (tmp_path / f"{name}.jsonl").exists()
    assert metadata["concept"] == "tiny"
    assert metadata["counts"]["control"] == 1


def test_cat_concept_paraphrases_avoid_literal_token():
    assert all("cat" not in s.lower() for s in CAT.positive_paraphrases)
    assert all("cat" not in s.lower() for s in CAT.negative_paraphrases)


def test_cat_concept_lexical_controls_contain_literal_token():
    assert all(
        "cat" in s.lower() or "c-a-t" in s.lower() for s in CAT.lexical_control_negatives
    )
