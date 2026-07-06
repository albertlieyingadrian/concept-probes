"""Probe training: pure sklearn per layer, plus the one-call `train_probe`.

    dataset = load_concept_dataset("cat")
    report = train_probe(model="google/gemma-3-27b-it", dataset=dataset)
    probe = report.best_probe(metric="auroc")
"""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from concept_probes.datasets import ConceptDataset
from concept_probes.extraction import ActivationExtractor, load_model, resolve_layers
from concept_probes.probe import LinearProbe
from concept_probes.report import ProbeReport

DEFAULT_CS = (0.01, 0.1, 1.0)


@dataclass
class FitResult:
    weights: np.ndarray  # applies to RAW activations (scaler folded in)
    bias: float
    C: float
    train_auroc: float
    val_auroc: float
    test_auroc: float

    def score(self, activations: np.ndarray) -> np.ndarray:
        return activations @ self.weights + self.bias


def _fold_scaler(
    scaler: StandardScaler, weights: np.ndarray, bias: float
) -> tuple[np.ndarray, float]:
    """Rewrite w.(x-mu)/sigma + b as w'.x + b' so the saved probe applies to
    raw activations (cosine readouts and downstream scoring need no scaler).
    """
    folded_weights = weights / scaler.scale_
    folded_bias = bias - float(folded_weights @ scaler.mean_)
    return folded_weights, folded_bias


def fit_layer(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    Cs: tuple[float, ...] = DEFAULT_CS,
) -> FitResult:
    """Fit logistic-regression probes over a small C grid (activations are
    standardized for conditioning; residual-stream norms vary wildly across
    layers), pick the best by val AUROC, and report AUROC on every split.
    """
    scaler = StandardScaler().fit(x_train)
    z_train = scaler.transform(x_train)

    best: FitResult | None = None
    for C in Cs:
        clf = LogisticRegression(max_iter=2000, C=C)
        clf.fit(z_train, y_train)
        weights, bias = _fold_scaler(scaler, clf.coef_[0], float(clf.intercept_[0]))

        def auroc(x: np.ndarray, y: np.ndarray) -> float:
            return float(roc_auc_score(y, x @ weights + bias))

        result = FitResult(
            weights=weights,
            bias=bias,
            C=C,
            train_auroc=auroc(x_train, y_train),
            val_auroc=auroc(x_val, y_val),
            test_auroc=auroc(x_test, y_test),
        )
        if best is None or result.val_auroc > best.val_auroc:
            best = result
    return best


def train_probe(
    model,
    dataset: ConceptDataset,
    tokenizer=None,
    site: str = "resid_post",
    token_position: str = "mean",
    layers: str | list[int] = "all",
    device: str | None = None,
    batch_size: int = 16,
    Cs: tuple[float, ...] = DEFAULT_CS,
) -> ProbeReport:
    """Train one probe per layer and evaluate each on val/test, the
    paraphrase-only subset (no literal concept token - the generalization
    check), and the lexical-control set (false-positive rate; high means
    the probe learned a string match). `model` is a HF repo id or a loaded
    model (then pass `tokenizer` too).
    """
    if isinstance(model, str):
        model_name = model
        model, tokenizer, device = load_model(model, device)
    else:
        if tokenizer is None:
            raise ValueError("Pass `tokenizer` when `model` is a loaded model object")
        model_name = model.config.name_or_path

    layer_list = resolve_layers(model, layers)
    extractor = ActivationExtractor(
        model=model, tokenizer=tokenizer, layers=layer_list,
        site=site, token_position=token_position,
    )

    activations = {
        split: extractor.extract(dataset.texts(split), batch_size=batch_size)
        for split in ("train", "val", "test", "control")
    }
    labels = {split: np.array(dataset.labels(split)) for split in ("train", "val", "test")}
    paraphrase_idx = np.array([e.source == "paraphrase" for e in dataset.test])

    probes: dict[int, LinearProbe] = {}
    metrics: dict[int, dict] = {}
    for layer in layer_list:
        fit = fit_layer(
            activations["train"][layer], labels["train"],
            activations["val"][layer], labels["val"],
            activations["test"][layer], labels["test"],
            Cs=Cs,
        )

        paraphrase_auroc = None
        y_para = labels["test"][paraphrase_idx]
        if paraphrase_idx.any() and len(set(y_para.tolist())) == 2:
            paraphrase_auroc = float(
                roc_auc_score(y_para, fit.score(activations["test"][layer][paraphrase_idx]))
            )
        control_fpr = (
            float((fit.score(activations["control"][layer]) > 0).mean())
            if len(dataset.control)
            else None
        )

        metrics[layer] = {
            "C": fit.C,
            "train_auroc": fit.train_auroc,
            "val_auroc": fit.val_auroc,
            "test_auroc": fit.test_auroc,
            "paraphrase_auroc": paraphrase_auroc,
            "control_fpr": control_fpr,
        }
        probes[layer] = LinearProbe(
            weights=fit.weights,
            bias=fit.bias,
            layer=layer,
            meta={
                "concept": dataset.concept,
                "model_name": model_name,
                "site": site,
                "token_position": token_position,
                **metrics[layer],
            },
        )

    return ProbeReport(
        concept=dataset.concept,
        model_name=model_name,
        site=site,
        token_position=token_position,
        probes=probes,
        metrics=metrics,
        model=model,
        tokenizer=tokenizer,
    )
