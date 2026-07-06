"""The probe artifact: a linear direction + bias over raw activations.

Training standardizes activations for conditioning, but the scaler is
folded back into the saved weights, so a LinearProbe always applies to raw
residual-stream activations - no preprocessing at score time.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class LinearProbe:
    weights: np.ndarray  # (hidden_dim,), applies to RAW activations
    bias: float
    layer: int | None = None
    meta: dict = field(default_factory=dict)  # concept, model_name, site, metrics...

    def score_activations(self, activations: np.ndarray) -> np.ndarray:
        """Decision scores for (..., hidden_dim) activations; >0 means the
        probe predicts the concept.
        """
        return np.asarray(activations) @ self.weights + self.bias

    def fires(self, activations: np.ndarray) -> np.ndarray:
        return self.score_activations(activations) > 0

    @property
    def direction(self) -> np.ndarray:
        """Unit concept direction, for cosine readouts and steering."""
        return self.weights / np.linalg.norm(self.weights)


def probe_dir(concept: str, model_name: str, layer: int, root: Path) -> Path:
    return Path(root) / concept / model_name.replace("/", "_") / f"layer_{layer}"


def save_probe(probe: LinearProbe, concept: str, model_name: str, root: Path) -> Path:
    out_dir = probe_dir(concept, model_name, probe.layer, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "weights.npy", probe.weights)
    (out_dir / "bias.json").write_text(json.dumps(probe.bias))
    if probe.meta:
        (out_dir / "meta.json").write_text(json.dumps(probe.meta, indent=2))
    return out_dir


def load_probe(concept: str, model_name: str, layer: int, root: Path) -> LinearProbe:
    out_dir = probe_dir(concept, model_name, layer, root)
    weights = np.load(out_dir / "weights.npy")
    bias = json.loads((out_dir / "bias.json").read_text())
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return LinearProbe(weights=weights, bias=bias, layer=layer, meta=meta)
