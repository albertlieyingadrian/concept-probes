"""What `train_probe` returns: per-layer probes + metrics, with selection,
plotting, and prompt tracing on top.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from concept_probes.probe import LinearProbe, save_probe
from concept_probes.trace import ProbeTrace, trace_prompt

_METRIC_ALIASES = {"auroc": "val_auroc"}  # selection uses val; test stays held out


@dataclass
class ProbeReport:
    concept: str
    model_name: str
    site: str
    token_position: str
    probes: dict[int, LinearProbe]
    metrics: dict[int, dict]
    model: object | None = field(default=None, repr=False)
    tokenizer: object | None = field(default=None, repr=False)

    @property
    def layers(self) -> list[int]:
        return sorted(self.probes)

    def best_probe(self, metric: str = "auroc") -> LinearProbe:
        key = _METRIC_ALIASES.get(metric, metric)
        scored = {l: m[key] for l, m in self.metrics.items() if m.get(key) is not None}
        if not scored:
            raise ValueError(f"No layer reports metric {metric!r}")
        return self.probes[max(scored, key=scored.get)]

    def plot_layer_curve(self, path: Path | None = None):
        """AUROC across depth (val/test/paraphrase) plus the lexical-control
        false-positive rate; returns the matplotlib figure.
        """
        import matplotlib.pyplot as plt

        layers = self.layers
        fig, ax = plt.subplots(figsize=(7, 3.2), constrained_layout=True)
        for key, color in (
            ("val_auroc", "#6B8E4E"),
            ("test_auroc", "#5B7894"),
            ("paraphrase_auroc", "#9B7B9B"),
        ):
            values = [self.metrics[l].get(key) for l in layers]
            if any(v is not None for v in values):
                ax.plot(layers, [np.nan if v is None else v for v in values],
                        marker="o", ms=3, label=key, color=color)
        fpr = [self.metrics[l].get("control_fpr") for l in layers]
        if any(v is not None for v in fpr):
            ax.plot(layers, [np.nan if v is None else v for v in fpr],
                    marker="o", ms=3, label="control_fpr", color="#C9B27A", ls="--")
        ax.axhline(0.9, color="#CBD5E1", lw=1, zorder=0)
        ax.set_xlabel("layer")
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False, fontsize=8)
        ax.set_title(f"{self.concept} probe on {self.model_name}", fontsize=10)
        if path is not None:
            fig.savefig(path, bbox_inches="tight")
        return fig

    def trace_prompt(
        self, prompt: str, layers: str | list[int] = "all", chat: bool = True
    ) -> ProbeTrace:
        """Per-token probe scores for a prompt at every trained layer.
        Uses the model/tokenizer the report was trained with.
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError(
                "This report has no model attached (loaded from disk?); "
                "call concept_probes.trace_prompt(...) with a model instead"
            )
        probe_layers = self.layers if layers == "all" else sorted(set(layers))
        return trace_prompt(
            prompt=prompt,
            probes={l: self.probes[l] for l in probe_layers},
            model=self.model,
            tokenizer=self.tokenizer,
            chat=chat,
        )

    def save(self, root: Path) -> list[Path]:
        """Persist every layer's probe (weights + bias + metrics metadata)."""
        return [
            save_probe(probe, self.concept, self.model_name, root)
            for probe in self.probes.values()
        ]
