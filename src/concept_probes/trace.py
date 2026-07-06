"""Trace a prompt through trained probes: per-token scores per layer."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ProbeTrace:
    prompt: str
    tokens: list[str]
    scores: dict[int, np.ndarray]  # layer -> (n_tokens,) probe decision scores

    @property
    def layers(self) -> list[int]:
        return sorted(self.scores)

    def matrix(self) -> np.ndarray:
        """(n_layers, n_tokens) score matrix, layer-sorted."""
        return np.stack([self.scores[l] for l in self.layers])

    def plot(self, path=None):
        """Layers x tokens heatmap of probe scores; returns the figure."""
        import matplotlib.pyplot as plt

        matrix = self.matrix()
        fig, ax = plt.subplots(
            figsize=(max(6, 0.32 * len(self.tokens)), max(2.5, 0.3 * len(self.layers))),
            constrained_layout=True,
        )
        limit = np.nanmax(np.abs(matrix)) or 1.0
        im = ax.imshow(matrix, aspect="auto", cmap="PiYG", vmin=-limit, vmax=limit)
        ax.set_yticks(range(len(self.layers)), [f"L{l}" for l in self.layers], fontsize=7)
        ax.set_xticks(range(len(self.tokens)), self.tokens, rotation=90, fontsize=6)
        fig.colorbar(im, ax=ax, label="probe score")
        if path is not None:
            fig.savefig(path, bbox_inches="tight")
        return fig


@torch.no_grad()
def trace_prompt(prompt: str, probes: dict, model, tokenizer, chat: bool = True) -> ProbeTrace:
    """One forward pass; each layer's probe scores every prompt token.

    `chat=True` wraps the prompt in the tokenizer's chat template (as the
    model would see it in conversation); `chat=False` scores the raw text.
    """
    if chat and tokenizer.chat_template is not None:
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)
    else:
        encoded = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model(**encoded, output_hidden_states=True)
    token_ids = encoded["input_ids"][0].tolist()
    tokens = [tokenizer.decode([t]) for t in token_ids]
    scores = {
        layer: probe.score_activations(
            outputs.hidden_states[layer][0].float().cpu().numpy()
        )
        for layer, probe in probes.items()
    }
    return ProbeTrace(prompt=prompt, tokens=tokens, scores=scores)
