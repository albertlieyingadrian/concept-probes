import numpy as np
import pytest

from concept_probes import LinearProbe, ProbeReport
from concept_probes.trace import ProbeTrace


def _report(**kwargs):
    probes = {
        l: LinearProbe(weights=np.ones(3), bias=0.0, layer=l) for l in (10, 20, 30)
    }
    metrics = {
        10: {"val_auroc": 0.80, "test_auroc": 0.78, "paraphrase_auroc": 0.7, "control_fpr": 0.1},
        20: {"val_auroc": 0.95, "test_auroc": 0.93, "paraphrase_auroc": 0.9, "control_fpr": 0.0},
        30: {"val_auroc": 0.90, "test_auroc": 0.91, "paraphrase_auroc": None, "control_fpr": 0.2},
    }
    return ProbeReport(
        concept="cat", model_name="org/model", site="resid_post",
        token_position="mean", probes=probes, metrics=metrics, **kwargs,
    )


def test_best_probe_selects_on_val_auroc_by_default():
    assert _report().best_probe().layer == 20


def test_best_probe_explicit_metric_skips_missing_values():
    assert _report().best_probe(metric="paraphrase_auroc").layer == 20
    with pytest.raises(ValueError, match="No layer reports"):
        _report().best_probe(metric="nonexistent")


def test_plot_layer_curve_writes_figure(tmp_path):
    path = tmp_path / "curve.png"
    _report().plot_layer_curve(path)
    assert path.stat().st_size > 0


def test_trace_prompt_requires_attached_model():
    with pytest.raises(ValueError, match="no model attached"):
        _report().trace_prompt("hello")


def test_probe_trace_matrix_and_plot(tmp_path):
    trace = ProbeTrace(
        prompt="p", tokens=["a", "b"],
        scores={20: np.array([1.0, -1.0]), 10: np.array([0.5, 0.5])},
    )
    assert trace.layers == [10, 20]
    assert trace.matrix().shape == (2, 2)
    assert trace.matrix()[0].tolist() == [0.5, 0.5]
    path = tmp_path / "trace.png"
    trace.plot(path)
    assert path.stat().st_size > 0
