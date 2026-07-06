import numpy as np
import pytest

from concept_probes import LinearProbe, load_probe, save_probe
from concept_probes.training import fit_layer

RNG = np.random.default_rng(0)


def _separable(n=120, d=6, shift=3.0):
    x0 = RNG.normal(0, 1, (n // 2, d))
    x1 = RNG.normal(0, 1, (n // 2, d))
    x1[:, 0] += shift
    x = np.concatenate([x0, x1])
    y = np.concatenate([np.zeros(n // 2), np.ones(n // 2)]).astype(int)
    idx = RNG.permutation(n)
    return x[idx], y[idx]


def test_fit_layer_learns_separable_direction_in_raw_space():
    x_train, y_train = _separable()
    x_val, y_val = _separable()
    x_test, y_test = _separable()
    fit = fit_layer(x_train, y_train, x_val, y_val, x_test, y_test)
    assert fit.val_auroc > 0.95
    assert fit.test_auroc > 0.95
    # weights apply to RAW activations: scores computed without any scaler
    assert float(np.corrcoef(fit.score(x_test), x_test[:, 0])[0, 1]) > 0.8


def test_probe_score_fires_and_direction():
    probe = LinearProbe(weights=np.array([3.0, 0.0]), bias=-1.5, layer=7)
    acts = np.array([[1.0, 5.0], [0.0, 5.0]])
    assert probe.score_activations(acts).tolist() == [1.5, -1.5]
    assert probe.fires(acts).tolist() == [True, False]
    assert probe.direction.tolist() == [1.0, 0.0]


def test_save_load_roundtrip_matches_legacy_layout(tmp_path):
    probe = LinearProbe(
        weights=np.arange(4, dtype=float), bias=0.25, layer=3, meta={"val_auroc": 0.97}
    )
    out_dir = save_probe(probe, "cat", "org/model", tmp_path)
    assert out_dir == tmp_path / "cat" / "org_model" / "layer_3"
    assert (out_dir / "weights.npy").exists() and (out_dir / "bias.json").exists()

    loaded = load_probe("cat", "org/model", 3, tmp_path)
    assert loaded.bias == 0.25
    assert loaded.weights.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert loaded.meta["val_auroc"] == 0.97


def test_load_probe_reads_bare_legacy_dirs(tmp_path):
    import json

    legacy = tmp_path / "cat" / "org_model" / "layer_5"
    legacy.mkdir(parents=True)
    np.save(legacy / "weights.npy", np.ones(2))
    (legacy / "bias.json").write_text(json.dumps(-0.5))
    loaded = load_probe("cat", "org/model", 5, tmp_path)
    assert loaded.bias == -0.5
    assert loaded.meta == {}
