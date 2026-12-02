"""Unit tests for the marker-based annotation (no scAtlasPy needed)."""
import numpy as np
import pandas as pd

from annotation import MARKERS, annotate_clusters


def _synthetic(n_per=30, seed=0):
    rng = np.random.default_rng(seed)
    genes = sorted({g for gs in MARKERS.values() for g in gs})
    rows, labels = [], []
    for ct, gs in MARKERS.items():
        for _ in range(n_per):
            x = rng.gamma(0.3, 0.2, len(genes))
            for g in gs:
                x[genes.index(g)] += 3.0
            rows.append(x)
            labels.append(ct)
    return pd.DataFrame(rows, columns=genes), labels


def test_annotation_recovers_planted_types():
    expr, labels = _synthetic()
    clusters = pd.Series(np.repeat(np.arange(len(MARKERS)), 30))
    mapping, scores = annotate_clusters(expr, clusters)
    for c, ct in enumerate(MARKERS):
        # CD8 T and CD4 T share CD3D; the planted panel's own markers must still win
        assert mapping[str(c)] == ct, (c, ct, scores.loc[c].round(2).to_dict())


def test_scores_have_one_row_per_cluster():
    expr, _ = _synthetic()
    clusters = pd.Series(np.repeat(np.arange(len(MARKERS)), 30))
    _, scores = annotate_clusters(expr, clusters)
    assert scores.shape == (len(MARKERS), len(MARKERS))
