"""The simulator itself must obey its own model, otherwise scoring against its truth means nothing."""
import numpy as np


def test_counts_are_integer_and_sparse(sim):
    adata, _ = sim
    X = adata.X
    assert X.min() >= 0 and np.allclose(X.data, np.rint(X.data))
    assert 0.02 < X.nnz / (X.shape[0] * X.shape[1]) < 0.6


def test_design(sim):
    adata, truth = sim
    vc = adata.obs.perturbation.value_counts()
    assert vc["control"] == round(0.2 * 12_000)
    assert vc.drop("control").min() >= 40
    assert len(truth["perturbations"]) == 24
    assert sum(not v["active"] for v in truth["perturbations"].values()) == 4
    assert adata.obs.groupby("perturbation").batch.nunique().min() == 4  # every batch represented everywhere


def test_target_knockdown_is_planted(sim):
    adata, truth = sim
    X = adata.X.tocsc()
    lib = np.asarray(adata.X.sum(1)).ravel()
    ctrl = adata.obs.is_control.to_numpy()
    for p, info in list(truth["perturbations"].items())[:8]:
        g = adata.var_names.get_loc(info["target_gene"])
        cpm = np.asarray(X[:, g].todense()).ravel() / lib
        m = (adata.obs.perturbation == p).to_numpy()
        assert cpm[m].mean() < 0.5 * cpm[ctrl].mean(), p


def test_same_seed_same_data():
    import simulate_perturbseq as s

    a, _ = s.simulate(1500, 200, 6, 1, 2, 10, seed=5)
    b, _ = s.simulate(1500, 200, 6, 1, 2, 10, seed=5)
    assert (a.X != b.X).nnz == 0
