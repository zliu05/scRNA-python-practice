import sys
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EX))


@pytest.fixture(scope="session")
def sim():
    import simulate_perturbseq as s

    return s.simulate(n_cells=12_000, n_genes=1_000, n_perts=24, n_inactive=4, seed=3)


@pytest.fixture(scope="session")
def pipeline(sim, tmp_path_factory):
    pytest.importorskip("scatlaspy")
    pytest.importorskip("torch")
    import json

    import run_perturbseq as rp

    adata, truth = sim
    d = tmp_path_factory.mktemp("ps")
    adata.write_h5ad(d / "sim.h5ad")
    (d / "truth.json").write_text(json.dumps(truth))
    return rp.run(d / "sim.h5ad", d / "truth.json", d, make_figures=False), d
