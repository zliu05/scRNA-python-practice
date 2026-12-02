import sys
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EX))


@pytest.fixture(scope="session")
def counts_path():
    p = EX / "data" / "pbmc3k_counts.h5ad"
    if not p.exists():
        pytest.skip("run prepare_data.py first")
    return p


@pytest.fixture(scope="session")
def workflow(counts_path, tmp_path_factory):
    pytest.importorskip("scatlaspy")
    pytest.importorskip("torch")
    import run_basic_exploration as rb

    out = tmp_path_factory.mktemp("pbmc3k_out")
    return rb.run_workflow(counts_path, out, make_figures=False, seed=0), out


@pytest.fixture(scope="session")
def scanpy_comparison(workflow, counts_path):
    pytest.importorskip("scanpy")
    import compare_with_scanpy as cmp

    _, out = workflow
    return cmp.compare(counts_path, out / "results", None, seed=0)
