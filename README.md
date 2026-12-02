# scRNA-python-practice

Worked, tested examples of processing single-cell RNA-seq and Perturb-seq data in Python.

## scAtlasPy ([GitHub](https://github.com/scAtlasPy/scAtlasPy))

scAtlasPy stores expression in a disk-resident DuckDB database and streams over it, targeting datasets too large for memory.

| example | status | description |
|---|---|---|
| [`01_pbmc3k_basic_exploration`](scatlaspy/01_pbmc3k_basic_exploration) | done | Official quick-start on PBMC3k, validated against scanpy |
| [`02_perturbseq_synthetic`](scatlaspy/02_perturbseq_synthetic) | done (simulated data) | SQL over perturbation metadata, per-perturbation effects vs control scored against planted truth, memory/time benchmark vs scanpy; found a cell-duplication bug in scAtlasPy's shuffled import |
| Norman 2019 (real data) | blocked | needs `zenodo.org`, which was unreachable here; the same scripts apply once an h5ad is available |

## Conventions

* Each example is self-contained: `README.md`, `requirements.txt`, scripts, `tests/`, committed `figures/` and `results/`.
* Data are downloaded by scripts and are not committed.
