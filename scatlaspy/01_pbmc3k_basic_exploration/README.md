# 01 · PBMC3k basic exploration with scAtlasPy

Re-implementation of the official
[scAtlasPy basic exploration tutorial](https://scatlaspy.readthedocs.io/en/latest/tutorials/basic/basic_exploration.html)
as a runnable, tested script, with a head-to-head comparison against scanpy.

scAtlasPy keeps the expression matrix in a disk-resident DuckDB file (`.sasql`) and computes QC, HVGs,
scaling, PCA, UMAP and clustering by streaming over it, so the same code scales from 3k to millions of cells.
PBMC3k is only the small, checkable starting point.

## Run it

Python 3.11 or 3.12 is required (`louvain` has no wheels for 3.13).

```bash
pip install -r requirements.txt
python prepare_data.py            # downloads PBMC3k, rebuilds the raw counts, writes data/pbmc3k_counts.h5ad
python run_basic_exploration.py   # ~20 s on 2 CPUs: figures/ and results/
python compare_with_scanpy.py     # same pipeline in scanpy -> results/scanpy_comparison.json
pytest                            # 11 tests (~1 min)
```

## What is here

| file | purpose |
|---|---|
| `prepare_data.py` | The tutorial's raw-count h5ad is not publicly linked. The cellxgene example PBMC3k file holds `log1p(counts)` in `.raw`; `round(expm1(x))` recovers the integer UMI counts exactly (verified: all values integer, per-cell totals equal the file's own `n_counts`; 2,638 cells x 13,714 genes, 6,254,880 UMIs). |
| `run_basic_exploration.py` | The tutorial workflow: load, QC, normalise, seurat HVGs, scale, PCA, UMAP, distilled Louvain, markers, annotation. Saves 14 figures and the result tables. |
| `annotation.py` | Marker-gene-based cluster to cell-type assignment. |
| `compare_with_scanpy.py` | Same pipeline in scanpy on the same counts, and agreement metrics. |
| `tests/` | Annotation unit tests plus integration tests against scanpy. |
| `figures/`, `results/` | Outputs from the run committed here (seed 0). |

## Results (seed 0)

* 2,638 cells and 13,656 genes pass QC (`min_genes=200`, `min_cells=3`); 2,000 HVGs; 8 clusters.
* Cell types by marker genes: CD4 T (2 clusters), CD8 T, B, NK, CD14+ monocytes, FCGR3A+ monocytes, dendritic cells
  (`results/cluster_to_cell_type.csv`, scores in `results/cluster_marker_scores.csv`).
* Agreement with scanpy on identical counts (`results/scanpy_comparison.json`):

| metric | value |
|---|---|
| HVG overlap (Jaccard, 2,000 vs 2,000) | 1.00 |
| PC subspace similarity, first 20 PCs | 0.92 |
| ARI scAtlasPy clusters vs scanpy Louvain | 0.88 |
| ARI vs the scanpy-tutorial cell-type labels: scAtlasPy / scanpy | 0.63 / 0.65 |

The ARI against the tutorial labels is moderate for both tools because the tutorial labels split cell types
(e.g. CD4 T vs CD8 T, dendritic vs monocytes) that unsupervised Louvain at default resolution does not.

![clusters](figures/07_umap_clusters.png)
![cell types](figures/13_umap_cell_type.png)
![vs scanpy](figures/15_scatlaspy_vs_scanpy.png)

## Things worth knowing (all hit while building this)

* **The PyPI package `scatlaspy` is a placeholder (0.0.1).** Install from GitHub; `requirements.txt` pins commit `dda667c`.
* **DuckDB must be 1.x.** With DuckDB 2.x scAtlasPy fails (`fetch_record_batch`/`fetch_arrow_table` were renamed).
* **`louvain` needs Python <= 3.12** and `pkg_resources` (`setuptools<81`).
* **Matching scanpy takes two settings.** scAtlasPy's `flavor="seurat"` returns the top 2,000 HVGs and `scale` clips at 10;
  scanpy's defaults give 1,826 HVGs and no clipping, which drops the PC subspace similarity from 0.92 to about 0.4-0.5.
* **Distilled UMAP / Louvain are neural approximations** trained with PyTorch. Without a fixed seed the cluster count varied
  between runs (7 vs 8 clusters); `run_basic_exploration.py` sets numpy and torch seeds (`--seed`, default 0) and two runs with
  the same seed gave identical clusters on this machine. Other hardware/PyTorch builds may still differ slightly,
  so the tests use tolerances.
* **The tutorial's hard-coded cluster mapping (`"0": "CD4 T"` ...) is not portable**, so annotation is derived from markers.
  Megakaryocytes (about 15 cells) do not form a cluster and are not labelled.
