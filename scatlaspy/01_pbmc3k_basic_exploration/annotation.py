"""Data-driven cluster -> cell-type annotation for PBMC3k.

The scAtlasPy tutorial hard-codes ``{"0": "CD4 T", ...}`` after eyeballing a
dotplot. Cluster numbers are not stable across environments, so here the
mapping is derived from canonical marker genes instead and is then *validated*
against the cell-type labels shipped with the scanpy PBMC3k tutorial
(``scanpy_cell_type``), which are never used to build the mapping.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Canonical PBMC markers (the genes the tutorial's dotplot uses).
# Megakaryocytes (~15 cells, PPBP) are too few to form their own cluster, so they have no panel.
MARKERS: dict[str, list[str]] = {
    "CD4 T": ["IL7R", "CD3D"],
    "CD8 T": ["CD8A", "CD8B", "CD3D"],
    "B": ["MS4A1", "CD79A"],
    "NK": ["GNLY", "NKG7"],
    "CD14+ Monocytes": ["CD14", "LYZ", "S100A8"],
    "FCGR3A+ Monocytes": ["FCGR3A", "MS4A7"],
    "Dendritic": ["FCER1A", "CST3"],
}


def cluster_mean_expression(expr: pd.DataFrame, clusters: pd.Series, genes: list[str]) -> pd.DataFrame:
    """Mean log-normalised expression of ``genes`` per cluster (clusters x genes)."""
    genes = [g for g in genes if g in expr.columns]
    return expr[genes].groupby(clusters.values).mean()


def annotate_clusters(expr: pd.DataFrame, clusters: pd.Series, markers: dict[str, list[str]] = MARKERS):
    """Assign each cluster the cell type whose marker panel scores highest.

    Score = mean over the panel's genes of the cluster-mean expression,
    z-scored across clusters (so a gene that is high everywhere, e.g. CD3D in
    all T cells, does not dominate). Returns (mapping, score_table).
    """
    all_genes = sorted({g for gs in markers.values() for g in gs})
    means = cluster_mean_expression(expr, clusters, all_genes)
    z = (means - means.mean()) / means.std(ddof=0).replace(0, 1)
    scores = pd.DataFrame(
        {ct: z[[g for g in gs if g in z.columns]].mean(axis=1) for ct, gs in markers.items()}
    )
    mapping = {str(c): scores.loc[c].idxmax() for c in scores.index}
    return mapping, scores
