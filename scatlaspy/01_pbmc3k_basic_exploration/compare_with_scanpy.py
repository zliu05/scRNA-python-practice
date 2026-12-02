"""Run the same PBMC3k workflow in scanpy and compare it with the scAtlasPy outputs.

Reads results written by ``run_basic_exploration.py`` (``results/cell_assignments.csv``,
``results/hvg_genes.csv``) and the same raw-count h5ad, runs the matching scanpy
pipeline (filter -> normalize 1e4 -> log1p -> seurat HVG (top 2000, as scAtlasPy returns)
-> scale (clip at 10, scanpy-tutorial default) -> PCA(30) ->
neighbors(30, 20 PCs) -> UMAP -> Louvain) and reports:

* HVG overlap (Jaccard),
* agreement of the leading 20 PC subspaces (mean squared canonical correlation),
* clustering agreement (ARI/NMI) between scAtlasPy, scanpy and the reference labels.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

HERE = Path(__file__).resolve().parent


def run_scanpy(data_path: Path, seed: int = 0):
    import scanpy as sc

    warnings.filterwarnings("ignore")
    adata = sc.read_h5ad(data_path)
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=2000)
    hvg = adata.var_names[adata.var["highly_variable"]].tolist()
    adata_hvg = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata_hvg, max_value=10)
    sc.tl.pca(adata_hvg, n_comps=30, random_state=seed)
    adata.obsm["X_pca"] = adata_hvg.obsm["X_pca"]
    sc.pp.neighbors(adata, n_neighbors=30, n_pcs=20, random_state=seed)
    sc.tl.umap(adata, min_dist=0.3, random_state=seed)
    sc.tl.louvain(adata, random_state=seed)
    return adata, hvg


def subspace_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared canonical correlation between the column spaces of ``a`` and ``b``."""
    qa, _ = np.linalg.qr(a - a.mean(0))
    qb, _ = np.linalg.qr(b - b.mean(0))
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return float(np.mean(s**2))


def compare(data_path: Path, results_dir: Path, fig_dir: Path | None = None, seed: int = 0) -> dict:
    cells = pd.read_csv(results_dir / "cell_assignments.csv").set_index("atlas_cell_name")
    atlas_hvg = set(pd.read_csv(results_dir / "hvg_genes.csv")["gene"])
    adata, sc_hvg = run_scanpy(data_path, seed)
    common = adata.obs_names.intersection(cells.index)
    adata, cells = adata[common].copy(), cells.loc[common]

    jaccard = len(atlas_hvg & set(sc_hvg)) / len(atlas_hvg | set(sc_hvg))
    sc_labels = adata.obs["louvain"].astype(str).to_numpy()
    ref = cells["scanpy_cell_type"].to_numpy()
    sap_cl = cells["scatlas_cluster"].astype(str).to_numpy()

    out = {
        "n_cells": int(len(common)),
        "n_hvg_scatlas": len(atlas_hvg), "n_hvg_scanpy": len(sc_hvg),
        "hvg_jaccard": round(jaccard, 4),
        "hvg_intersection": len(atlas_hvg & set(sc_hvg)),
        "n_clusters_scatlas": int(len(set(sap_cl))), "n_clusters_scanpy": int(len(set(sc_labels))),
        "ari_scatlas_vs_scanpy": round(adjusted_rand_score(sc_labels, sap_cl), 4),
        "nmi_scatlas_vs_scanpy": round(normalized_mutual_info_score(sc_labels, sap_cl), 4),
        "ari_scatlas_vs_reference_labels": round(adjusted_rand_score(ref, sap_cl), 4),
        "ari_scanpy_vs_reference_labels": round(adjusted_rand_score(ref, sc_labels), 4),
    }
    if (results_dir / "pca_coordinates.csv").exists():
        pcs = pd.read_csv(results_dir / "pca_coordinates.csv", index_col=0).loc[common].to_numpy()[:, :20]
        out["pca_subspace_similarity_20pcs"] = round(subspace_similarity(pcs, adata.obsm["X_pca"][:, :20]), 4)

    if fig_dir is not None:
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        um = cells[["umap1", "umap2"]].to_numpy()
        for ax, labels, title in [
            (axes[0], sap_cl, "scAtlasPy distilled Louvain"),
            (axes[1], ref, "scanpy-tutorial labels (reference)"),
        ]:
            for lab in sorted(set(labels)):
                m = labels == lab
                ax.scatter(um[m, 0], um[m, 1], s=4, label=lab)
            ax.set_title(title); ax.set_xlabel("scAtlasPy UMAP1"); ax.set_ylabel("UMAP2")
            ax.legend(markerscale=3, fontsize=7, loc="best")
        um2 = adata.obsm["X_umap"]
        for lab in sorted(set(sc_labels)):
            m = sc_labels == lab
            axes[2].scatter(um2[m, 0], um2[m, 1], s=4, label=lab)
        axes[2].set_title("scanpy Louvain (own UMAP)"); axes[2].set_xlabel("scanpy UMAP1"); axes[2].set_ylabel("UMAP2")
        axes[2].legend(markerscale=3, fontsize=7)
        # Methods: scAtlasPy clusters/UMAP from run_basic_exploration.py; scanpy: filter(min_genes=200,
        # min_cells=3) -> normalize_total 1e4 -> log1p -> seurat HVG (top 2000) -> scale (max 10) -> PCA 30 -> kNN(30, 20 PCs)
        # -> UMAP(min_dist 0.3) -> Louvain (resolution 1) on the same raw counts.
        fig.tight_layout()
        fig.savefig(fig_dir / "15_scatlaspy_vs_scanpy.png", dpi=150)
        plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data" / "pbmc3k_counts.h5ad")
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    res = compare(args.data, args.out / "results", args.out / "figures", args.seed)
    (args.out / "results" / "scanpy_comparison.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
